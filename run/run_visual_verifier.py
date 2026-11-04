"""Resume image/claim verification without regenerating captions or using gold labels.

Each run freezes the inputs, code, prompts and model files. Append-only journals
retain invalid outputs as invalid; they are never converted to supported claims.
Gold labels are deliberately outside this program's inference interface.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run.build_grounding_corpus import digest, sha, stage_lock, write_json
from run.run_coco_grounding_calibration import load_environment
from mvpg_run.claim_feedback.diagnostics import _endpoint, validate_cases
from mvpg_run.claim_feedback.fact_judge import FACT_PROMPT, judge_image


def now():
    return datetime.now(timezone.utc).isoformat()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def append(path, row):
    with path.open("ab") as stream:
        stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def read_journal(path):
    """Recover only an interrupted final write, preserving discarded tail bytes."""
    if not path.exists():
        return []
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        boundary = content.rfind(b"\n") + 1
        tail = content[boundary:]
        try:
            json.loads(tail)
        except (ValueError, UnicodeDecodeError):
            backup = path.with_name(path.name + ".interrupted-" + digest(tail.hex())[:12])
            backup.write_bytes(tail)
            replacement = path.with_suffix(".recovery.tmp")
            replacement.write_bytes(content[:boundary])
            replacement.replace(path)
        else:
            with path.open("ab") as stream:
                stream.write(b"\n"); stream.flush(); os.fsync(stream.fileno())
    return read_rows(path)


def inference_cases(rows):
    # Explicit whitelist: no gold, prior judgments, detector scores, or reference
    # answers enter either model's payload. response here is only a schema anchor.
    fields = ("case_id", "claim_id", "record_id", "image", "image_group", "split",
              "analysis_role", "question", "claim_text", "kind", "context")
    result = []
    for row in rows:
        case = {key: row[key] for key in fields if key in row}
        case.update(response=case["claim_text"], source_spans=[[0, len(case["claim_text"])]],
                    source_span_scope="whole_claim_for_verifier_only", judge_label=None, scores={})
        result.append(case)
    validate_cases(result)
    return result


def model_fingerprints(root):
    suffixes = {".json", ".jinja", ".safetensors", ".pt", ".bin", ".model", ".txt"}
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in suffixes}


def run(args):
    started = time.monotonic()
    load_environment(args.env)
    rows = inference_cases(read_rows(args.input))
    if args.max_images:
        groups = list(dict.fromkeys(row["image_group"] for row in rows))[:args.max_images]
        rows = [row for row in rows if row["image_group"] in groups]
    root = args.output_dir.resolve()
    details = root / "details"
    details.mkdir(parents=True, exist_ok=True)
    with stage_lock(details):
        print("Checking image bytes and frozen model files", flush=True)
        checked = {}
        for row in rows:
            if row["image"] not in checked:
                checked[row["image"]] = "sha256:" + sha(Path(row["image"]))
            if row["image_group"] != checked[row["image"]]:
                raise ValueError("Image bytes differ from input: " + row["image"])
        code_paths = [Path(__file__), REPO / "mvpg_run/claim_feedback/fact_judge.py"]
        if args.method == "spancalib":
            code_paths.append(REPO / "mvpg_run/claim_feedback/spancalib_verifier.py")
        elif args.method == "faithscore":
            code_paths += [REPO / "mvpg_run/claim_feedback/faithscore_verifier.py", REPO / "mvpg_run/llava_inference.py"]
        plan = {"schema": "frozen_visual_verifier_v1", "method": args.method,
                "input_sha256": sha(args.input), "cases_digest": digest(rows),
                "cases": len(rows), "images": len(checked),
                "code_sha256": {str(p.relative_to(REPO)): sha(p) for p in code_paths if p.exists()},
                "gold_labels_visible_to_models": False}
        if args.method == "deepseek":
            model = os.environ["GPT_MODEL"]
            endpoint = _endpoint(os.environ.get("OPENAI_ENDPOINT", "https://api.openai.com/v1"))
            plan.update(model=model, endpoint=endpoint, prompt=FACT_PROMPT,
                        thinking=os.environ.get("JUDGE_THINKING", "disabled"),
                        max_output_tokens=4096, image_detail="original")
        elif args.method == "spancalib":
            from mvpg_run.claim_feedback.spancalib_verifier import PROTOCOL
            plan.update(protocol=PROTOCOL, model_files=model_fingerprints(args.model_root),
                        max_new_tokens=args.max_new_tokens)
        else:
            from mvpg_run.claim_feedback.faithscore_verifier import PROTOCOL
            plan.update(protocol=PROTOCOL, model_files=model_fingerprints(args.llava_root),
                        clip_files=model_fingerprints(args.llava_root.parent / "clip-vit-large-patch14-336"))
        if args.method != "deepseek":
            versions = {}
            for name in ("torch", "transformers", "accelerate", "tokenizers", "huggingface_hub", "Pillow"):
                try:
                    versions[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    versions[name] = None
            plan.update(runtime=versions, python=sys.version, precision="bf16" if args.method == "spancalib" else "fp16")
        plan_path = details / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("Resume would change frozen inputs, models, prompts or code; use a new output directory")
        else:
            write_json(plan_path, plan)
            (details / "cases.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")

        journal = details / "predictions.jsonl"
        previous = read_journal(journal)
        known = {row["case_id"]: row for row in rows}
        predictions = {}
        for row in previous:
            cid = row["case_id"]
            if cid in predictions or cid not in known or row["input_digest"] != digest(known[cid]):
                raise ValueError("Invalid or duplicate prediction journal entry")
            if row["payload_digest"] != digest(row["prediction"]):
                raise ValueError("Prediction journal checksum mismatch")
            predictions[cid] = row["prediction"]

        def status(state, error=None):
            labels = Counter(p["verifier_result"].get("label") or "invalid" for p in predictions.values())
            value = {"state": state, "updated_at": now(), "method": args.method,
                     "completed": len(predictions), "total": len(rows), "labels": dict(labels),
                     "elapsed_seconds_this_process": round(time.monotonic() - started, 2), "error": error}
            write_json(root / "status.json", value)
            return value

        def save(row, result):
            p = dict(row, verifier_result=result)
            append(journal, {"case_id": row["case_id"], "input_digest": digest(row),
                             "prediction": p, "payload_digest": digest(p)})
            predictions[row["case_id"]] = p
            status("running")

        status("loading")
        try:
            pending = [row for row in rows if row["case_id"] not in predictions]
            if pending and args.method != "deepseek":
                if args.method == "spancalib":
                    from mvpg_run.claim_feedback.spancalib_verifier import SpanCalibVerifier
                    verifier = SpanCalibVerifier(
                        generative_root=args.model_root / "qwen35-shroom-4b",
                        tagger_checkpoint=args.model_root / "spancalib-tagger/best_model.pt",
                        text_root=args.model_root / "xlm-roberta-large",
                        vision_root=args.model_root / "siglip-base-patch16-224",
                        device="cuda", precision="bf16", max_new_tokens=args.max_new_tokens)
                else:
                    from mvpg_run.claim_feedback.faithscore_verifier import FaithScoreVerifier
                    verifier = FaithScoreVerifier(args.llava_root, device="cuda", precision="fp16")
                status("running")
                for row in pending:
                    t = time.monotonic()
                    result = verifier(row["image"], row["question"], row["claim_text"])
                    result["elapsed_seconds"] = round(time.monotonic() - t, 4)
                    save(row, result)
                    if len(predictions) % 10 == 0:
                        print(json.dumps(status("running")), flush=True)
            elif pending:
                groups = defaultdict(list)
                for row in pending:
                    groups[row["image_group"]].append(row)
                for group in groups.values():
                    t = time.monotonic()
                    result = judge_image(group, model=model, endpoint=endpoint,
                        api_key=os.environ["OPENAI_API_KEY"], thinking=plan["thinking"],
                        timeout=90, max_retries=2, max_output_tokens=4096)
                    append(details / "judge_attempts.jsonl", result)
                    if result.get("judge_fatal_error"):
                        raise RuntimeError("Judge returned a permanent API failure; inspect private attempt journal")
                    judgments = {x["claim_id"]: x for x in result.get("judgments") or []}
                    for row in group:
                        j = judgments.get(row["claim_id"])
                        save(row, {"label": j["label"] if j else None,
                                   "evidence": j["evidence"] if j else None,
                                   "error": result.get("judge_error"),
                                   "elapsed_seconds_batch": round(time.monotonic() - t, 4)})
                    print(json.dumps(status("running")), flush=True)
            output = [predictions[row["case_id"]] for row in rows]
            temp = details / "verified.jsonl.tmp"
            temp.write_text("".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in output), encoding="utf-8")
            temp.replace(details / "verified.jsonl")
            state = status("complete")
            state["predictions_sha256"] = sha(details / "verified.jsonl")
            write_json(root / "summary.json", state)
        except Exception as exc:
            status("failed", str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("spancalib", "deepseek", "faithscore"), required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/root/autodl-tmp/cache/visual-verifiers"))
    parser.add_argument("--llava-root", type=Path, default=Path("/root/autodl-tmp/cache/llava-v1.5-13b"))
    parser.add_argument("--env", type=Path, default=REPO / ".env")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    run(parser.parse_args())
