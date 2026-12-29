"""AutoDL MME and image-only ScienceQA evaluation.

Run from the original jobs directory, or pass --jobs path/to/jobs.json.
Each entry maps a model name to [released_model_spec_path, optional_LoRA_path].
Use separate output directories for different checkpoints or spec revisions.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

TASKS = {"MME": 2374, "ScienceQA_TEST": 2017}
COGNITION = {"commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning"}
SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[1]


def read(path):
    return path.read_text(encoding="utf-8")


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def source_root(key):
    if os.environ.get("S"):
        return Path(os.environ["S"]) / ("source_hwllava" if key == "hwllava" else "source")
    return REPO


def prompt(task, row):
    if task == "MME":
        return row["question"]
    lines = [x for x in (row["hint"], row["question"]) if x]
    lines.extend(c + ". " + row[c] for c in "ABCDE" if row.get(c))
    lines.append("Answer with the option's letter from the given choices directly.")
    return "\n".join(lines)


def prediction(task, text):
    if task == "MME":
        match = re.search(r"\b(yes|no)\b", text.lower()[:4])
    else:
        match = re.match(r"(?i)^\s*(?:(?:the )?(?:correct )?answer(?: is|:)?\s*)?[\s(*]*([A-E])\b", text)
    return match.group(1).upper() if match else ""


def mme_scores(answers):
    categories = {}
    for answer in answers:
        groups = categories.setdefault(answer["category"], {})
        groups.setdefault(answer["image"], []).append(answer["ok"])
    if len(categories) != 14 or any(len(v) != 2 for groups in categories.values() for v in groups.values()):
        raise ValueError("MME requires 14 categories and two answers per image in each category")
    scores = {"Perception": 0, "Cognition": 0}
    detail = {}
    for category, groups in categories.items():
        value = 100 * sum(sum(v) / 2 + all(v) for v in groups.values()) / len(groups)
        detail[category] = value
        scores["Cognition" if category in COGNITION else "Perception"] += value
    scores["MME"] = scores["Cognition"] + scores["Perception"]
    return scores, detail


def resume(path):
    answers = {}
    if path.exists():
        with path.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                answers[row["index"]] = row
    return answers


def evaluate(generation, bundle, data_root, output):
    from PIL import Image

    csv.field_size_limit(10_000_000)
    scores = {}
    llava = bundle.backend == "llava15"
    generate = generation.llava_results if llava else generation.qwen_results
    for task, count in TASKS.items():
        with (data_root / (task + ".tsv")).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        if len(rows) != count or len({r["index"] for r in rows}) != count:
            raise ValueError(f"{task} requires {count} unique questions")
        images = {}
        for row in rows:
            image = row.pop("image")
            images[row["index"]] = image if len(image) > 50 else images[image]
            row["prompt"] = prompt(task, row)
        path = output / (task + ".jsonl")
        answers = resume(path)
        todo = sorted((r for r in rows if r["index"] not in answers), key=lambda r: len(r["prompt"]))
        print(task, len(todo), time.ctime(), flush=True)
        # The cloud run reused POPE's 64-token generation settings with task-specific prompts.
        original = generation.image_key, generation.open_rgb, generation.prompt_text
        generation.image_key = lambda benchmark, row, index, root: row["index"]
        generation.open_rgb = lambda key, *_: Image.open(io.BytesIO(base64.b64decode(images[key]))).convert("RGB")
        generation.prompt_text = lambda benchmark, row: row["prompt"]
        try:
            with path.open("a", buffering=1, encoding="utf-8", newline="\n") as stream:
                for item, text in generate(bundle, "pope", todo, None, 16 if llava else 4, batch_audit={}):
                    row = item["row"]
                    pred = prediction(task, text)
                    answer = dict(index=row["index"], prompt=row["prompt"], answer=row["answer"],
                                  raw=text, pred=pred, ok=pred == row["answer"].upper(),
                                  category=row["category"], image=row.get("image_path"))
                    stream.write(json.dumps(answer) + "\n")
                    answers[row["index"]] = answer
                    if len(answers) % 100 == 0:
                        print(time.ctime(), len(answers))
        finally:
            generation.image_key, generation.open_rgb, generation.prompt_text = original
        if set(answers) != set(images):
            raise ValueError(f"Incomplete or unexpected {task} answers")
        scores[task + "_invalid"] = sum(not a["pred"] for a in answers.values())
        if task == "MME":
            metrics, detail = mme_scores(answers.values())
            scores.update(metrics)
            save(output / "categories.json", detail)
        else:
            scores["ScienceQA_IMG"] = 100 * sum(a["ok"] for a in answers.values()) / count
        print(scores)
    save(output / "score.json", scores)


def worker(key, spec, adapter, data_root, output):
    sys.path.insert(0, str(source_root(key)))
    from mvpg_run import released_generation as generation

    bundle = generation.load_released_model(spec, device="cuda")
    if adapter:
        from peft import PeftModel
        bundle.model = PeftModel.from_pretrained(bundle.model, str(adapter), is_trainable=False).merge_and_unload().eval()
    evaluate(generation, bundle, data_root, output)


def queue(args, jobs):
    import fcntl

    root = args.output_dir
    done, failed = {}, []
    order = sorted(jobs, key=lambda k: 0 if k.startswith("LRM") else 1 if k.startswith("base") else 2)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in order:
            if shutil.disk_usage(root).free < 1024**3:
                raise RuntimeError("Less than 1 GiB available")
            target = root / key
            target.mkdir(exist_ok=True)
            save(root / "status.json", dict(active=key, done=list(done), failed=failed))
            if not (target / "score.json").exists():
                spec = json.loads(read(args.jobs.parent / jobs[key][0]))
                py = args.qwen_python if "qwen" in spec["base_model"]["repo_id"].lower() else sys.executable
                env = dict(os.environ, PYTHONPATH=str(source_root(key)), OMP_NUM_THREADS="6", MKL_NUM_THREADS="6",
                           TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                command = [py, "-u", str(SCRIPT), key, "--jobs", str(args.jobs),
                           "--data-root", str(args.data_root), "--output-dir", str(root)]
                print(time.ctime(), key, py, flush=True)
                with (target / "log").open("a", encoding="utf-8") as log:
                    try:
                        subprocess.run(command, stdout=log, stderr=log, env=env, check=True)
                    except (OSError, subprocess.CalledProcessError) as error:
                        print(error)
                        failed.append(key)
                        continue
            done[key] = json.loads(read(target / "score.json"))
            save(root / "summary.json", done)
            with (root / "results.tmp").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["model", *done[key]])
                writer.writeheader()
                for name, scores in done.items():
                    writer.writerow(dict(model=name, **scores))
            (root / "results.tmp").replace(root / "results.csv")
        save(root / "status.json", dict(active=None, done=list(done), failed=failed))
    return int(bool(failed))


def main(argv=None):
    legacy_qwen = Path("/root/autodl-tmp/envs/mvpg-qwen-release/bin/python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="Evaluate one jobs.json entry instead of the full Linux queue")
    parser.add_argument("--jobs", type=Path, default=Path("jobs.json"))
    parser.add_argument("--data-root", type=Path, help="TSV directory, defaults to the jobs directory")
    parser.add_argument("--output-dir", type=Path, help="Output directory, defaults to the jobs directory")
    parser.add_argument("--qwen-python", default=os.environ.get(
        "QWEN_PYTHON", str(legacy_qwen) if legacy_qwen.is_file() else sys.executable))
    args = parser.parse_args(argv)
    args.jobs = args.jobs.resolve()
    args.data_root = (args.data_root or args.jobs.parent).resolve()
    args.output_dir = (args.output_dir or args.jobs.parent).resolve()
    jobs = json.loads(read(args.jobs))
    if not jobs or any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key) for key in jobs):
        parser.error("Expected nonempty jobs with plain model names")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.model is None:
        return queue(args, jobs)
    if args.model not in jobs:
        parser.error("Unknown model in jobs.json")
    path, adapter = jobs[args.model]
    spec = json.loads(read(args.jobs.parent / path))
    target = args.output_dir / args.model
    target.mkdir(exist_ok=True)
    worker(args.model, spec, args.jobs.parent / adapter if adapter else None, args.data_root, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
