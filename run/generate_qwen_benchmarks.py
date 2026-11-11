"""Evaluate a sealed Qwen LoRA using the established released-Qwen benchmark path.

Questions, native chat/image processing, singleton MMHal/ObjectHal execution,
answer schemas and greedy limits match released_generation.qwen_results.
No scoring API is called here; the retention runner preserves the usual judges.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from run.evaluate_checkpoint import checkpoint_info, read, require, sha
from mvpg_run.released_generation import COUNTS, answer_record, qwen_results, read_questions


def native_generation_settings(model_base):
    """Record native inference defaults without applying training overrides."""
    path = Path(model_base) / "generation_config.json"
    require(path.is_file(), "Qwen native generation_config.json is missing")
    config = read(path)
    # Transformers GenerationConfig defaults to 1.0 when the file omits this.
    penalty = config.get("repetition_penalty", 1.0)
    require(type(penalty) in (int, float) and math.isfinite(penalty) and penalty > 0,
            "Invalid native Qwen repetition penalty")
    return {"repetition_penalty": float(penalty), "native_generation_config_sha256": sha(path)}


def validate_receipt(output, info, source, benchmark, batch_size):
    receipt = read(Path(str(output) + ".generation.json"))
    expected = {
        "schema": "qwen25vl_checkpoint_generation_v1", "benchmark": benchmark,
        "checkpoint": info["checkpoint"], "adapter_sha256": info["adapter_sha256"],
        "model_base": info["model_base"], "student_family": "qwen25_vl",
        "qwen_processor": info["qwen_processor"], "source_sha256": sha(source),
        "answer_sha256": sha(output), "answer_count": COUNTS[benchmark],
        "batch_size_requested": batch_size,
        "batch_size_effective": 1 if benchmark in {"mmhal", "object"} else batch_size,
        "generation": {"temperature": 0.0, "num_beams": 1, "precision": "bf16",
                       "max_new_tokens": 64 if benchmark == "pope" else 1024,
                       "image_aspect_ratio": "native_processor", "chat_template": "native_qwen25vl",
                       **native_generation_settings(info["model_base"])},
    }
    require(all(receipt.get(key) == value for key, value in expected.items()),
            "Qwen generation receipt differs from the checkpoint, questions or native decoding protocol")


def write_predictions(output, predictions, benchmark, rows, model_id):
    """Keep streamed answers in the exact source order and existing scorer format."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        if benchmark == "mmhal":
            stream.write("[\n")
        for item, text in predictions:
            require(item["index"] == count and item["row"] == rows[count],
                    "Qwen benchmark generation changed question order")
            row = answer_record(benchmark, item["row"], count, text, model_id,
                                image_path=item["image_path"])
            if benchmark == "mmhal" and count:
                stream.write(",\n")
            stream.write(json.dumps(row, ensure_ascii=False) + ("" if benchmark == "mmhal" else "\n"))
            stream.flush()
            count += 1
            print(f"{benchmark}: {count}/{len(rows)}", flush=True)
        require(count == len(rows) == COUNTS[benchmark], "Incomplete Qwen benchmark generation")
        if benchmark == "mmhal":
            stream.write("\n]\n")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, choices=tuple(COUNTS))
    parser.add_argument("--question-file", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    require(args.batch_size > 0, "Batch size must be positive")
    output = args.output.expanduser().resolve()
    receipt_path = Path(str(output) + ".generation.json")
    require(not output.exists() and not receipt_path.exists(), "Existing Qwen answers or receipt must not be overwritten")
    info = checkpoint_info(args.checkpoint)
    require(info.get("student_family") == "qwen25_vl", "Expected a sealed Qwen2.5-VL checkpoint")
    rows = read_questions(args.benchmark, args.question_file)
    from mvpg_run.claim_feedback.qwen_backend import Qwen25VLBackend
    settings = info["qwen_processor"]
    backend = Qwen25VLBackend(info["model_base"], device=args.device, precision="bf16",
        train=False, adapter_path=info["checkpoint"], min_pixels=settings["min_pixels"],
        max_pixels=settings["max_pixels"], attn_implementation=settings["attn_implementation"])
    require(backend.processor_settings == settings, "Loaded native Qwen processor differs from the sealed training processor")
    native = native_generation_settings(info["model_base"])
    require(backend.model.generation_config.repetition_penalty == native["repetition_penalty"],
            "Loaded Qwen evaluation repetition penalty differs from its native generation configuration")
    backend.model.eval()
    bundle = SimpleNamespace(model=backend.model, image_processor=backend.processor, device=args.device)
    batch_audit = {}
    predictions = qwen_results(bundle, args.benchmark, rows, args.data_root.resolve(),
                               args.batch_size, batch_audit=batch_audit)
    count = write_predictions(output, predictions, args.benchmark, rows, Path(info["model_base"]).name)
    receipt = {"schema": "qwen25vl_checkpoint_generation_v1", "benchmark": args.benchmark,
        "checkpoint": info["checkpoint"], "adapter_sha256": info["adapter_sha256"],
        "model_base": info["model_base"], "student_family": "qwen25_vl",
        "qwen_processor": settings, "source_sha256": sha(args.question_file),
        "answer_sha256": sha(output), "answer_count": count,
        "batch_size_requested": args.batch_size,
        "batch_size_effective": 1 if args.benchmark in {"mmhal", "object"} else args.batch_size,
        "batch_execution": batch_audit,
        "generation": {"temperature": 0.0, "num_beams": 1, "precision": "bf16",
            "max_new_tokens": 64 if args.benchmark == "pope" else 1024,
            "image_aspect_ratio": "native_processor", "chat_template": "native_qwen25vl", **native},
        "implementation_sha256": {str(REPO / name): sha(REPO / name) for name in (
            "run/generate_qwen_benchmarks.py", "mvpg_run/released_generation.py",
            "mvpg_run/claim_feedback/qwen_backend.py")}}
    import torch
    if torch.device(args.device).type == "cuda":
        receipt["cuda_memory_peak_mib"] = {
            "allocated": torch.cuda.max_memory_allocated(args.device) / 2**20,
            "reserved": torch.cuda.max_memory_reserved(args.device) / 2**20}
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    validate_receipt(output, info, args.question_file, args.benchmark, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
