"""Generate the fixed five evaluation answer sets from audited public weights.

Entrypoint: python -m mvpg_run.released_generation --model-spec spec.json
--benchmark qa|mmhal|pope|amber|object --data-root ... --output ... .
No judge API is called here. Outputs retain source order and existing schemas.
"""
from __future__ import annotations

import argparse
import base64
import copy
import gc
import io
import json
from pathlib import Path

from mvpg_run.eval_batch import BoundedImageCache, ordered_batch_map, validate_batch_size
from mvpg_run.released_models import load_released_model, sha256

REPO = Path(__file__).resolve().parents[1]
COUNTS = {"qa": 90, "mmhal": 96, "pope": 3000, "amber": 1004, "object": 300}


def sources(data_root):
    root = REPO / "eval_llava_rlhf_coco"
    return {"qa": root / "llava/qa90_questions.jsonl", "mmhal": data_root / "mmhal/response_template.json",
            "pope": root / "pope/coco_pope_adversarial.jsonl",
            "amber": root / "AMBER_data/query/query_generative.json",
            "object": root / "object_hal/obj_halbench_300_with_image.jsonl"}


def read_questions(benchmark, source):
    with Path(source).open(encoding="utf-8") as stream:
        rows = json.load(stream) if benchmark in {"mmhal", "amber"} else [json.loads(line) for line in stream if line.strip()]
    if len(rows) != COUNTS[benchmark]:
        raise ValueError(f"{benchmark} needs exactly {COUNTS[benchmark]} source rows")
    if benchmark in {"qa", "pope", "amber"}:
        key = "id" if benchmark == "amber" else "question_id"
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError("Source IDs are not unique")
    if benchmark == "amber" and any(row["id"] >= 1005 for row in rows):
        raise ValueError("Only AMBER generative queries are permitted")
    return rows


def prompt_text(benchmark, row):
    text = row["query"] if benchmark == "amber" else row["question"] if benchmark in {"mmhal", "object"} else row["text"]
    return text + ("\nAnswer the question using a single word or phrase." if benchmark == "pope" else "")


def image_key(benchmark, row, index, data_root):
    if benchmark == "object":
        return f"embedded:{index}"
    if benchmark == "mmhal":
        return str(data_root / "mmhal/images" / Path(row["image_src"]).name)
    if benchmark == "amber":
        return str(data_root / "AMBER/image" / row["image"])
    return str(data_root / ("coco/train2017" if benchmark == "qa" else "coco/val2014") / row["image"])


def open_rgb(key, benchmark, rows):
    from PIL import Image
    if key.startswith("embedded:"):
        index = int(key.split(":", 1)[1])
        with Image.open(io.BytesIO(base64.b64decode(rows[index]["image"], validate=True))) as source:
            return source.convert("RGB")
    try:
        with Image.open(key) as source:
            return source.convert("RGB")
    except FileNotFoundError:
        fallback = key.replace("train2017", "val2017")
        if benchmark != "qa" or fallback == key:
            raise
        with Image.open(fallback) as source:
            return source.convert("RGB")


def square_pad(image, mean):
    from PIL import Image
    if image.width == image.height:
        return image
    canvas = Image.new("RGB", (max(image.size),) * 2, tuple(int(float(v) * 255) for v in mean))
    canvas.paste(image, ((canvas.width - image.width) // 2, (canvas.height - image.height) // 2))
    return canvas


def answer_record(benchmark, row, index, text, model_id, *, image_path=None):
    if not isinstance(text, str):
        raise ValueError("Model output must be text")
    if benchmark == "mmhal":
        out = copy.deepcopy(row)
        out.update(id=index, model_answer=text, image_path=image_path)
        return out
    if benchmark == "amber":
        return {"id": row["id"], "response": text}
    import hashlib
    question_id = index if benchmark == "object" else row["question_id"]
    result = {"question_id": question_id, "prompt": row["question"] if benchmark == "object" else row["text"],
              "text": text, "answer_id": hashlib.sha256(f"{model_id}:{benchmark}:{question_id}".encode()).hexdigest()[:16],
              "model_id": model_id, "metadata": {}}
    if benchmark == "object":
        result["image_id"] = row["image_id"]
    return result


def retry_cuda_batches(predict_batch, device, audit=None):
    """Reduce only the batch size after CUDA OOM and keep decoded answers in order."""
    import torch

    if audit is None:
        audit = {}
    audit.update(cuda_oom_retries=0, cuda_oom_reductions=[], successful_batch_counts={})
    is_cuda = torch.device(device).type == "cuda"
    batch_limit = None

    def predict(batch):
        nonlocal batch_limit
        answers = []
        start = 0
        while start < len(batch):
            size = min(len(batch) - start, batch_limit or len(batch))
            try:
                decoded = list(predict_batch(batch[start:start + size]))
            except torch.cuda.OutOfMemoryError as error:
                if not is_cuda:
                    raise
                if size == 1:
                    index = batch[start]["index"]
                    raise torch.cuda.OutOfMemoryError(
                        f"CUDA OOM at batch size 1 for source row {index}: {error}") from error
            else:
                if len(decoded) != size:
                    raise ValueError("Batch prediction count does not match input count")
                counts = audit["successful_batch_counts"]
                counts[size] = counts.get(size, 0) + 1
                answers.extend(decoded)
                start += size
                continue

            # Run cleanup outside the except block so the failed traceback
            # has released its references to tensors before the next attempt.
            gc.collect()
            torch.cuda.empty_cache()
            batch_limit = size // 2
            audit["cuda_oom_retries"] += 1
            audit["cuda_oom_reductions"].append({"attempted_size": size, "retry_size": batch_limit})
            print(f"CUDA OOM: reducing the generation batch from {size} to {batch_limit}", flush=True)
        return answers

    return predict


def llava_results(bundle, benchmark, rows, data_root, batch_size, *, batch_audit=None):
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates, SeparatorStyle
    from llava.mm_utils import tokenizer_image_token
    from mvpg_run.eval_batch import generate_equal_length_batch
    image_token = DEFAULT_IMAGE_TOKEN
    if getattr(bundle.model.config, "mm_use_im_start_end", False):
        image_token = DEFAULT_IM_START_TOKEN + image_token + DEFAULT_IM_END_TOKEN

    def prepared():
        for index, row in enumerate(rows):
            conv = conv_templates["llava_v1"].copy()
            conv.append_message(conv.roles[0], image_token + "\n" + prompt_text(benchmark, row))
            conv.append_message(conv.roles[1], None)
            yield {"index": index, "row": row, "image_path": image_key(benchmark, row, index, data_root),
                   "input_ids": tokenizer_image_token(conv.get_prompt(), bundle.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"),
                   "stop_str": conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2,
                   "max_new_tokens": 64 if benchmark == "pope" else 1024}

    def preprocess(key):
        image = square_pad(open_rgb(key, benchmark, rows), bundle.image_processor.image_mean)
        return bundle.image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
    cache = BoundedImageCache(preprocess, max_size=32)
    def predict(batch):
        return generate_equal_length_batch(bundle.model, bundle.tokenizer, batch, cache,
            device=bundle.device, compute_dtype=bundle.dtype, temperature=0.0, num_beams=1)
    # The existing MMHal/ObjectHal evaluators are singleton; preserve this.
    effective = 1 if benchmark in {"mmhal", "object"} else batch_size
    return ordered_batch_map(prepared(), retry_cuda_batches(predict, bundle.device, batch_audit),
                             batch_size=effective,
                             batch_key=lambda item: (item["input_ids"].numel(), item["max_new_tokens"]))


def qwen_results(bundle, benchmark, rows, data_root, batch_size, *, batch_audit=None):
    import torch
    processor = bundle.image_processor
    # Follows the official Qwen2.5-VL model card's native chat+processor API.
    # https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
    def prepared():
        for index, row in enumerate(rows):
            yield {"index": index, "row": row, "image_path": image_key(benchmark, row, index, data_root),
                   "max_new_tokens": 64 if benchmark == "pope" else 1024}
    def predict(batch):
        texts, images = [], []
        for item in batch:
            image = open_rgb(item["image_path"], benchmark, rows)
            messages = [{"role": "user", "content": [{"type": "image", "image": image},
                        {"type": "text", "text": prompt_text(benchmark, item["row"])}]}]
            texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            images.append(image)
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(bundle.device)
        with torch.inference_mode():
            outputs = bundle.model.generate(**inputs, do_sample=False, num_beams=1,
                max_new_tokens=batch[0]["max_new_tokens"], use_cache=True)
        prefix_length = inputs["input_ids"].shape[1]
        if outputs.shape[0] != len(batch) or not torch.equal(outputs[:, :prefix_length], inputs["input_ids"]):
            raise ValueError("Unexpected Qwen generation prefix or count")
        return [text.strip() for text in processor.batch_decode(outputs[:, prefix_length:],
                skip_special_tokens=True, clean_up_tokenization_spaces=False)]
    effective = 1 if benchmark in {"mmhal", "object"} else batch_size
    return ordered_batch_map(prepared(), retry_cuda_batches(predict, bundle.device, batch_audit),
                             batch_size=effective,
                             batch_key=lambda item: item["max_new_tokens"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-spec", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, choices=tuple(COUNTS))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    validate_batch_size(args.batch_size)
    args.data_root = args.data_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        raise FileExistsError("Existing generated answers are not overwritten; resume through the stage runner")
    spec = json.loads(args.model_spec.read_text(encoding="utf-8"))
    source = sources(args.data_root)[args.benchmark]
    rows = read_questions(args.benchmark, source)
    bundle = load_released_model(spec, device=args.device)
    batch_audit = {}
    predictions = (llava_results if bundle.backend == "llava15" else qwen_results)(
        bundle, args.benchmark, rows, args.data_root, args.batch_size, batch_audit=batch_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = []
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        if args.benchmark == "mmhal":
            stream.write("[\n")
        for item, text in predictions:
            if item["index"] != len(completed):
                raise ValueError("Generated answers lost the original source order")
            record = answer_record(args.benchmark, item["row"], item["index"], text, spec["id"], image_path=item["image_path"])
            if args.benchmark == "mmhal" and completed:
                stream.write(",\n")
            stream.write(json.dumps(record, ensure_ascii=False) + ("\n" if args.benchmark != "mmhal" else ""))
            stream.flush()
            completed.append(item["index"])
            print(f"{args.benchmark}: {len(completed)}/{len(rows)}", flush=True)
        if len(completed) != COUNTS[args.benchmark]:
            raise ValueError("Incomplete model generation; no completion receipt produced")
        if args.benchmark == "mmhal":
            stream.write("\n]\n")
    receipt = {"schema": "released_generation_v1", "benchmark": args.benchmark, "answer_count": len(completed),
               "model_spec_sha256": sha256(args.model_spec), "source_sha256": sha256(source),
               "answer_sha256": sha256(args.output), "model_id": spec["id"], "backend": bundle.backend,
               "batch_size_requested": args.batch_size,
               "batch_size_effective": 1 if args.benchmark in {"mmhal", "object"} else args.batch_size,
               "batch_execution": batch_audit,
               "generation": {"temperature": 0.0, "num_beams": 1, "image_aspect_ratio": "pad" if bundle.backend == "llava15" else "native_processor",
                              "max_new_tokens": 64 if args.benchmark == "pope" else 1024,
                              "precision": "bfloat16", "chat_template": "llava_v1" if bundle.backend == "llava15" else "native_qwen25vl"},
               "load_audit": bundle.audit}
    import torch

    if torch.device(bundle.device).type == "cuda":
        receipt["cuda_memory_peak_mib"] = {
            "allocated": round(torch.cuda.max_memory_allocated(bundle.device) / 2**20, 2),
            "reserved": round(torch.cuda.max_memory_reserved(bundle.device) / 2**20, 2),
        }
    receipt_path = Path(str(args.output) + ".generation.json")
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
