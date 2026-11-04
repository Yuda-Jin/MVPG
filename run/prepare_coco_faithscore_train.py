"""Freeze and download a disjoint COCO train2014 pool without exposing captions.

Only the ``images`` metadata of the official caption annotation file is used.
The emitted model input contains exactly id, image, and question. Existing
evaluation image filenames and explicitly supplied calibration/reference
manifests are excluded before a deterministic sample is drawn.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.request

from PIL import Image


QUESTION = "Describe the image in detail."
IMAGE_BASE = "https://s3.amazonaws.com/images.cocodataset.org/train2014/"
TRAIN_NAME = re.compile(r"COCO_train2014_(\d{12})\.jpg\Z")
COCO_NAME = re.compile(r"(?:COCO_(?:train|val)201[47]_)?(\d{12})\.(?:jpg|jpeg|png)\Z", re.I)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def metadata_images(path):
    """Read image metadata; captions are never returned or sent to the model."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    images = value.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("Caption annotations need a nonempty images metadata array")
    result = {}
    for row in images:
        image_id, filename = row.get("id"), row.get("file_name")
        match = TRAIN_NAME.fullmatch(filename) if isinstance(filename, str) else None
        if (not isinstance(image_id, int) or isinstance(image_id, bool)
                or image_id < 0 or not match or int(match.group(1)) != image_id):
            raise ValueError("Expected canonical train2014 image IDs and filenames")
        if image_id in result:
            raise ValueError("Duplicate image ID in caption image metadata")
        result[image_id] = {"image_id": image_id, "filename": filename}
    return [result[index] for index in sorted(result)]


def coco_id(value):
    if not isinstance(value, str) or len(value) > 1024:
        return None
    match = COCO_NAME.fullmatch(value.replace("\\", "/").rsplit("/", 1)[-1].split("?", 1)[0])
    return int(match.group(1)) if match else None


def manifest_ids(value):
    ids = set()
    if isinstance(value, list):
        for row in value:
            ids.update(manifest_ids(row))
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"image_id", "coco_image_id"} and str(item).isdigit():
                ids.add(int(item))
            elif key == "id" and isinstance(item, str):
                match = re.fullmatch(r"(?:coco_(?:train|val)201[47]_)?(\d{12})", item, re.I)
                if match:
                    ids.add(int(match.group(1)))
            if key in {"image", "image_path", "filename", "file_name"}:
                index = coco_id(item)
                if index is not None:
                    ids.add(index)
            if isinstance(item, (dict, list)):
                ids.update(manifest_ids(item))
    return ids


def exclusions(eval_root, manifests):
    root = Path(eval_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    # Do not parse annotations here: captions_train2014.json includes every
    # candidate image, and would incorrectly exclude the entire training split.
    eval_rows = []
    ids = set()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            index = coco_id(path.name)
            if index is not None:
                ids.add(index)
                eval_rows.append({"path": str(path.relative_to(root)), "image_id": index})
    sources = []
    for source in manifests:
        path = Path(source).resolve()
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
        if path.suffix == ".jsonl":
            value = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            value = json.loads(text)
        found = manifest_ids(value)
        ids.update(found)
        sources.append({"path": str(path), "sha256": digest(raw), "recognized_images": len(found)})
    return ids, {"eval_root": str(root), "eval_image_references": eval_rows,
                 "explicit_manifests": sources, "recognized_unique_ids": len(ids),
                 "excluded_ids_sha256": digest(canonical(sorted(ids))),
                 "scope": "Recognizable global COCO IDs in actual evaluation image filenames and explicit manifests; unrelated non-COCO filenames are not certified disjoint."}


def select_images(images, excluded, *, size, seed):
    candidates = [row for row in images if row["image_id"] not in excluded]
    if not 0 < size <= len(candidates):
        raise ValueError(f"Need {size} training images, only {len(candidates)} eligible")
    return sorted(random.Random(seed).sample(candidates, size), key=lambda row: row["image_id"])


def check_image(path, expected=None):
    path = Path(path)
    raw = path.read_bytes()
    with Image.open(path) as image:
        if image.format != "JPEG":
            raise ValueError(f"Expected a JPEG: {path.name}")
        image.verify()
    # verify() alone can accept a truncated JPEG payload; force full decoding.
    with Image.open(path) as image:
        image.load()
        width, height = image.size
    receipt = {"filename": path.name, "bytes": len(raw), "sha256": digest(raw),
               "width": width, "height": height}
    if expected and any(receipt[key] != expected[key] for key in receipt):
        raise ValueError(f"Frozen downloaded image has changed: {path.name}")
    return receipt


def download_one(row, image_root, *, expected=None, attempts=3, timeout=45):
    target = Path(image_root) / row["filename"]
    if target.exists():
        return check_image(target, expected)
    temporary = target.with_name("." + target.name + ".part")
    last_error = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(IMAGE_BASE + row["filename"], headers={"User-Agent": "MVPG-COCO-training/1"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(20 * 1024 * 1024 + 1)
            if not raw or len(raw) > 20 * 1024 * 1024:
                raise ValueError("Empty or unexpectedly large image payload")
            with temporary.open("wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            receipt = check_image(temporary)
            receipt["filename"] = target.name
            if expected and receipt != expected:
                raise ValueError(f"Downloaded source changed: {target.name}")
            os.replace(temporary, target)
            return receipt
        except Exception as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 4))
    raise RuntimeError(f"Failed to download {target.name} after {attempts} attempts: {last_error}") from last_error


def read_receipts(path):
    if not path.exists():
        return {}
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    result, valid_bytes = {}, 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError("Download journal contains a corrupt completed record")
            atomic_write(path.with_suffix(".interrupted-tail"), line)
            atomic_write(path, data[:valid_bytes])
            break
        prior = result.get(row["filename"])
        if prior is not None and prior != row:
            raise ValueError("Conflicting receipts in the download journal")
        result[row["filename"]] = row
        valid_bytes += len(line)
    return result


def prepare(args):
    captions, output = Path(args.captions_json).resolve(), Path(args.output_dir).resolve()
    images = metadata_images(captions)
    excluded, audit = exclusions(args.eval_root, args.exclude_manifest)
    selected = select_images(images, excluded, size=args.size, seed=args.seed)
    identity = {"schema": "faithscore_coco_train2014_pool_v1", "captions_json": str(captions),
                "captions_json_sha256": digest(captions.read_bytes()), "source_images": len(images),
                "source_usage": "Only image IDs and filenames; no captions or answers enter model inputs.",
                "official_split": "train2014", "image_base_url": IMAGE_BASE,
                "size": args.size, "seed": args.seed, "question": QUESTION,
                "excluded_overlap_count": len({row['image_id'] for row in images} & excluded),
                "exclusion_audit": audit, "selected": selected}
    manifest_path = output / "manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Frozen training pool differs from current source, selection, or exclusions")
    else:
        atomic_write(manifest_path, canonical(identity))
    image_root = output / "images"
    image_root.mkdir(exist_ok=True)
    journal = output / "downloaded.jsonl"
    receipts = read_receipts(journal)
    selected_names = {row["filename"] for row in selected}
    if set(receipts) - selected_names:
        raise ValueError("Download receipts contain images outside the frozen pool")
    missing_with_receipt = [name for name in receipts if not (image_root / name).is_file()]
    if missing_with_receipt:
        raise ValueError("Previously verified training images are missing; recover the files before resuming")
    status = {"stage": "downloading", "selected": len(selected), "completed": 0,
              "manifest_sha256": digest(manifest_path.read_bytes())}
    atomic_write(output / "status.json", canonical(status))
    print(json.dumps({"stage": "pool_frozen", "images": len(selected), "output": str(output),
                      "excluded_training_ids": identity["excluded_overlap_count"]}), flush=True)
    failure = None
    with journal.open("ab") as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, row, image_root, expected=receipts.get(row["filename"]),
                               attempts=args.attempts, timeout=args.timeout): row for row in selected}
        completed = 0
        try:
            for future in as_completed(futures):
                receipt = future.result()
                if receipt["filename"] not in receipts:
                    handle.write(canonical(receipt)); handle.flush(); os.fsync(handle.fileno())
                    receipts[receipt["filename"]] = receipt
                completed += 1
                if completed % 50 == 0 or completed == len(selected):
                    status["completed"] = completed
                    atomic_write(output / "status.json", canonical(status))
                    print(json.dumps({"stage": "downloading", "completed": completed,
                                      "selected": len(selected)}), flush=True)
        except Exception as error:
            failure = error
            for future in futures:
                future.cancel()
            status.update(stage="failed", completed=completed, error=str(error))
            atomic_write(output / "status.json", canonical(status))
    if failure is not None:
        raise failure
    records = [{"id": f"coco_train2014_{row['image_id']:012d}",
                "image": str(image_root / row["filename"]), "question": QUESTION} for row in selected]
    records_raw = b"".join(canonical(row) for row in records)
    inputs = output / "images.jsonl"
    if inputs.exists() and inputs.read_bytes() != records_raw:
        raise ValueError("Existing model-input manifest changed")
    atomic_write(inputs, records_raw)
    integrity = {"schema": "faithscore_coco_train2014_integrity_v1", "images": len(receipts),
                 "manifest_sha256": digest(manifest_path.read_bytes()),
                 "images_jsonl_sha256": digest(records_raw),
                 "image_receipts_sha256": digest(canonical([receipts[name] for name in sorted(receipts)])),
                 "image_bytes": sum(row["bytes"] for row in receipts.values())}
    atomic_write(output / "integrity.json", canonical(integrity))
    status.update(stage="complete", completed=len(selected), inputs=str(inputs), **integrity)
    atomic_write(output / "status.json", canonical(status))
    print(json.dumps(status), flush=True)
    return status


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--captions-json", required=True)
    result.add_argument("--eval-root", required=True)
    result.add_argument("--exclude-manifest", action="append", default=[])
    result.add_argument("--output-dir", required=True)
    result.add_argument("--size", type=int, default=5000)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--attempts", type=int, default=3)
    result.add_argument("--timeout", type=float, default=45)
    return result


if __name__ == "__main__":
    args = parser().parse_args()
    if not 1 <= args.workers <= 32 or args.attempts < 1 or args.timeout <= 0:
        raise ValueError("Invalid download concurrency, retry count, or timeout")
    prepare(args)
