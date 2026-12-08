"""Prepare author-released FaithScore fact labels for verifier evaluation only.

The public release has answer-level records, not separate rater ballots. Repeated
image/exact-fact pairs are deduplicated without voting; conflicting labels are
excluded and audited. Its README's label descriptions appear reversed relative
to the released examples, so label polarity is an explicit required argument.
This utility never generates facts, calls a model, or manufactures human labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mvpg_run.claim_feedback.diagnostics import validate_cases

SOURCE_URL = "https://raw.githubusercontent.com/bcdnlp/FAITHSCORE/main/annotation.jsonl"
README_URL = "https://github.com/bcdnlp/FAITHSCORE#annotation-data"
PROTOCOL = "faithscore_released_human_facts_exact_dedup_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def validate_annotations(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Author annotation input must be a nonempty list")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "answer", "stage 1", "stage 2"}:
            raise ValueError("Expected the released id/answer/stage 1/stage 2 schema")
        if not isinstance(row["id"], str) or not re.fullmatch(r"[0-9]{12}", row["id"]):
            raise ValueError("COCO image ID must be a twelve-digit string")
        if not isinstance(row["answer"], str) or not row["answer"].strip():
            raise ValueError("Released answer must be nonempty text")
        for key in ("stage 1", "stage 2"):
            if not isinstance(row[key], dict):
                raise ValueError("Released annotation stages must be text-to-binary mappings")
            for text, label in row[key].items():
                if not isinstance(text, str) or not text.strip() or type(label) is not int or label not in (0, 1):
                    raise ValueError("Released labels must be literal integer 0/1 with nonempty text")
    return rows


def load_annotations(path):
    result = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    result.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"Invalid annotation JSON on line {line_number}") from exc
    return validate_annotations(result)


def prepare(rows, image_root, *, one_means, source_sha256=None,
            allow_missing_images=False, reference_cases=None):
    """Return inference cases, separate released-label cases, and an audit.

    ``one_means`` must be selected explicitly after checking the release's
    polarity. The current public examples and image spot-check support mapping
    1->supported, despite the README saying 1->hallucination. This utility keeps
    the original binary values and does not relabel any individual example.
    """
    validate_annotations(rows)
    if one_means not in ("supported", "unsupported"):
        raise ValueError("one_means must explicitly be supported or unsupported")
    root = Path(image_root).expanduser().resolve()
    grouped = defaultdict(list)
    for record_index, record in enumerate(rows):
        for fact_index, (text, label) in enumerate(record["stage 2"].items()):
            grouped[(record["id"], text)].append({
                "record_index": record_index, "fact_index": fact_index,
                "source_answer": record["answer"], "released_value": label})
    if not grouped:
        raise ValueError("No released fact labels")
    image_ids = sorted({row["id"] for row in rows})
    images = {image_id: root / f"COCO_val2014_{image_id}.jpg" for image_id in image_ids}
    missing = [image_id for image_id, path in images.items() if not path.is_file()]
    if missing and not allow_missing_images:
        raise FileNotFoundError(f"Missing {len(missing)}/{len(image_ids)} COCO images: {','.join(missing)}")
    hashes = {image_id: file_sha(path) for image_id, path in images.items() if path.is_file()}
    cases, gold, conflicts = [], [], []
    missing_unique = missing_raw = 0
    for (image_id, text), sources in sorted(grouped.items()):
        values = {source["released_value"] for source in sources}
        if len(values) != 1:
            conflicts.append({"coco_image_id": image_id, "claim_text": text,
                "released_values": sorted(values), "source_annotations": sources,
                "resolution": "exclude_all_conflicting_entries_no_vote"})
            continue
        if image_id not in hashes:
            missing_unique += 1
            missing_raw += len(sources)
            continue
        raw_label = next(iter(values))
        identifier = digest([PROTOCOL, image_id, text])
        case = {"case_id": "faithscore-gold-" + identifier,
            "claim_id": "faithscore-gold-" + identifier,
            "record_id": "faithscore-gold-coco-" + image_id,
            "image": str(images[image_id]), "image_group": "sha256:" + hashes[image_id],
            "split": "test", "analysis_role": "formal",
            "question": "Is the statement supported by the image?",
            # Whole fact is only a source anchor; it is not a generated caption
            # and does not provide an extra context hint to either verifier.
            "response": text, "claim_text": text, "kind": "untyped_author_fact",
            "source_spans": [[0, len(text)]],
            "source_span_scope": "whole_released_fact_not_token_alignment",
            "judge_label": None, "scores": {}}
        label = one_means if raw_label == 1 else ({"supported", "unsupported"} - {one_means}).pop()
        labeled = copy.deepcopy(case)
        labeled.update(gold_label=label, gold_released_value=raw_label,
            gold_reference="FaithScore author-released human annotations",
            gold_provenance={"dataset_url": SOURCE_URL, "source_sha256": source_sha256,
                "coco_image_id": image_id, "one_means": one_means,
                "source_annotations": sources,
                "dedup_policy": "exact_image_id_and_fact_text_label_consistent_only",
                "not_rater_ballots": True})
        cases.append(case)
        gold.append(labeled)
    validate_cases(cases)
    if not cases:
        raise ValueError("No locally available label-consistent facts remain")
    overlap = []
    if reference_cases is not None:
        previous = set()
        for row in reference_cases:
            match = re.fullmatch(r"COCO_val2014_([0-9]{12})\.jpg", Path(row["image"]).name)
            if match:
                previous.add(match.group(1))
        overlap = sorted(set(image_ids) & previous)
    manifest = {"schema": PROTOCOL, "source_url": SOURCE_URL,
        "source_sha256": source_sha256, "source_records": len(rows),
        "source_record_counts_per_image": dict(Counter(row["id"] for row in rows)),
        "source_images": len(image_ids), "source_raw_fact_entries": sum(len(r["stage 2"]) for r in rows),
        "source_exact_unique_image_facts": len(grouped),
        "source_raw_label_counts": dict(Counter(str(v) for r in rows for v in r["stage 2"].values())),
        "one_means": one_means, "one_means_selected_explicitly": True,
        "readme_label_polarity_caveat": "README descriptions appear reversed relative to the released examples; verify before interpreting labels.",
        "rater_metadata_available": False,
        "dedup_policy": "same_image_exact_text_once; exclude_any_conflicting_values; never vote across different answers",
        "conflicting_unique_facts": len(conflicts),
        "conflicting_raw_fact_entries": sum(len(row["source_annotations"]) for row in conflicts),
        "conflicts": conflicts, "missing_image_ids": missing,
        "missing_label_consistent_unique_facts": missing_unique,
        "missing_label_consistent_raw_entries": missing_raw,
        "available_images": len(hashes), "evaluated_images": len({c["image_group"] for c in cases}),
        "evaluated_unique_facts": len(cases), "gold_label_counts": dict(Counter(c["gold_label"] for c in gold)),
        "image_sha256": {str(images[image_id]): value for image_id, value in hashes.items()},
        "reference_case_image_overlap": overlap,
        "uses": "verifier evaluation only; not training or automatic pseudo-GT for new claims",
        "limitations": [
            "The public release contains consolidated fact labels, not per-rater ballots; the paper's voting cannot be reconstructed.",
            "Exact duplicates are removed; semantically equivalent paraphrases remain distinct.",
            "Released facts can contain ambiguous references, annotation errors or nonvisual content; labels are not newly adjudicated here.",
            "This exact-deduplicated subset is not the paper's original 1380-entry accuracy denominator.",
            "Label 0 is a released binary complement; it is not a separate three-state contradiction/uncertainty adjudication.",
            "All prepared examples are marked test; use of this public set for model selection must be disclosed."]}
    return cases, gold, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--one-means", required=True, choices=("supported", "unsupported"))
    parser.add_argument("--allow-missing-images", action="store_true")
    parser.add_argument("--reference-cases", type=Path, help="Optional old cases JSONL for image-overlap accounting")
    args = parser.parse_args(argv)
    reference = None
    if args.reference_cases:
        reference = [json.loads(line) for line in args.reference_cases.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    cases, gold, manifest = prepare(load_annotations(args.annotations), args.image_root,
        one_means=args.one_means, source_sha256=file_sha(args.annotations),
        allow_missing_images=args.allow_missing_images, reference_cases=reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {"cases.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases),
        "gold.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold),
        "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"}
    if any((args.output_dir / name).exists() for name in files):
        raise FileExistsError("Prepared output already exists; choose a fresh output directory")
    for name, value in files.items():
        (args.output_dir / name).write_text(value, encoding="utf-8", newline="\n")
    print(json.dumps({key: manifest[key] for key in ("source_images", "source_raw_fact_entries",
        "evaluated_images", "evaluated_unique_facts", "gold_label_counts", "conflicting_unique_facts")}))


if __name__ == "__main__":
    main()
