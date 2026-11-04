"""Compare frozen verifier predictions, with optional separate external labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run.run_visual_verifier import inference_cases, read_rows
from run.build_grounding_corpus import sha
from mvpg_run.claim_feedback.verifier_comparison import build_report, write_outputs


def prediction_rows(rows):
    normalized = inference_cases(rows)
    for source, case in zip(rows, normalized):
        if "verifier_result" in source:
            case["verifier_result"] = source["verifier_result"]
        elif "judge_label" in source:
            case["judge_label"] = source["judge_label"]
        else:
            raise ValueError("Prediction needs an explicit label, including null for invalid")
    return normalized


def run(args):
    a, b = prediction_rows(read_rows(args.a)), prediction_rows(read_rows(args.b))
    ids = {row["case_id"] for row in a}
    b = [row for row in b if row["case_id"] in ids] if args.b_superset else b
    gold = None
    if args.gold:
        # Keep the image+claim identity attached to each external label; token
        # alignment metadata in the released annotations is irrelevant here.
        gold = [{key: row[key] for key in
                 ("case_id", "claim_text", "image_group", "gold_label")}
                for row in read_rows(args.gold)]
    cases = inference_cases(read_rows(args.cases)) if args.cases else None
    notes = [
        "Comparison-only metadata normalizes response/source_spans to the whole supplied claim; no new captions, claims, or token mappings are generated.",
        "Intervals and accuracies from the papers are not transferred to this experiment. No threshold is selected using these evaluation labels.",
    ] + args.note
    if "spancalib" in (args.a_name + args.b_name).lower():
        notes.append("For SpanCalib, an unsupported claim means at least one detected error span; no detected span is a binary clean decision, not a certified proof of visual support.")
    report = build_report(a, b, gold=gold, cases=cases,
        verifier_a_name=args.a_name, verifier_b_name=args.b_name,
        gold_reference=args.gold_reference, comparison_notes=notes)
    report["source_sha256"] = {"verifier_a": sha(args.a), "verifier_b": sha(args.b)}
    if args.gold:
        report["source_sha256"]["external_gold"] = sha(args.gold)
    write_outputs(args.output_dir, report)
    print(args.output_dir / "results.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--a-name", required=True)
    parser.add_argument("--b-name", required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--gold-reference")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--b-superset", action="store_true", help="Explicitly select A's exact IDs from a larger B corpus")
    parser.add_argument("--note", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
