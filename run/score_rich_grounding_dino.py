"""Run the frozen DINO scorer with the separate rich-fact text protocol.

Input cases carry ``claim_text=query_text`` for the detector, and ``fact_text``
retains the complete proposition judged by the visual model. Each phrase is
conditioned independently, retaining attributes/counts/relations when the
source supports them. A detector match is evidence for calibration, not proof
that every component of the complete fact is visually true.

The v1 scorer and v1 outputs are unchanged. Its implementation/model/runtime
fingerprints remain authoritative; this wrapper adds its own source hash to
the protocol so resuming after a wrapper change is rejected as well.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run import score_grounding_dino as dino


def rich_protocol():
    protocol = copy.deepcopy(dino.PROTOCOL)
    protocol.update({
        "text_form": "single_rich_fact_phrase_lowercase_with_final_period",
        "batching": "one independent richer phrase per image-text pair; no concatenation of claims",
        "input_contract": "claim_text equals query_text; fact_text retains the complete proposition",
        "interpretation": (
            "uncalibrated detector matching evidence, not proof of all attributes, counts or relations; "
            "dino_max can be triggered by one content token; no score alone establishes absence"),
        "wrapper_implementation_sha256": dino.sha(__file__),
    })
    return protocol


def main(argv=None):
    previous = dino.PROTOCOL
    dino.PROTOCOL = rich_protocol()
    try:
        return dino.main(argv)
    finally:
        dino.PROTOCOL = previous


if __name__ == "__main__":
    main()
