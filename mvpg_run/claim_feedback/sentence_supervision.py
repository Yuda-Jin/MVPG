"""Convert usable FaithScore claim anchors to source-sentence correction units."""
from .data import align_claims
from .faithscore_runtime import source_sentences


def sentence_correction_units(feedback, offsets, anchor_units, anchor_stats):
    sentences = {s["id"]: s for s in source_sentences(feedback["response"])}
    evidence = {sid: [] for sid in sentences}
    blocked = set()
    unlocated = False
    by_id = {unit["claim_id"]: unit for unit in anchor_units}
    rejected = feedback.get("metadata", {}).get("decomposition", {}).get("rejected", [])
    for item in rejected:
        fact = item.get("fact")
        sid = fact.get("sentence_id") if isinstance(fact, dict) else None
        if type(sid) is int and sid in sentences:
            blocked.add(sid)
        else:
            unlocated = True

    for claim in feedback["claims"]:
        sid = claim.get("source_sentence_id")
        if type(sid) is not int or sid not in sentences:
            unlocated = True
            continue
        sentence = sentences[sid]
        spans = claim["source_spans"]
        if not spans or any(a < sentence["start"] or b > sentence["end"] for a, b in spans):
            blocked.add(sid)
            unlocated = True
            continue
        unit = by_id.get(claim["id"])
        if unit is not None:
            evidence[sid].append(unit)
        elif (claim["label"] == "+" and anchor_stats["excluded_claims"].get(claim["id"])
              == "only_conflicting_or_duplicate_tokens"):
            # A duplicated supported anchor does not invalidate another usable positive.
            # A conflicting negative with no usable tokens independently blocks this sentence.
            continue
        else:
            blocked.add(sid)

    sentence_claims = []
    for sid, sentence in sentences.items():
        negative = [unit for unit in evidence[sid] if unit["label"] == "-"]
        if negative:
            label, supporting = "-", negative
        elif evidence[sid] and sid not in blocked and not unlocated:
            label, supporting = "+", evidence[sid]
        else:
            continue
        sentence_claims.append(dict(id=f"sentence-{sid}", text=sentence["text"],
            kind="sentence", label=label, weight=max(unit["weight"] for unit in supporting),
            source_spans=[[sentence["start"], sentence["end"]]]))

    units, stats = align_claims(dict(feedback, claims=sentence_claims), offsets,
                                allow_whole_claim_negative=True)
    negative_tokens = {i for u in units if u["label"] == "-" for i in u["token_indices"]}
    original_positive = {i for u in anchor_units if u["label"] == "+" for i in u["token_indices"]}
    stats.update(supervision_scope="source_sentence", unlocated_feedback=unlocated,
                 blocked_positive_sentence_ids=sorted(blocked),
                 original_positive_tokens_now_negative=len(original_positive & negative_tokens),
                 original_negative_tokens=anchor_stats["n_negative_tokens"],
                 original_positive_tokens=anchor_stats["n_positive_tokens"])
    return units, stats
