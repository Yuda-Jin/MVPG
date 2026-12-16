# LLaVA-1.5-7B aggregate constrained correction

The 2026-12-16 run lives under
`/root/autodl-tmp/output/cfc_llava7b_2epoch_20261216`. Its launch.py and
evaluate_epochs.py use the previous per-sample 7B source snapshot with the
CFC changes on this branch. The initial adapter is the zero-update adapter
of per_sample_purekl_coco7b_2epoch_20261111. The experiment protocol records
the input digest, source hashes and training command.

Set `MVPG_CFC=1` for per_sample_routed AdamW training with reference_kl.
Keep alpha and beta at 1. The correction path overrides the positive
coefficient to zero. The retention path keeps the original KL multiplier
of 0.1 and step cap of 0.001. Each four-image rollout is updated in order.

AdamW takes the negative of the unsupported NLL gradient as its input.
On mixed answers the aggregate supported NLL gradient defines one
half-space for the actual displacement. Project violating proposals, fall
back to projected unsupported NLL ascent if correction fails, cap at 0.01
and recheck representable deltas. Reject infeasible steps and restore
optimizer state. This is a first-order guard, not a guarantee on individual
claims or finite-step loss. Check optimizer_proposal_projected,
actual_positive_dot and actual_correction_dot in train/steps.jsonl.

The training budget is 10,000 image presentations, two passes over 5,000
COCO images. Log routing every 100 presentations and checkpoint every
1,000. After training, evaluate both epoch boundaries using the original
five benchmarks with local ObjectHal and DeepSeek judging. See
epoch_evaluation/epoch_results.md for the resulting comparison.
