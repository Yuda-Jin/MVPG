"""Summarize committed inference windows without modifying training evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvpg_run.claim_feedback.routing_windows import RoutingWindowRecorder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start-attempt", type=int, default=0)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output == args.history.resolve().parent:
        parser.error("Use a separate report directory to preserve original training evidence")
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.history.read_text(encoding="utf-8").splitlines() if line.strip()]
    recorder = RoutingWindowRecorder(output, start_attempt=args.start_attempt, window_size=args.window_size)
    report = recorder.rebuild(rows)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        windows = report["complete_windows"]
        x = [row["last_attempt"] for row in windows]
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
        for route, title in (("correction_updates", "Correction updates"), ("retention_updates", "KL updates"), ("skipped", "Skipped")):
            axes[0].plot(x, [w["counts"][route] for w in windows], marker=".", label=title)
        axes[0].set_ylabel(f"Count / {args.window_size} inferences")
        for field, title in (("positive_nll", "Positive NLL"), ("negative_nll", "Negative NLL")):
            axes[1].plot(x, [w["loss_statistics"]["correction"]["scalars"][field]["mean"] for w in windows], marker=".", label=title)
        axes[1].set_ylabel("Correction: mean NLL")
        for field, title in (("reference_kl", "Raw reference KL"), ("weighted_reference_kl", "Weighted KL loss")):
            axes[2].plot(x, [w["loss_statistics"]["retention"]["scalars"][field]["mean"] for w in windows], marker=".", label=title)
        axes[2].set_ylabel("Retention: mean KL")
        axes[2].set_xlabel("Cumulative image inferences")
        for axis in axes:
            axis.legend(); axis.grid(alpha=.25)
        fig.suptitle("Online training diagnostics (changing samples; not validation convergence)")
        fig.savefig(output / "training_curves.png", dpi=180)
        fig.savefig(output / "training_curves.pdf")
        plt.close(fig)
    print(json.dumps({"recorded_attempts": report["recorded_attempts"],
                      "complete_windows": report["complete_window_count"], "output": str(output)}))


if __name__ == "__main__":
    main()
