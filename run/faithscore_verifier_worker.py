"""Run the frozen FaithScore model with its original LLaVA Python environment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--max-new-tokens", default=64, type=int)
    args = parser.parse_args()
    if sys.platform.startswith("linux"):
        import ctypes
        parent = os.getppid()
        if parent == 1:
            raise RuntimeError("Verifier parent exited during startup")
        # Linux kills this CUDA worker if its owning trainer disappears, even
        # while a request is running and stdin EOF cannot yet be consumed.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Cannot install verifier parent-death signal")
        if os.getppid() != parent:
            raise RuntimeError("Verifier parent changed during startup")
    source = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source))
    # Preserve a private descriptor for protocol frames. Redirect Python and
    # native libraries' stdout to stderr before loading any model dependencies.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        from mvpg_run.claim_feedback.faithscore_worker import serve
        serve(vars(args), sys.stdin, protocol)


if __name__ == "__main__":
    main()
