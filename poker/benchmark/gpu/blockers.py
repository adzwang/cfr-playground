#!/usr/bin/env python3
"""Benchmark CPU subset sweeps and two matrix-free FP32 CUDA terminal kernels."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from run import HERE, ROOT, cuda_flags

sys.path.insert(0, str(HERE.parent))
from omaha_cases import CASES


SPOTS = {
    "small": ("plo4", "AcKd8c7h2c", "AKQJ&ds", "QJT9&ds"),
    **{name: CASES[name] for name in ("plo4", "plo5", "plo6")},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SPOTS, nargs="+", default=list(SPOTS))
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 32],
                        help="Number of independent terminals in each batch")
    parser.add_argument("--repeat", type=int, default=5, help="Timed samples per implementation")
    args = parser.parse_args()
    if args.repeat < 1 or min(args.batch) < 1 or max(args.batch) > 1024:
        parser.error("Use a positive repeat count and batch sizes between 1 and 1024")

    flags = cuda_flags()
    subprocess.run(["bazel", "build", "//poker:solver"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="gpu-blockers-") as tmp:
        exe = Path(tmp) / "blockers"
        subprocess.run([os.environ.get("CXX", "g++-14"), "-std=c++23", "-O3", "-pthread",
                        "-ffp-contract=off", "-I.", HERE / "blockers.cpp",
                        "bazel-bin/poker/libsolver.a", *flags, "-o", exe], cwd=ROOT, check=True)

        for case in args.case:
            game, board, oop, ip = SPOTS[case]
            print(f"{case}  {oop} vs {ip}", flush=True)
            subprocess.run([exe, HERE / "blockers.cu", game[-1], board, oop, ip,
                            str(args.repeat), *map(str, args.batch)], check=True)


if __name__ == "__main__":
    main()
