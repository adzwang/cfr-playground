#!/usr/bin/env python3
"""Measure multi-street training, exact evaluation and peak process memory on Linux."""

import argparse
from pathlib import Path
from statistics import median
import subprocess
import time

from omaha_cases import CASES, arguments


def measure(binary, case, iterations, flags):
    command = ["/usr/bin/time", "-f", "peak_kib=%M", binary, *arguments(case, iterations),
               "--stats", "--full-precision", *flags]
    start = time.perf_counter()
    process = subprocess.run(command, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if process.returncode:
        raise SystemExit(process.stderr)
    stats = dict(item.split("=", 1) for item in process.stderr.split())
    gap = process.stdout.split("exploitability ")[1].split()[0]
    return (wall * 1000, float(stats["iteration_seconds"]) * 1000,
            float(stats["peak_kib"]) / 1024, int(stats["training_bytes"]) / 2**20,
            int(stats["river_representatives"]), float(gap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("bazel-bin/poker/river"))
    cases = [case for case in CASES if case.startswith(("turn", "flop"))]
    parser.add_argument("--case", choices=cases, default="turn4")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fp32", action="store_true", help="Train in single precision")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.iterations, args.repeat, args.threads) < 1:
        parser.error("Counts must be positive")
    if not args.binary.is_file():
        parser.error("Build //poker:turn first")
    if not Path("/usr/bin/time").is_file():
        parser.error("Peak memory measurement needs GNU time")

    modes = {"exact": [], "grouped": ["--isomorphism"]}
    if args.case.startswith("turn"):
        modes["sampled"] = ["--sample-rivers", "--seed=7"]
        modes["both"] = ["--isomorphism", "--sample-rivers", "--seed=7"]
    if args.fp32:
        for flags in modes.values():
            flags.append("--fp32")
    precision = "FP32" if args.fp32 else "FP64"
    results = {name: [] for name in modes}
    order = list(modes)
    for _ in range(args.repeat):
        for name in order:
            flags = [*modes[name], f"--threads={args.threads}"]
            results[name].append(measure(args.binary, args.case, args.iterations, flags))
        order = order[1:] + order[:1]

    print(f"{args.case} | {precision} | {args.iterations} DCFR iterations | medians of {args.repeat}")
    print("mode       wall ms   loop ms  peak MiB  CFR MiB  rivers  exploitability (chips)")
    for name, samples in results.items():
        wall, loop, peak, storage, count, gap = map(median, zip(*samples))
        print(f"{name:9} {wall:8.2f} {loop:9.2f} {peak:9.2f} {storage:8.3f} {count:7.0f} {gap:15.8f}")


if __name__ == "__main__":
    main()
