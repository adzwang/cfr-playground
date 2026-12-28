#!/usr/bin/env python3
"""Time release Omaha solves. Run bazel build //poker:river first."""

import argparse
from pathlib import Path
from statistics import median
import subprocess
import time

from omaha_cases import CASES, arguments


def measure(binary, case, iterations, flags):
    command = [binary, *arguments(case, iterations), "--stats", "--full-precision", *flags]
    start = time.perf_counter()
    run = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.perf_counter() - start

    if run.returncode:
        raise SystemExit(run.stderr)

    stats = dict(item.split("=", 1) for item in run.stderr.strip().split())
    return elapsed, float(stats["iteration_seconds"]), stats, run.stdout.splitlines()[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("bazel-bin/poker/river"))
    parser.add_argument("--case", choices=CASES, default="plo6")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fp32", action="store_true", help="Train in single precision")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6])
    modes_group = parser.add_mutually_exclusive_group()
    modes_group.add_argument("--compare", action="store_true",
                             help="Also time sparse sweeps and suit grouping")
    modes_group.add_argument("--isomorphism", action="store_true",
                             help="Only time the suit-grouped solve")
    args = parser.parse_args()

    if min(args.repeat, args.iterations, *args.threads) < 1:
        parser.error("Counts must be positive")
    if not args.binary.is_file():
        parser.error("Build the release binary with bazel build //poker:river")

    modes = {"dense": []}
    if args.isomorphism:
        modes = {"grouped": ["--isomorphism"]}
    elif args.compare:
        modes.update({"sparse": ["--sparse"], "grouped": ["--isomorphism"]})

    jobs = [(name, t) for name in modes for t in dict.fromkeys(args.threads)]
    if args.fp32:
        for flags in modes.values():
            flags.append("--fp32")
    precision = "FP32" if args.fp32 else "FP64"
    results = {job: [] for job in jobs}
    reference = {}

    # Rotate order between repeats. Every thread count must reproduce the
    # same mode’s EV and exploitability at full printed precision.
    for repeat in range(args.repeat):
        for name, threads in jobs:
            flags = [*modes[name], f"--threads={threads}"]
            sample = measure(args.binary.resolve(), args.case, args.iterations, flags)
            if reference.setdefault(name, sample[3]) != sample[3]:
                raise RuntimeError(f"Result changed with thread count in {name} mode")
            results[name, threads].append(sample)
        jobs = jobs[1:] + jobs[:1]

    print(f"{args.case} | {precision} | {args.iterations} DCFR iterations | medians over {args.repeat} runs")
    print("mode      threads   wall ms    loop ms   hands        representatives   slots")
    for (name, _), runs in results.items():
        wall = median(row[0] for row in runs)
        loop = median(row[1] for row in runs)
        stats = runs[0][2]
        print(f"{name:10}{stats['threads']:>6} {wall * 1000:9.1f} {loop * 1000:10.1f}   "
              f"{stats['hands']:13}{stats['representatives']:18}{stats['slots']}")
    for mode, summary in reference.items():
        print(mode, summary)


if __name__ == "__main__":
    main()
