#!/usr/bin/env python3
"""Alternate two release solver binaries and compare their CLI results and timings."""

import argparse
from pathlib import Path
import statistics
import subprocess
import time


def run(binary, args):
    start = time.perf_counter()
    output = subprocess.check_output([binary, *args], text=True)
    return time.perf_counter() - start, output


def compare(binaries, algorithm, ranges, iterations, repeats):
    args = ["2c4d6h8sTc", *ranges, "100", "400", "standard", str(iterations),
            "--summary", f"--algorithm={algorithm}"]
    times = [[], []]
    reference = None

    for trial in range(repeats):
        for index in (trial % 2, 1 - trial % 2):
            elapsed, output = run(binaries[index], args)
            if reference is None:
                reference = output
            elif output != reference:
                raise ValueError(f"Solver summaries differ for {args}\n{reference}\n{output}")
            times[index].append(elapsed)

    before, after = [statistics.median(values) for values in times]
    print(f"{algorithm} {ranges[0]} | {iterations} iterations | "
          f"{before * 1000:.1f} -> {after * 1000:.1f} ms | {before / after:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("Use a positive repeat count")

    binaries = [args.baseline.resolve(), args.candidate.resolve()]
    compare(binaries, "dcfr", ["all", "all"], 170, args.repeats)
    compare(binaries, "cfr+", ["all", "all"], 130, args.repeats)
    compare(binaries, "cfr+", ["QsQh", "AsAh,JsJh"], 4500, args.repeats)


if __name__ == "__main__":
    main()
