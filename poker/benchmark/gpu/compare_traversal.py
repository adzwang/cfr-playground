"""Compare two CUDA solver builds on the same hands, actions and iteration count."""

import argparse
import csv
import os
from pathlib import Path
import statistics
import sys

from profile_traversal import CASES, ROOT, arguments, run


def compare(opts):
    env = os.environ.copy()
    env.pop("CUDA_INJECTION64_PATH", None)
    variants = {"before": opts.baseline.resolve(), "after": opts.binary.resolve()}
    writer = csv.writer(sys.stdout)
    writer.writerow(["case", "trial", "build", "iterations", "loop_ms", "wall_ms", "gpu_bytes",
                     "gpu_batches", "gpu_scans", "leaves"])
    mode = ["--gpu-terminals"] if opts.terminals else ["--gpu-traversal", f"--threads={opts.threads}"]
    for case in opts.cases:
        args = [*arguments(case, opts.iterations), *mode, "--stats", "--full-precision"]
        samples = {name: [] for name in variants}
        memory = {}
        reference = None
        for trial in range(opts.repeat):
            for name in reversed(variants) if trial % 2 else variants:
                output, stats, wall = run([variants[name], *args], env)
                if reference is None:
                    reference = output
                if output != reference:
                    raise ValueError(f"{case} {name} trial {trial} differs from baseline\n"
                                     f"{reference}\n{output}")
                loop = float(stats["iteration_seconds"]) * 1000
                memory[name] = stats.get("gpu_bytes", "")
                leaves = int(stats["gpu_folds"]) + int(stats["gpu_showdowns"])
                samples[name].append(loop)
                writer.writerow([case, trial, name, opts.iterations, loop, wall * 1000, memory[name],
                                 stats["gpu_batches"], stats.get("gpu_scans", ""), leaves])
                sys.stdout.flush()
        before, after = (statistics.median(samples[name]) for name in variants)
        report = (f"{case} median loop {before:.2f} -> {after:.2f} ms "
                  f"({100 * (after / before - 1):+.1f}%)")
        if not opts.terminals:
            report += f", device bytes {memory['before']} -> {memory['after']}"
        print(report, file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "bazel-bin/poker/river")
    parser.add_argument("--cases", choices=CASES, nargs="+",
                        default=["plo4", "plo5", "plo6", "turn4", "turn4-full-mixed",
                                 "turn5", "turn6", "flop4", "flop5", "flop6"])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--terminals", action="store_true", help="Compare streamed GPU terminals")
    parser.add_argument("--repeat", type=int, default=4)
    opts = parser.parse_args()
    if min(opts.iterations, opts.threads, opts.repeat) <= 0:
        parser.error("counts must be positive")
    compare(opts)
