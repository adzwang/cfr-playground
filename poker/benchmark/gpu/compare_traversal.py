"""Compare two CUDA solver builds at a fixed iteration count or exploitability target."""

import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import sys

from profile_traversal import CASES, ROOT, arguments, run


def compare(opts):
    env = os.environ.copy()
    env.pop("CUDA_INJECTION64_PATH", None)
    variants = {"before": opts.baseline.resolve(), "after": opts.binary.resolve()}
    writer = csv.writer(sys.stdout)
    writer.writerow(["case", "trial", "build", "iterations", "loop_ms", "wall_ms", "gpu_bytes",
                     "gpu_batches", "gpu_scans", "leaves", "gpu_pairs", "hands_oop", "hands_ip",
                     "gap_chips", "target_met", "gpu_bitsets", "oop_ev"])
    mode = ["--gpu-terminals"] if opts.terminals else ["--gpu-traversal", f"--threads={opts.threads}"]
    for case in opts.cases:
        args = [*arguments(case, opts.iterations), *mode, "--stats", "--full-precision"]
        if opts.target is not None:
            args.extend([f"--target={opts.target}", f"--interval={opts.interval}"])
        samples = {name: [] for name in variants}
        memory = {}
        references = {}
        checkpoints = {}
        for trial in range(opts.repeat):
            for name in reversed(variants) if trial % 2 else variants:
                output, stats, wall = run([variants[name], *args], env)
                # Summation order differs between bitsets and prefix scans.
                # Always require exact repeatability within each method.
                bits = int(stats.get("gpu_bitsets", 0))
                direct = int(stats.get("gpu_direct_masks", 0))
                method = (bits > 0, direct) if opts.compare_bitsets else None
                reference = references.setdefault(method, output)
                if output != reference:
                    raise ValueError(f"{case} {name} trial {trial} differs from baseline\n"
                                     f"{reference}\n{output}")
                loop = float(stats["iteration_seconds"]) * 1000
                memory[name] = stats.get("gpu_bytes", "")
                leaves = int(stats["gpu_folds"]) + int(stats["gpu_showdowns"])
                iterations = int(re.search(r"iterations (\d+)", output)[1])
                gap = float(re.search(r"exploitability (\S+)", output)[1])
                pot = int(re.search(r"pot (\d+)", output)[1])
                met = "" if opts.target is None else gap <= opts.target * pot
                if opts.compare_bitsets and not met:
                    raise ValueError(f"{case} {name} missed the requested exploitability target")
                checkpoints[name] = (iterations, gap)
                ev = float(re.search(r"OOP EV (\S+)", output)[1])
                samples[name].append(loop)
                writer.writerow([case, trial, name, iterations, loop, wall * 1000, memory[name],
                                 stats["gpu_batches"], stats.get("gpu_scans", ""), leaves,
                                 stats.get("gpu_pairs", 0), *stats["hands"].split(","), gap, met, bits, ev])
                sys.stdout.flush()
        before, after = (statistics.median(samples[name]) for name in variants)
        report = (f"{case} median loop {before:.2f} -> {after:.2f} ms "
                  f"({before - after:+.2f} ms saved, {100 * (1 - after / before):+.1f}%)")
        if not opts.terminals:
            report += f", device bytes {memory['before']} -> {memory['after']}"
        if opts.compare_bitsets:
            for name, (count, exploitability) in checkpoints.items():
                report += f", {name} {count} iterations at {exploitability:.6g} chips"
        elif opts.target is not None:
            report += f", {iterations} iterations, gap {gap:.6g} chips, target met {met}"
        print(report, file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "bazel-bin/poker/river")
    parser.add_argument("--cases", choices=CASES, nargs="+",
                        default=["plo4", "plo5", "plo6", "turn4", "turn4-full-mixed",
                                 "turn5", "turn6", "flop4", "flop5", "flop6"])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--target", type=float, help="Stop at this fraction of the starting pot")
    parser.add_argument("--interval", type=int, default=50, help="Iterations between target checks")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--terminals", action="store_true", help="Compare streamed GPU terminals")
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--compare-bitsets", action="store_true",
                        help="Require both methods to reach the target and exact repeats per method")
    opts = parser.parse_args()
    if opts.compare_bitsets and (opts.target is None or opts.terminals):
        parser.error("--compare-bitsets needs --target and full traversal")
    if min(opts.iterations, opts.threads, opts.repeat, opts.interval) <= 0:
        parser.error("counts must be positive")
    compare(opts)
