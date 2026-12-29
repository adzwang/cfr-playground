import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "poker/benchmark"))
from omaha_cases import CASES, arguments


def main():
    parser = argparse.ArgumentParser(
        description="Compare exact CPU and CUDA solves after bazel build --config=cuda //poker:river")
    parser.add_argument("--binary", type=Path, default=ROOT / "bazel-bin/poker/river")
    parser.add_argument("--cases", nargs="+", choices=CASES,
                        default=["plo4", "plo5", "plo6", "turn4", "flop4"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=700)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--target", type=float, default=0.001)
    parser.add_argument("--isomorphism", action="store_true")
    options = parser.parse_args()
    if min(options.repeat, options.threads, options.iterations, options.interval) <= 0:
        parser.error("counts must be positive")

    threads = f"--threads={options.threads}"
    modes = {"cpu": [threads], "terminals": ["--gpu-terminals"],
             "traversal": ["--gpu-traversal", threads]}
    writer = csv.writer(sys.stdout)
    writer.writerow(["case", "trial", "mode", "iterations", "target_met", "gap_chips",
                     "oop_ev", "wall_s", "loop_s", "gpu_bytes", "threads"])
    for case in options.cases:
        args = [options.binary.resolve(), *arguments(case, options.iterations),
                "--fp32", "--stats", "--full-precision", f"--target={options.target}",
                f"--interval={options.interval}"]
        if options.isomorphism:
            args.append("--isomorphism")
        times = {mode: [] for mode in modes}
        for trial in range(options.repeat):
            # Rotate the first run. Each process pays its own setup costs.
            offset = trial % len(modes)
            order = list(modes)
            prefix_result = None
            for mode in order[offset:] + order[:offset]:
                start = time.perf_counter()
                result = subprocess.run(args + modes[mode], capture_output=True, text=True)
                elapsed = time.perf_counter() - start
                if result.returncode:
                    raise RuntimeError(f"{case} {mode}: {result.stderr}")
                stats = dict(re.findall(r"(\w+)=(\S+)", result.stderr))
                count = int(re.search(r"iterations (\d+)", result.stdout)[1])
                gap = float(re.search(r"exploitability (\S+)", result.stdout)[1])
                ev = float(re.search(r"OOP EV (\S+)", result.stdout)[1])
                # Only prefix scans use the same FP32 summation order
                # in both CUDA modes. Compare other methods by time to target.
                if (mode != "cpu" and not int(stats.get("gpu_bitsets", 0))
                        and not int(stats.get("gpu_all_ins", 0))):
                    if prefix_result is not None and prefix_result != (count, gap, ev):
                        raise ValueError(f"CUDA modes disagree on {case}")
                    prefix_result = (count, gap, ev)
                # Each benchmark fixture starts with 100 chips in the pot.
                passed = gap <= 100 * options.target
                if passed:
                    times[mode].append(elapsed)
                writer.writerow([case, trial, mode, count, passed, gap, ev, round(elapsed, 6),
                                 stats["iteration_seconds"], stats.get("gpu_bytes", ""),
                                 stats["threads"]])
                sys.stdout.flush()
        for mode, runs in times.items():
            timing = f"{statistics.median(runs):.3f}s" if len(runs) == options.repeat else "miss"
            print(case, mode, timing, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
