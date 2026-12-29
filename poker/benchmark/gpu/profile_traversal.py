import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from run import ROOT, HERE, cuda_flags

sys.path.insert(0, str(HERE.parent))
from omaha_cases import CASES, arguments


def build(tmp):
    cuda = cuda_flags()
    home = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    roots = [home, home / "extras/CUPTI", Path("/usr")]
    for folder in sys.path:
        roots.extend([Path(folder) / "nvidia/cuda_cupti", Path(folder) / "nvidia/cuda_nvcc",
                      Path(folder) / "triton/backends/nvidia"])
    includes = [p / "include" for p in roots if (p / "include").is_dir()]
    libs = [p / lib for p in roots for lib in ["lib", "lib64", "lib/x86_64-linux-gnu"]]
    cupti = next((file for lib in libs for file in sorted(lib.glob("libcupti.so*"))), None)
    if not cupti or not any((p / "cupti_activity.h").exists() for p in includes):
        raise SystemExit("Missing CUPTI. Set CUDA_HOME or install the NVIDIA CUDA CUPTI package.")

    flags = [os.getenv("CXX", "g++-14"), "-std=c++23", "-O2", f"-I{ROOT}",
             *(f"-I{p}" for p in includes if p != Path("/usr/include"))]
    for src, out, extra in [("activity.cpp", "activity.so", ["-shared", "-fPIC"]),
                            ("resources.cpp", "resources", [])]:
        subprocess.run([*flags, *extra, HERE / src, *cuda, cupti, f"-Wl,-rpath,{cupti.parent}",
                        "-o", tmp / out], check=True)
    env = os.environ.copy()
    env.pop("CUDA_INJECTION64_PATH", None)
    env.pop("POKER_ACTIVITY_TRACE", None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(cupti.parent),
                                                          env.get("LD_LIBRARY_PATH")]))
    return env


def trace_summary(path, stats, sms):
    with path.open() as f:
        trace = list(csv.DictReader(f))

    times = Counter()
    calls = Counter()
    sizes = Counter()
    extra = Counter()
    starts, ends = [], []
    kernels, launches = set(), set()
    for row in trace:
        kind, name = row["kind"], row["name"]
        start, end = int(row["start_ns"]), int(row["end_ns"])
        if not start or end < start:
            raise ValueError(f"Invalid timestamp in {row}")
        if kind == "kernel":
            if name not in KERNELS:
                raise ValueError(f"Unclassified CUDA kernel {name}")
            if name == "evaluate_all_in":
                extra["all_in_capacity"] += int(row["grid_x"]) * 8
            elif name == "evaluate_direct":
                # Four warps per block, with at most three unused rows at the end.
                extra["direct_capacity"] += int(row["grid_x"]) * 4
            elif name == "evaluate_rank_words":
                extra["evaluate_bitsets_rows"] += int(row["grid_y"])
            elif name in ("scan", "evaluate", "evaluate_bitsets"):
                extra[name + "_rows"] += int(row["grid_y"])
            # An SM is a streaming multiprocessor. A block runs on a single SM.
            if int(row["grid_x"]) * int(row["grid_y"]) < sms:
                extra["small_launches"] += 1
                extra["small_ns"] += end - start
            kernels.add(row["id"])
            starts.append(start)
            ends.append(end)
            block = 256 if name in ("evaluate_bitsets", "evaluate_rank_words") else 128
            if int(row["threads"]) != block:
                raise ValueError("Recheck resources.cpp for a new CUDA block size")
        elif kind == "driver":
            if name.startswith("cuCtxCreate"):
                extra["context_ns"] += end - start
            if name != "cuLaunchKernel":
                continue
            name = "launch"
            launches.add(row["id"])
        else:
            sizes[name] += int(row["bytes"])
        times[name] += end - start
        calls[name] += 1

    if not kernels or launches != kernels or len(kernels) != len(starts):
        raise ValueError("Missing or unmatched CUPTI kernel records")
    batches = (calls["scan"] + calls["evaluate_bitsets"] + calls["evaluate_rank_words"]
               + calls["evaluate_direct"] + calls["evaluate_all_in"])
    if batches != int(stats["gpu_batches"]) or calls["scan"] != calls["evaluate"]:
        raise ValueError("Incorrect number of terminal batches")
    unused = extra["all_in_capacity"] - int(stats.get("gpu_all_ins", 0))
    if not 0 <= unused <= 7 * calls["evaluate_all_in"]:
        raise ValueError("All-in count disagrees with the packed launch dimensions")
    leaves = int(stats["gpu_folds"]) + int(stats["gpu_showdowns"])
    pairs = int(stats.get("gpu_pairs", 0))
    if calls["evaluate_direct"]:
        direct = int(stats["gpu_bitsets"])
        unused = extra["direct_capacity"] - direct
        if not int(stats["gpu_direct_masks"]) or not 0 <= unused <= 3 * calls["evaluate_direct"]:
            raise ValueError("Direct mask rows disagree with the packed launch dimensions")
        extra["evaluate_bitsets_rows"] += direct
    bits = extra["evaluate_bitsets_rows"]
    if bits != int(stats.get("gpu_bitsets", 0)):
        raise ValueError("Bitset row count disagrees with the solver")
    if extra["evaluate_rows"] + bits + pairs != leaves or extra["scan_rows"] > extra["evaluate_rows"]:
        raise ValueError("Incorrect number of terminal evaluations or blocker scans")
    if "gpu_scans" in stats and extra["scan_rows"] != int(stats["gpu_scans"]):
        raise ValueError("Blocker scan count disagrees with the solver")
    screens = int(stats.get("gpu_checks", 0))
    checks = int(stats.get("cpu_checks", 1))
    root_hands = sum(map(int, stats["representatives"].split(",")))
    expected = checks * (int(stats["training_bytes"]) // 2) + screens * root_hands * 4
    if sizes["download"] != expected or calls["download"] != checks + 2 * screens:
        raise ValueError("Unexpected number or size of strategy or root value transfers")
    return times, calls, sizes, max(ends) - min(starts), extra


def run(args, env):
    start = time.perf_counter()
    p = subprocess.run(args, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    if p.returncode:
        raise RuntimeError(p.stderr)
    stats = dict(re.findall(r"(\w+)=(\S+)", p.stderr))
    return p.stdout, stats, elapsed


def profile(args, tmp, env):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    # A concurrent Bazel CPU build can replace the same output path.
    binary = tmp / "river"
    shutil.copy2(args.binary, binary)
    source = tmp / "kernels.cu"
    source.write_text("\n".join((ROOT / "poker/gpu" / name).read_text()
                                for name in ["layout.hpp", "terminals.cu", "traversal.cu", "bitsets.cu"]))
    device = subprocess.check_output([tmp / "resources", source], env=env, text=True)
    (out / "resources.txt").write_text(device)
    print(device, end="", flush=True)
    sms = int(re.search(r"SMs=(\d+)", device)[1])

    with (out / "runs.csv").open("w") as runs, (out / "timings.csv").open("w") as timings:
        summary = csv.writer(runs)
        detail = csv.writer(timings)
        summary.writerow(["case", "trial", "iterations", "threads", "wall_ms", "loop_ms",
                          "profiled_loop_ms", "kernel_span_ms", "kernel_ms", "launch_api_ms",
                          "upload_bytes", "download_bytes", "gpu_bytes", "gap_chips",
                          "launches", "small_launches", "small_kernel_ms", "context_ms",
                          "gap_pct", "trace_overhead_pct", "scan_rows", "evaluate_rows", "gpu_pairs",
                          "bitset_rows", "gamma", "gpu_checks", "cpu_checks", "gpu_all_ins"])
        detail.writerow(["case", "trial", "operation", "calls", "total_ms", "mean_us"])
        for case in args.cases:
            cmd = [binary, *arguments(case, args.iterations), "--gpu-traversal",
                   f"--threads={args.threads}", "--stats", "--full-precision"]
            if args.gamma is not None:
                cmd.append(f"--gamma={args.gamma}")
            if args.target is not None:
                cmd.append(f"--target={args.target}")
            if args.interval is not None:
                cmd.append(f"--interval={args.interval}")
            if args.no_gpu_screening:
                cmd.append("--no-gpu-screening")
            samples = []
            for trial in range(args.repeat):
                trace = (out / f"{case}-{trial}.csv").resolve()
                traced = {**env, "CUDA_INJECTION64_PATH": str(tmp / "activity.so"),
                          "POKER_ACTIVITY_TRACE": str(trace)}
                # Do not accidentally read a previous trace if the driver ignores the profiler.
                trace.write_text("")
                if trial % 2:
                    actual, stats, _ = run(cmd, traced)
                    expected, baseline, wall = run(cmd, env)
                else:
                    expected, baseline, wall = run(cmd, env)
                    actual, stats, _ = run(cmd, traced)
                if actual != expected:
                    raise ValueError("Profiling changed the solver result")
                times, counts, sizes, span, extra = trace_summary(trace, stats, sms)
                gpu = sum(times[k] for k in KERNELS)
                gap = float(re.search(r"exploitability (\S+)", actual)[1])
                iterations = int(re.search(r"iterations (\d+)", actual)[1])
                summary.writerow([case, trial, iterations, stats["threads"], wall * 1000,
                                  float(baseline["iteration_seconds"]) * 1000,
                                  float(stats["iteration_seconds"]) * 1000, span / 1e6, gpu / 1e6,
                                  times["launch"] / 1e6, sizes["upload"], sizes["download"],
                                  stats["gpu_bytes"], gap, counts["launch"], extra["small_launches"],
                                  extra["small_ns"] / 1e6, extra["context_ns"] / 1e6,
                                  100 * (span - gpu) / span,
                                  100 * (float(stats["iteration_seconds"]) /
                                         float(baseline["iteration_seconds"]) - 1),
                                  extra["scan_rows"], extra["evaluate_rows"], stats.get("gpu_pairs", 0),
                                  extra["evaluate_bitsets_rows"], stats.get("gamma", 2),
                                  stats.get("gpu_checks", 0), stats.get("cpu_checks", 1),
                                  stats.get("gpu_all_ins", 0)])
                for op, ns in times.items():
                    detail.writerow([case, trial, op, counts[op], ns / 1e6, ns / counts[op] / 1e3])
                samples.append({k: 100 * times[k] / gpu for k in KERNELS})
                runs.flush()
                timings.flush()
            print(case, "median share of kernel time", flush=True)
            for name in KERNELS:
                share = statistics.median(sample[name] for sample in samples)
                print(f"  {name:10} {share:5.1f}%", flush=True)


KERNELS = ["mark_live_rows", "scan", "evaluate", "evaluate_bitsets", "evaluate_rank_words",
           "evaluate_direct", "evaluate_all_in", "descend", "ascend", "deal", "average", "respond",
           "descend_packed", "ascend_packed", "deal_packed", "respond_packed"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trace full CUDA traversal after building with --config=cuda")
    parser.add_argument("--binary", type=Path, default=ROOT / "bazel-bin/poker/river")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", choices=CASES, nargs="+",
                        default=["plo4", "plo5", "plo6", "turn4", "turn4-full-mixed", "flop4"])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--target", type=float, help="Stop at this fraction of the pot")
    parser.add_argument("--interval", type=int)
    parser.add_argument("--gamma", type=float, help="DCFR averaging exponent")
    parser.add_argument("--no-gpu-screening", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=12)
    opts = parser.parse_args()
    if min(opts.iterations, opts.repeat, opts.threads) <= 0:
        parser.error("counts must be positive")
    with tempfile.TemporaryDirectory(prefix="traversal-profile-") as temp:
        profile(opts, Path(temp), build(Path(temp)))
