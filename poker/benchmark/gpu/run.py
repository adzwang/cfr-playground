#!/usr/bin/env python3
"""Run a small, exact-turn DCFR benchmark on an NVIDIA GPU under Linux or WSL."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = {
    "clubs": ("plo4", "AcKc8c7c", 350),
    "mixed": ("plo4", "AcKd8c7h", 100),
    "plo5": ("plo5", "AcKc8d7d", 100),
    "plo6": ("plo6", "AcKc8d7d", 100),
}


def cuda_flags():
    # A toolkit installation or the CUDA runtime + NVRTC Python wheels
    # provide the same C headers and shared libraries. No torch dependency.
    home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    roots = [home, Path("/usr")]
    roots += [Path(folder) / "nvidia" / package for folder in sys.path
              for package in ("cuda_runtime", "cuda_nvrtc")]
    flags = []
    for header in ("cuda.h", "nvrtc.h"):
        include = next((p / "include" for p in roots if (p / "include" / header).is_file()), None)
        if include is None:
            raise SystemExit(f"Cannot find {header}. Set CUDA_HOME or install the CUDA wheels.")
        flags.append(f"-I{include}")

    libraries = [folder / lib for folder in roots for lib in ("lib64", "lib", "lib/x86_64-linux-gnu")]
    nvrtc = next((so for folder in libraries for so in sorted(folder.glob("libnvrtc.so*"))), None)
    if not nvrtc:
        raise SystemExit("Cannot find libnvrtc.so. Check CUDA_HOME.")
    flags.extend([str(nvrtc), f"-Wl,-rpath,{nvrtc.parent}"])
    if Path("/usr/lib/wsl/lib").is_dir():
        flags.append("-L/usr/lib/wsl/lib")
    return [*flags, "-l:libcuda.so.1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="mixed")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--verify", action="store_true", help="Cross-check 3 iterations on all cases")
    parser.add_argument("--cpu-threads", type=int, default=0, help="Also time the FP32 CPU solver")
    args = parser.parse_args()
    if args.repeat <= 0 or args.cpu_threads < 0 or (args.iterations is not None and args.iterations <= 0):
        parser.error("Use positive counts or zero CPU threads to skip CPU comparison")

    flags = cuda_flags()
    subprocess.run(["bazel", "build", "//poker:solver"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="turn-gpu-") as tmp:
        exe = Path(tmp) / "turn_gpu"
        subprocess.run([os.environ.get("CXX", "g++-14"), "-std=c++23", "-O3", "-ffp-contract=off", "-pthread",
                        "-I.", HERE / "turn_gpu.cpp", "bazel-bin/poker/libsolver.a", *flags, "-o", exe],
                       cwd=ROOT, check=True)

        for case in CASES if args.verify else [args.case]:
            game, board, default_iterations = CASES[case]
            count = 3 if args.verify else args.iterations or default_iterations
            for _ in range(args.repeat):
                print(f"{game} {board} {count} iterations", flush=True)
                subprocess.run([exe, HERE / "turn.cu", game, board, str(count),
                                str(args.cpu_threads), str(int(args.verify))], check=True)


if __name__ == "__main__":
    main()
