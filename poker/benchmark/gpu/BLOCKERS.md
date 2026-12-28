# GPU blocker benchmark

Run from the repository root with the [CUDA benchmark prerequisites](README.md).
The runner builds the CPU solver with Bazel and compiles the kernels with NVRTC.

```sh
python3 -B poker/benchmark/gpu/blockers.py
python3 -B poker/benchmark/gpu/blockers.py --case small plo6 --batch 1 8 32 --repeat 7
```

This isolates folds and showdowns on `AcKd8c7h2c`. Each batch processes both
seats at several independent terminals on the same board. The `small` case
uses `AKQJ&ds` against `QJT9&ds`. Cases `plo4`, `plo5` and `plo6` use the
[CPU benchmark ranges](../omaha_cases.py).

| Column | What runs |
| --- | --- |
| `cpu_us` | One CPU thread using the solver's FP32 subset sweeps |
| `thread_us` | One CUDA thread per hero hand per terminal, looping over every opponent |
| `warp_us` | 32 CUDA threads sharing one hero hand, each processing every 32nd opponent and then summing their contributions |
| `verified` | Number of individual hand values checked in each implementation against FP64 CPU sweeps |

Times are median microseconds per batch after warm-up. Each sample times
several batches with one final synchronization on the GPU. It includes
kernel launches and excludes setup, allocation, transfers and verification.
Divide by batch size for the amortized time per terminal. These measurements
cover one component of a solve.

The [kernels](blockers.cu) test overlapping card masks on demand. With unit
payoff, a fold gives the compatible opponent reach. A showdown gives the
compatible reach of worse hands minus that of better hands. Ties contribute
zero. Each terminal has deterministic reaches, either all active or every
fourth entry active. Weights are multiples of 1/32, so all sums in these
fixtures are exactly representable in FP32. The runner fails on any mismatch.

For ranges of sizes N and M and batch size B, both GPU kernels perform
2 B N M pair tests. Shared masks and ranks occupy 12 (N + M) bytes. Reaches
and results occupy 8 B (N + M) bytes. There is no hand-pair matrix. These
kernels provide baselines for future parallel subset sweeps.
