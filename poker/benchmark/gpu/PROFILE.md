# Where CUDA traversal spends time

Run from the repository root on Linux or WSL with the CUDA build dependencies,
CUPTI headers and library, and the CUDA compiler headers including
`crt/host_defines.h`. Tested with GCC 14, CUDA 12.8 and CUPTI 12.8. The runner
looks under `CUDA_HOME`, system locations and NVIDIA Python packages. It can
also use the CUDA compiler headers bundled with Triton.

```sh
bazel build --config=cuda //poker:river
python3 -B poker/benchmark/gpu/profile_traversal.py --output /tmp/poker-profile
```

To repeat a single case, append `--cases plo6 --iterations 100 --repeat 3`.
Choose a new output directory to keep earlier measurements. The profiler
overwrites files of the same name. Use `--binary PATH` to select a CUDA
binary built from the same source. Kernel resource checks compile the
current checkout independently.

## Reading the trace

The runner launches the normal solver twice for each trial, alternating order.
One run uses [CUPTI activity tracing](activity.cpp) and one runs uninstrumented.
Both use exact chance, FP32 DCFR, a fixed iteration count and one final
double-precision CPU evaluation. The script checks the full-precision CLI
results match. It also checks every traced launch against its GPU kernel
record, the terminal batch counts and the size of the final download.

* `timings.csv` lists calls, total milliseconds and mean microseconds per
  operation. The six named kernels run on the GPU. The launch row measures
  CPU driver calls which can overlap GPU execution, including waits for
  queue space. Adding that row to GPU time would double count work.
* `runs.csv` gives process and loop times without tracing and loop time with
  tracing. The loop includes the final best-response check. Whole-process time
  also includes startup, compilation, setup, EV and teardown. The context
  creation time is a traced driver measurement.
* `scan_rows` and `evaluate_rows` count the jobs across all batches using
  the observed CUDA grid heights. The profiler checks these against
  `gpu_scans` when available and the sum of folds and showdowns.
* `gap_pct` is the percentage of time between the first kernel start and last
  kernel finish outside these kernels on the solver's single stream. It can
  include scheduling delays. Small launches have fewer blocks than the GPU
  has streaming multiprocessors. Even perfect scheduling cannot give each
  multiprocessor one block in such a launch.
* `resources.txt` gives the [driver's occupancy ceiling](resources.cpp)
  for 128 threads per block and checks counter permissions. Actual occupancy,
  SM utilisation, cache hit rates, bandwidth and warp stalls require a separate
  hardware-counter profile. The test machine returned
  `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES` for counter access.
* The individual trace CSVs report timestamps in nanoseconds. Match a launch
  and its kernel by correlation ID. GPU kernels execute asynchronously.

## Comparing two solver builds

Save the CUDA binary before changing the solver. For the query layout
comparison the baseline was commit `d0b3c92`.

```sh
bazel build --config=cuda //poker:river
cp bazel-bin/poker/river /tmp/river-before
```

After changing the solver, build again and run the comparison.

```sh
bazel build --config=cuda //poker:river
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before > /tmp/comparison.csv
bazel test --config=cuda //poker:gpu_test //poker/...
```

The [comparison script](compare_traversal.py) alternates which build runs
first and stops if the full-precision solver summaries differ. It uses the
normal solver without CUPTI instrumentation. Pass `--cases plo6 turn6 flop6`
to select a subset. Each CSV row records one solve. The `gpu_bytes` column
counts explicit solver buffers and excludes driver and context memory.
Use `--terminals` to compare the single-worker streaming mode. It does
not report device bytes. The scan count is blank for builds predating
the counter.

## RTX 3060 kernel times before interleaving

Median shares of summed kernel time across three 100-iteration trials per
[fixture](../omaha_cases.py). All 18 traces matched their controls.
The shares exclude CPU work, transfers and gaps. Percentages are rounded.

| Case | Kernel ms | Scan | Evaluate | Descend | Ascend | Deal | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| plo4 | 24.6 | 36.4% | 22.0% | 18.3% | 23.4% | — | — |
| plo5 | 314.2 | 40.7% | 52.9% | 2.8% | 3.6% | — | — |
| plo6 | 723.2 | 31.8% | 65.3% | 1.2% | 1.6% | — | — |
| turn4 | 18.1 | 8.9% | 7.6% | 17.4% | 16.8% | 39.6% | 9.6% |
| turn4-full-mixed | 601.3 | 21.8% | 22.7% | 14.7% | 16.8% | 19.5% | 4.4% |
| flop4 | 134.2 | 23.0% | 24.9% | 10.7% | 11.8% | 23.9% | 5.8% |

The river cases use standard sizes. Both turns use pot-sized river openings.
The larger turn has the standard turn menu with repeated raises. The smaller
turn uses pot-sized openings and maximum raises. The flop uses pot-sized stacks
and all-in openings. The CPU evaluator requested 12 workers and used 3, 7 or 12
depending on the betting tree. These runs compare computation at a fixed amount
of work. Use [traversal.py](traversal.py) for time to a common accuracy target.

On the PLO6 river, the two kernels that build and read blocker prefix sums
used 97% of GPU time. The final download took 0.43 ms. On the small turn,
3,000 of 5,000 launches had fewer blocks than the 28 multiprocessors, and
36% of the kernel span fell between kernels. Tracing increased median paired
loop time by about 7% on that small turn, versus under 1% on PLO5 and PLO6
rivers. Treat the smaller workload's timing as approximate.

## Effect of interleaving the blocker queries

The [board plan](../../gpu/terminals.cpp) groups consecutive hero hands in
warps of 32. The first lookup for each hand is adjacent in memory, then the
second lookup for each hand, and so on. The [evaluation kernel](../../gpu/terminals.cu)
uses each hand's count and stride so it skips padding and adds terms in
the original order. A partial warp only stores its active columns. If a
group would need more padding than useful entries, it keeps contiguous
rows per hand. Both CUDA training modes use this layout.

These are untraced medians from four paired runs on an RTX 3060 with
100 iterations of exact-chance FP32 DCFR per solve, using full GPU traversal.
Loop times include one final CPU best response. Wall times include setup and
teardown. All 80 full-precision CLI summaries matched their respective
baselines. The flop cases use a pot-sized stack and all-in openings.

| Case | Loop before → after (ms) | Change | Wall before → after (ms) | Device memory change |
|---|---:|---:|---:|---:|
| plo4 | 31.5 → 30.8 | −2.2% | 444 → 470 | +0.50% |
| plo5 | 339.7 → 277.5 | −18.3% | 816 → 712 | +0.24% |
| plo6 | 787.9 → 580.9 | −26.3% | 1,254 → 1,075 | +0.59% |
| turn4 | 29.0 → 28.5 | −1.8% | 456 → 434 | +0.88% |
| turn4-full-mixed | 664.2 → 660.6 | −0.5% | 1,203 → 1,201 | +0.01% |
| turn5 | 84.5 → 83.8 | −0.8% | 515 → 525 | +0.44% |
| turn6 | 72.0 → 70.6 | −1.9% | 493 → 497 | +0.44% |
| flop4 | 159.3 → 165.1 | +3.7% | 750 → 744 | +1.82% |
| flop5 | 1,249.0 → 1,195.0 | −4.3% | 2,388 → 2,394 | +1.22% |
| flop6 | 894.3 → 844.8 | −5.5% | 1,999 → 1,950 | +1.23% |

The clearest gains are on the two wider rivers. Treat small differences
as tentative given the variance across runs. The memory figures are
specific to the tested ranges. Uneven row lengths determine how many
lookup slots would be wasted on any particular board.

The small PLO4 flop had the largest apparent slowdown. Repeating it with
`--cases flop4 --iterations 400 --repeat 6` gave 599.2 ms before and 602.7 ms
after (+0.6%). All 12 summaries agreed. There is little evidence of a
speed benefit for this case.

## Reusing scans for consecutive leaves

The [batch builder](../../gpu/blockers.hpp) puts the jobs that produce
prefix sums first. The scan kernel runs only those rows. The evaluation
kernel runs every row, writing each action's value to its original offset.
Two adjacent leaves share a scan only within one board, batch and player pass.

* Full traversal assigns distinct offsets to opponent actions and runouts
  when it builds the schedule. Hero's own actions can retain the same
  opponent offset, so matching offsets are sufficient on a given board.
* In streaming mode the CPU can overwrite a reach vector between actions.
  The solver compares every weight against the staged copy before reusing
  its offset. This can also catch numerically identical ranges reached
  through separate actions. Output order still follows the CPU traversal.

For these results the saved binary was built from `84ff66c`, which already
interleaves hero queries. Each row reports medians for four pairs of
100-iteration solves on an RTX 3060 with exact chance and FP32 DCFR.
The comparison checks the full-precision CLI summary on every run.
Times are in milliseconds. Scans and leaves are totals per iteration
across both player passes. Previously every leaf required one scan.

| Case | Scans / leaves | Loop before → after | Loop change | Wall before → after |
|---|---:|---:|---:|---:|
| plo4 | 260 / 346 | 31.0 → 29.0 | −6.3% | 452 → 449 |
| plo5 | 260 / 346 | 277.8 → 239.5 | −13.8% | 738 → 681 |
| plo6 | 260 / 346 | 594.0 → 541.1 | −8.9% | 1,044 → 1,007 |
| turn4-full-mixed | 185,741 / 224,428 | 663.0 → 656.2 | −1.0% | 1,181 → 1,206 |
| flop4 | 37,832 / 42,536 | 157.6 → 154.0 | −2.3% | 747 → 733 |

The scan savings are exact for these trees. Small timing differences are
sensitive to run-to-run variation. Explicit device memory decreased 12.6%
on the PLO4 river and 2.5% on the flop and stayed unchanged elsewhere.
A separate CUPTI run confirmed the job counts on PLO6 and the mixed turn.

```sh
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --cases plo4 plo5 plo6 turn4-full-mixed flop4 > /tmp/reuse.csv
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --terminals --iterations 20 --repeat 2 --cases plo4 plo5 plo6 turn4 flop4 > /tmp/stream.csv
```

The shorter streaming check matched the original summaries on all five
fixtures. Median loop times changed by +3.0%, −7.2%, −7.4%, −8.5% and
−10.6%, respectively. Two pairs per fixture give a preliminary estimate.
