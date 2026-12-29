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

See [current turn benchmark menus](../README.md) before comparing with older
measurements. Earlier tables used the menus stated in each section.

To measure [all-in caching](../../flop.md#called-all-ins) in one build, run

```sh
python3 -B poker/benchmark/gpu/compare_traversal.py --compare-all-ins \
    --target 0.001 --interval 25 --iterations 700 --repeat 3 \
    --cases turn4 flop6-small > /tmp/all-ins.csv
```

The script alternates which version runs first. It checks that the cache
was used only in the enabled run and that both solves reached the target.
The table changes floating-point summation order, which can change the
iteration count. Compare `wall_ms` for time to target and `gpu_bytes` for
device storage. The profiler reports the new kernel as `evaluate_all_in`.

To repeat a single case, append `--cases plo6 --iterations 100 --repeat 3`.
Choose a new output directory to keep earlier measurements. The profiler
overwrites files of the same name. Use `--binary PATH` to select a CUDA
binary built from the same source. Kernel resource checks compile the
current checkout independently with the same PTX target as the Bazel build.

For a time-to-target comparison, vary the averaging exponent while keeping
the evaluation interval fixed. Add `--no-gpu-screening` to check every
checkpoint on the CPU. Repeat across boards and targets before choosing
an exponent. Earlier quadratic experiments used `--gamma=2`.

```sh
for gamma in 2 4 6 8; do
    python3 -B poker/benchmark/gpu/profile_traversal.py \
        --output "/tmp/poker-gamma-$gamma" --gamma "$gamma" \
        --iterations 500 --target 0.001 --interval 10 \
        --cases turn4-deep turn5-deep turn6-deep turn6-monotone-deep
done
```

## Reading the trace

The runner launches the normal solver twice for each trial, alternating order.
One run uses [CUPTI activity tracing](activity.cpp) and one runs uninstrumented.
Both use exact chance and FP32 DCFR. By default they run a fixed number
of iterations with one final double-precision CPU evaluation. With
`--target` they can stop early. The script checks the full-precision CLI
results match. It also checks every traced launch against its GPU kernel
record, the terminal batch counts, two root downloads per GPU estimate
and one full strategy download per CPU check.

* `timings.csv` lists calls, total milliseconds and mean microseconds per
  operation. The named kernels run on the GPU. The launch row measures
  CPU driver calls which can overlap GPU execution, including waits for
  queue space. Adding that row to GPU time would double count work.
* `runs.csv` gives process and loop times without tracing and loop time with
  tracing. The loop includes the final best-response check. Whole-process time
  also includes startup, module loading, setup, EV and teardown. The context
  creation time is a traced driver measurement.
* `scan_rows`, `evaluate_rows` and `bitset_rows` count terminal jobs.
  Prefix and card-bitset launches give the count in the CUDA grid height.
  For `evaluate_direct`, the profiler checks `gpu_bitsets` against four
  warps per block times the grid width, allowing up to three unused warps
  per launch. The two evaluation counts
  sum to `gpu_folds + gpu_showdowns - gpu_pairs`. Each paired evaluation
  produces two outputs.
* `gap_pct` is the percentage of time between the first kernel start and last
  kernel finish outside these kernels on the solver's single stream. It can
  include scheduling delays. Small launches have fewer blocks than the GPU
  has streaming multiprocessors. Even perfect scheduling cannot give each
  multiprocessor one block in such a launch.
* `resources.txt` gives the [driver's occupancy ceiling](resources.cpp)
  for each block size and checks counter permissions. Card bitsets use
  256 threads per block. The other kernels use 128. The `flop6-small`
  fixture exercises direct masks and the `*_packed` traversal kernels
  that handle eight independent rows per block. Actual occupancy,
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
the counter. Pass `--target 0.001 --interval 50` to check exploitability
every 50 iterations and stop at 0.1% of the starting pot. In this mode
`--iterations` sets the cap. Check `target_met` alongside the actual
iteration count and `gap_chips` in the CSV. When comparing bitsets with
prefix sums, use [the target-based comparison](#selective-plo6-bitsets)
to account for the different floating-point summation order.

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

## Grouping and interleaving short blocker lists

The [layout builder](../../gpu/scan_layout.hpp) counts nonempty opponent
lists of each length from 1 to 12. It places lists of the same length
together. Within a group of up to 32 lists, it stores all first columns
together, followed by all second columns and so on. The GPU writes prefix
sums in the same order. A partial group uses its actual width as the stride.
Longer lists remain contiguous, with one warp scanning each list.

The CPU still searches a contiguous sorted rank array. Each rank boundary
maps directly to the new physical prefix position, so the GPU needs no
extra index table. Both training modes use this layout. The sum order
within each list and within each hero hand is unchanged.

The baseline was `bcec060`, including scan reuse and interleaved hero
queries. After saving the old executable as described above, run the
following commands against the new CUDA build.

```sh
bazel test //poker:scan_layout_test
bazel test --config=cuda //poker:gpu_test //poker/...
bazel build --config=cuda //poker:river
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --iterations 400 --repeat 4 --cases plo6 plo5 > /tmp/packed-rivers.csv
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --iterations 100 --repeat 2 --cases plo4 turn4-full-mixed turn5 turn6 flop4 flop5 flop6 > /tmp/packed-streets.csv
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --terminals --iterations 20 --repeat 2 --cases plo5 plo6 turn4 flop4 > /tmp/packed-stream.csv
```

These are medians in milliseconds on the RTX 3060 for full traversal
with exact chance and FP32 DCFR. Each comparison uses the same iteration
count and one final CPU best response. The timings measure fixed work.
The flop cases use a pot-sized stack and all-in openings.

| Case | Iterations | Loop before → after | Loop change | Process before → after |
|---|---:|---:|---:|---:|
| plo6 | 400 | 2,090 → 1,540 | −26.4% | 2,603 → 2,014 |
| plo5 | 400 | 916 → 805 | −12.1% | 1,344 → 1,259 |
| plo4 | 100 | 29.4 → 28.2 | −3.9% | 450 → 444 |
| turn4-full-mixed | 100 | 681 → 651 | −4.3% | 1,207 → 1,196 |
| turn5 | 100 | 79.2 → 78.8 | −0.5% | 553 → 545 |
| turn6 | 100 | 68.5 → 66.8 | −2.5% | 573 → 524 |
| flop4 | 100 | 164.7 → 167.5 | +1.7% | 854 → 783 |
| flop5 | 100 | 1,183 → 1,200 | +1.4% | 2,517 → 2,645 |
| flop6 | 100 | 817 → 813 | −0.5% | 1,944 → 1,924 |

The 44 full-traversal runs and 16 streaming runs matched the corresponding
full-precision summaries. Explicit GPU allocations for full traversal were
identical across builds. CPU setup uses two additional integers per subset
of the board currently being built. In the short streaming check, loop
times changed by −1.3% on PLO5, −10.3% on PLO6, +4.8% on turn4 and −0.6%
on flop4. Two pairs per fixture give limited evidence for small differences.

### Remaining GPU work

Median shares of kernel time after grouping and interleaving, using three
CUPTI traces of 80 iterations each. These exclude CPU time, copies and
gaps. The two decision kernels are `descend` and `ascend`. The two chance
kernels are `deal` and `average`. Percentages are rounded.

| Case | Scan | Evaluate | Descend | Ascend | Deal | Average |
|---|---:|---:|---:|---:|---:|---:|
| plo6 | 36.3% | 58.0% | 2.5% | 3.2% | — | — |
| plo5 | 44.4% | 44.8% | 4.7% | 6.1% | — | — |
| turn4-full-mixed | 21.6% | 21.7% | 15.1% | 17.3% | 19.7% | 4.6% |
| flop4 | 26.4% | 23.9% | 10.2% | 11.2% | 22.7% | 5.6% |
| flop6 | 38.4% | 28.5% | 5.4% | 7.3% | 14.5% | 5.7% |

```sh
python3 -B poker/benchmark/gpu/profile_traversal.py --iterations 80 --repeat 3 \
    --cases plo6 plo5 turn4-full-mixed flop4 flop6 --output /tmp/packed-profile
```

## Sharing fold and call queries

When hero faces a river bet, the call calculation already reads the
compatible opponent weight for the fold. The GPU now accumulates that
weight while computing showdown values and writes both action payoffs.
The baseline at `e2e7aae` already shared the prefix scan. In each of the
four deep fixtures, 2,880 pairs per iteration reduced evaluation rows
from 14,556 to 11,676 (19.8%). The number of scans stayed at 11,676.

The [fixtures](../omaha_cases.py) use synthetic ranges on Ac Kd 8c 7h,
100 chips in the pot and 800 behind. Both seats can open for half pot
or pot and raise to 3× or the legal maximum on the turn. River openings
are pot-sized up to the remaining stack. These tests enumerate all 48
river cards. They use the solver's usual card removal for both ranges.

### Time to 0.1% of pot on an RTX 3060

Medians of four pairs with alternating order. FP32 DCFR ran on the GPU.
The loop includes double-precision CPU best responses every 50 iterations.
Process time also includes CUDA setup, tree construction and shutdown.
Both builds first passed at the same checkpoint and returned identical
full-precision EV and exploitability summaries in each case.

| Case | OOP × IP hands | Iterations | Exploitability in chips | Loop ms before → after | Saved ms (%) | Process ms before → after | Saved ms (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| turn4-deep | 624 × 736 | 100 | 0.094696 | 524.47 → 503.35 | 21.12 (4.0%) | 1,067.81 → 1,038.41 | 29.40 (2.8%) |
| turn5-deep | 810 × 900 | 100 | 0.088661 | 879.00 → 835.72 | 43.28 (4.9%) | 1,458.37 → 1,408.79 | 49.59 (3.4%) |
| turn6-deep | 612 × 678 | 100 | 0.070907 | 856.74 → 798.60 | 58.14 (6.8%) | 1,416.97 → 1,353.94 | 63.04 (4.4%) |
| turn4-weighted-deep | 2,554 × 3,139 | 150 | 0.088975 | 6,940.23 → 6,291.49 | 648.73 (9.3%) | 7,992.78 → 7,362.49 | 630.28 (7.9%) |

The smaller three cases also ran for 160 iterations with one final check.
Loop savings were 36.61 ms (4.7%), 99.74 ms (7.4%) and 132.30 ms (10.0%)
respectively. Short trials were noisier. At 50 iterations the PLO6 loop
took 40.09 ms longer (8.2%). A separate 30-iteration CUPTI trace per case
put scan plus evaluation at 53.7%, 66.2% and 73.0% of GPU kernel time.

### Larger betting menus

`turn4-deep-sizes` keeps 624 × 736 hands and 800 behind, uses all standard
PLO turn openings and allows half-pot and pot river openings. It produced
98,048 terminal outputs per iteration and allocated 1,022 MiB on the GPU.
`turn4-deep-raises` uses 87 × 103 hands and 600 behind with the standard
turn opening and repeated raise menus, then pot-sized river openings.
It produced 478,416 outputs and allocated 824 MiB. These were 12-iteration
stress tests. Neither reached the accuracy target in that time.

### Reproducing the comparisons

Save the baseline as `/tmp/river-before` as described above. Run from the
repository root with the updated CUDA binary in `bazel-bin/poker/river`.

```sh
compare=poker/benchmark/gpu/compare_traversal.py
python3 -B "$compare" /tmp/river-before --iterations 1000 --repeat 4 --target 0.001 --interval 50 \
    --cases turn4-deep turn5-deep turn6-deep > /tmp/deep-target.csv
python3 -B "$compare" /tmp/river-before --iterations 500 --repeat 4 --target 0.001 --interval 50 \
    --cases turn4-weighted-deep > /tmp/weighted-target.csv
python3 -B "$compare" /tmp/river-before --iterations 160 --repeat 4 \
    --cases turn6-deep turn4-deep turn5-deep > /tmp/deep-fixed.csv
python3 -B "$compare" /tmp/river-before --iterations 12 --repeat 2 \
    --cases turn4-deep-sizes turn4-deep-raises > /tmp/deep-stress.csv
```

## Compressing blocker indices

Both GPU modes choose an index width for each board and player. With at
most 32,767 prefix slots and 65,536 opponent reach columns, one query takes
6 bytes and each column takes 2 bytes. Larger plans keep the original
12-byte queries and 4-byte columns. Slots use signed one-based indices
for addition and subtraction. Columns use unsigned zero-based indices.
A single batch can mix both formats. All reach weights, sums and payoffs
retain their original precision.

The baseline already combined fold and call queries. Each build ran the
same deep cases described above with a 0.1% pot target and checks every
50 iterations. Six alternating pairs per game ran separately from the
test suite. The wider weighted case used four pairs. GPU MiB counts
explicit device allocations. A negative saving means the run took longer.

| Case | Iterations | Loop ms before → after | Saved ms (%) | Process ms before → after | Saved ms (%) | GPU MiB after | Saved MiB (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| turn4-deep | 100 | 494.59 → 485.46 | 9.13 (1.85%) | 1,012.22 → 1,058.69 | −46.47 (−4.59%) | 180.33 | 2.32 (1.27%) |
| turn5-deep | 100 | 867.36 → 816.22 | 51.14 (5.90%) | 1,491.69 → 1,468.81 | 22.89 (1.53%) | 218.99 | 5.03 (2.25%) |
| turn6-deep | 100 | 800.59 → 772.40 | 28.19 (3.52%) | 1,398.33 → 1,413.76 | −15.43 (−1.10%) | 168.10 | 5.64 (3.25%) |
| turn4-weighted-deep | 150 | 6,310.07 → 6,316.15 | −6.07 (−0.10%) | 7,483.50 → 7,536.27 | −52.76 (−0.71%) | 750.42 | 2.06 (0.27%) |
| turn4-deep-sizes | 200 | 5,791.56 → 5,705.86 | 85.70 (1.48%) | 6,724.32 → 6,648.16 | 76.16 (1.13%) | 1,019.92 | 2.32 (0.23%) |
| turn4-deep-raises | 150 | 4,102.62 → 4,126.73 | −24.11 (−0.59%) | 5,168.62 → 5,198.22 | −29.61 (−0.57%) | 823.67 | 0.37 (0.05%) |

The first three cases used compact indices for every board. The weighted
case used them for only 7 of 98 board and player combinations. Its largest
plan needed 41,544 slots. That explains the smaller reduction in device
storage. The training loop got faster in the first three cases. Including
process startup, only PLO5 was faster among those three.

The final two rows use the larger menus described above. Each has one
pair of runs, so treat those times as estimates of solve cost. All cases
returned identical full-precision EV and exploitability summaries across
builds. To repeat, save the CUDA binary from `75e7f92` as `/tmp/river-before`,
then build the updated solver.

```sh
compare=poker/benchmark/gpu/compare_traversal.py
python3 -B "$compare" /tmp/river-before --iterations 1000 --repeat 6 --target 0.001 --interval 50 \
    --cases turn4-deep turn5-deep turn6-deep > /tmp/compact-deep.csv
python3 -B "$compare" /tmp/river-before --iterations 500 --repeat 4 --target 0.001 --interval 50 \
    --cases turn4-weighted-deep > /tmp/compact-weighted.csv
python3 -B "$compare" /tmp/river-before --iterations 400 --repeat 1 --target 0.001 --interval 50 \
    --cases turn4-deep-sizes turn4-deep-raises > /tmp/compact-menus.csv
```

## Compiling CUDA kernels during the build

The baseline at `45ae29e` compiled CUDA source inside each solve. The new
build embeds PTX and reuses a private CUDA context and loaded module on
each thread. On the RTX 3060 the main saving was in startup. The median
training loop changed by less than 1% on the three deep turn cases.

### Fresh command-line processes

Medians in milliseconds from four alternating pairs. The driver used its
normal cache. The timings include context creation and process shutdown.
All builds reached 0.1% of pot at the 100-iteration checkpoint and matched
the full-precision EV and exploitability summaries.

| Case | Process before → after | Saved ms (%) | Loop before → after |
|---|---:|---:|---:|
| turn4-deep | 1,030.58 → 867.53 | 163.05 (15.8%) | 492.66 → 490.89 |
| turn5-deep | 1,382.06 → 1,210.73 | 171.33 (12.4%) | 798.90 → 792.30 |
| turn6-deep | 1,317.31 → 1,159.82 | 157.49 (12.0%) | 764.71 → 759.23 |

The larger `turn4-weighted-deep` spot passed at 150 iterations in both
builds. Across two alternating pairs, process time fell from 7,527.28 to
7,304.25 ms, saving 223.03 ms (3.0%). Loop time changed by 0.6%.

Save the CUDA binary from `45ae29e` as `/tmp/river-before` before rebuilding.

```sh
bazel build --config=cuda //poker:river
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --cases turn4-deep turn5-deep turn6-deep --iterations 500 \
    --target 0.001 --interval 50 --repeat 4 > /tmp/compiled.csv
```

### Repeated library calls

Two processes per build each called `solve()` three times on the same
thread with fresh game state. These are fixed 30-iteration measurements
including the final CPU check. The second and third calls give four warm
samples per build. The three-solve process figures include the first
call and final teardown. No policy or game state was reused.

| Case | Warm solve ms before → after | Saved ms (%) | Three-solve process ms before → after | Saved ms (%) |
|---|---:|---:|---:|---:|
| turn4-deep | 533.69 → 263.82 | 269.87 (50.6%) | 1,775.96 → 1,184.44 | 591.53 (33.3%) |
| turn6-deep | 644.71 → 355.56 | 289.15 (44.8%) | 2,105.18 → 1,338.38 | 766.81 (36.4%) |

## First river decisions

When the turn ends with chips behind, the GPU used to copy each surviving
hand's reach into a new row for each river. Now each player's first river
decision reads the matching turn hand directly. Both the forward action
calculation and the reverse strategy update use that lookup. The GPU
stores the hand mapping once per board and player. The betting history
selects the turn reach row, so different lines still carry different
weights. The reverse chance calculation keeps the same probabilities and
addition order.

A called turn all-in has no river decision. The deal kernel still copies
the reaches needed by those showdown scans. It also handles flop-to-turn
deals. A thread now copies one surviving child hand, with both players in
the same launch at each depth. These copies reuse the hand mapping
that the decisions read.

### Time to 0.1% of pot on an RTX 3060

The baseline at `74edbab` already embeds PTX. The first four cases use the same
100-chip pot, 800 behind, half-pot and pot turn openings, 3× and maximum
turn raises, and pot-sized river openings as above. The loop includes CPU
best-response checks every 50 iterations. Process time includes setup
and shutdown. All six cases matched the original full-precision EV and
exploitability summaries at the same checkpoint.

The first three rows use medians of four alternating pairs each. The
wider weighted case uses two pairs. The last two rows use the larger
betting menus described above, with only one pair each. Treat these as
rough estimates. Savings use unrounded times.

| Case | Iterations | Loop ms before → after | Saved ms (%) | Process ms before → after | Saved ms (%) | GPU MiB saved |
|---|---:|---:|---:|---:|---:|---:|
| turn4-deep | 100 | 492.56 → 444.62 | 47.94 (9.7%) | 905.73 → 831.48 | 74.26 (8.2%) | 11.31 |
| turn5-deep | 100 | 785.96 → 746.79 | 39.17 (5.0%) | 1,231.03 → 1,177.66 | 53.37 (4.3%) | 13.91 |
| turn6-deep | 100 | 759.87 → 722.25 | 37.62 (5.0%) | 1,187.43 → 1,150.16 | 37.27 (3.1%) | 10.24 |
| turn4-weighted-deep | 150 | 6,555.62 → 5,987.35 | 568.27 (8.7%) | 7,525.40 → 6,875.48 | 649.92 (8.6%) | 47.46 |
| turn4-deep-sizes | 200 | 6,049.21 → 5,576.78 | 472.43 (7.8%) | 6,876.52 → 6,315.84 | 560.67 (8.2%) | 42.19 |
| turn4-deep-raises | 150 | 4,206.43 → 3,516.49 | 689.94 (16.4%) | 5,201.20 → 4,342.66 | 858.54 (16.5%) | 70.65 |

Separate CUPTI traces of 35 iterations showed 700 → 210 deal launches
in each of the three unweighted cases. The median time spent in the deal
kernel fell from 16–18 ms to 1.6–2.1 ms over three pairs per case.
The loop timings above exclude tracing.

Save the previous CUDA executable as `/tmp/river-before`, then run the
following from the repository root.

```sh
bazel build --config=cuda //poker:river
bazel test --config=cuda //poker:gpu_test //poker/...
compare=poker/benchmark/gpu/compare_traversal.py
python3 -B "$compare" /tmp/river-before --iterations 500 --target 0.001 --interval 50 \
    --cases turn4-deep turn5-deep turn6-deep --repeat 4 > /tmp/fusion-deep.csv
python3 -B "$compare" /tmp/river-before --iterations 500 --target 0.001 --interval 50 \
    --cases turn4-weighted-deep --repeat 2 > /tmp/fusion-weighted.csv
python3 -B "$compare" /tmp/river-before --iterations 500 --target 0.001 --interval 50 \
    --cases turn4-deep-sizes turn4-deep-raises --repeat 1 > /tmp/fusion-menus.csv
```

## Selective PLO6 bitsets

On a turn with N and M hands, let E count both players' full-range
entries and all their shared subset entries after dead hands are removed.
The solver selects bitsets when `floor(N * M / 32) <= E`. This empirical
rule compares the cost of testing groups of 32 opponents against the
cost of scanning the lists. For equal range sizes, more shared card
subsets make the lists longer.

The rule applies to full GPU traversal from a PLO6 turn. If suit grouping
combines hands on any board, the solver keeps prefix sums. It also keeps
them when both players have fewer than 32 hands. In a 3 × 2 turn test
over 400 iterations, building the shared lookup tables for bitsets cost
38 ms extra (166 → 204 ms, median of three pairs).

Each bitset job reads six card masks to eliminate blocked hands. It
builds all 16 subset sums for each group of four opponent reaches in
shared memory. One lookup then returns the weight of the compatible
subset. At a showdown the sorted opponent range has two boundaries.
Hands below the first lose to hero, hands between the boundaries tie
and hands above the second beat hero. The kernel splits a group when
it crosses either boundary. Padding in the final group has zero weight.

### Time to 0.1% of pot on an RTX 3060

The baseline at `9328911` already fuses the first river decisions.
These [PLO6 fixtures](../omaha_cases.py) have a 100-chip pot, 800 behind,
half-pot and pot turn openings, 3× and maximum raises and pot-sized
river openings. DCFR uses exact chance and checks the target every 50
iterations. The loop includes those checks. Process time includes setup
and shutdown. Timings are medians of four alternating pairs for the
first two rows and two pairs for the rest.

| Case | Method | Iterations | Loop ms before → after | Saved ms (%) | Process ms before → after | Saved ms (%) | GPU MiB saved | Gap in chips before → after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| turn6-deep | Bitsets | 100 | 997.48 → 869.88 | 127.60 (12.8%) | 1,442.90 → 1,305.66 | 137.24 (9.5%) | 21.70 | 0.07091 → 0.06551 |
| turn6-weighted-deep | Bitsets | 100 | 983.00 → 849.69 | 133.31 (13.6%) | 1,429.82 → 1,288.75 | 141.07 (9.9%) | 21.70 | 0.06966 → 0.06924 |
| turn6-overlap-deep | Bitsets | 100 | 3,832.93 → 1,027.26 | 2,805.67 (73.2%) | 4,459.61 → 1,497.10 | 2,962.51 (66.4%) | 64.54 | 0.08555 → 0.09532 |
| turn6-apart-deep | Prefix | 150 | 543.55 → 539.26 | 4.30 (0.8%) | 953.46 → 945.55 | 7.91 (0.8%) | 0.00 | 0.08085 → 0.08085 |
| turn6-monotone-deep | Bitsets | 300 | 3,002.33 → 2,468.05 | 534.28 (17.8%) | 3,457.58 → 2,900.51 | 557.07 (16.1%) | 21.78 | 0.07617 → 0.07275 |

The overlap and apart cases both have 612 hands per player. The apart
case kept prefix sums and produced identical full-precision output. Its
small timing difference is within run-to-run variation. For the four
bitset cases, both builds reached the target at the same checkpoint.
FP32 addition order changed the final gaps in both directions. The
largest OOP EV difference was below 0.0008 chip.

To reproduce, save the CUDA executable from `9328911` as
`/tmp/river-before` and run the following commands. The optional
`--compare-bitsets` mode requires the target to be met in every run.
It checks identical output across runs using the same method, and
records both EV and exploitability for comparisons between methods.
The default comparison still checks identical output across builds.

```sh
bazel build --config=cuda //poker:river
compare=poker/benchmark/gpu/compare_traversal.py
python3 -B "$compare" /tmp/river-before --compare-bitsets --target 0.001 --interval 50 \
    --iterations 500 --repeat 4 --cases turn6-deep turn6-weighted-deep > /tmp/bitsets-deep.csv
python3 -B "$compare" /tmp/river-before --compare-bitsets --target 0.001 --interval 50 \
    --iterations 500 --repeat 2 --cases turn6-overlap-deep turn6-apart-deep turn6-monotone-deep \
    > /tmp/bitsets-extra.csv
```

## Recomputing action probabilities and skipping empty groups

In full GPU traversal, each decision keeps cumulative regrets and strategy
sums. A thread handles all actions for one hand. It can reconstruct the
probability of each action from the original regret and the sum of positive
regrets before applying the update. Removing the temporary probability
array saves four bytes per hand and action at every decision.

On the PLO6 bitset path, eight lanes check four opponent reaches each.
They share the result across all hero hands in the block. When all 32
weights are zero, the heroes skip the card masks and lookups. A warp
with 128 zero weights also skips building the subset tables. A mixed
group keeps the original summation order.

### Time to 0.1% of pot on an RTX 3060

We compared against `f681213`, which already selected bitsets for these
PLO6 cases. The [turn fixtures](../omaha_cases.py) start with 100 in
the pot and 800 behind, half-pot and pot turn openings, 3× and maximum
raises, and pot river openings. Both builds used FP32 DCFR, exact chance
and CPU best responses every 50 iterations. The loop includes those
checks. Process time also includes startup, setup, final EV and teardown.
Times are medians of four pairs with alternating order. All full-precision
summaries, including the stopping iteration, EV and gap, were identical.

| Case | Iterations | Loop ms before → after | Saved ms (%) | Process ms before → after | Saved ms (%) | GPU MiB saved | Gap in chips |
|---|---:|---:|---:|---:|---:|---:|---:|
| turn4-deep | 100 | 452.25 → 433.74 | 18.52 (4.1%) | 883.17 → 873.26 | 9.91 (1.1%) | 25.12 | 0.09470 |
| turn5-deep | 100 | 760.25 → 733.28 | 26.97 (3.5%) | 1,248.87 → 1,216.91 | 31.96 (2.6%) | 30.87 | 0.08866 |
| turn6-deep | 100 | 602.31 → 380.52 | 221.78 (36.8%) | 994.04 → 770.99 | 223.05 (22.4%) | 22.75 | 0.06551 |
| turn6-monotone-deep | 300 | 1,733.57 → 1,175.15 | 558.42 (32.2%) | 2,121.53 → 1,560.94 | 560.59 (26.4%) | 22.23 | 0.07275 |
| turn6-weighted-deep | 100 | 594.24 → 384.06 | 210.18 (35.4%) | 969.90 → 762.23 | 207.67 (21.4%) | 22.75 | 0.06924 |

Only probability reconstruction applies to PLO4 and PLO5. Both changes
apply to PLO6 here. In a separate 12-iteration check, the standard
raise menu in `turn4-deep-raises` saved 109.54 MiB. That case and
`flop4`, `flop5`, `flop6` and `plo6` also matched the old summaries.

The algorithm matters independently of these kernel timings. At 100
iterations on the first three cases, the former uniform CFR+ default
gave gaps of 5.1721, 5.1514 and 5.1217 chips. The new DCFR default
gave 0.0947, 0.0887 and 0.0655 chips, identical to explicit DCFR
before the changes.

To repeat the timing comparison, save the CUDA binary from `f681213`
as `/tmp/river-before`. The comparison script requests DCFR explicitly.

```sh
bazel build --config=cuda //poker:river
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --target 0.001 --interval 50 --iterations 500 --repeat 4 \
    --cases turn4-deep turn5-deep turn6-deep turn6-weighted-deep turn6-monotone-deep \
    > /tmp/gpu-turn.csv
```

## How the turn solver has changed since f3ca9b8

The first CPU solver and today's solver played the same heads-up games.
We used the [turn4-deep, turn5-deep and turn6-deep ranges](../omaha_cases.py)
on Ac Kd 8c 7h, 100 in the pot, 800 behind, half-pot and pot turn bets,
and pot river bets. We restricted raises to `max` on both builds because
the first version offered fewer raise choices. Each solve enumerated all
48 rivers, requested 12 threads and skipped strategy printing.

### Time to 0.1% of the pot

Median milliseconds across three separate processes per mode on the same
machine. The first solver used CPU FP64 DCFR with quadratic averaging and
checks every 50 iterations. Current CPU runs used FP64 with sixth-power
averaging and checks every 100. Current GPU runs used an RTX 3060, FP32
training, sixth-power averaging and screening every 10. Every stop was
verified on the CPU. Process time includes setup and CUDA startup.

| Game | Hands | Original CPU ms | Current CPU ms | Current GPU ms | GPU speedup over original | Loop only, original → GPU ms |
|---|---|---:|---:|---:|---:|---:|
| PLO4 | 624 × 736 | 2,616 | 1,403 | 564 | 4.64× | 2,497 → 175 |
| PLO5 | 810 × 900 | 3,706 | 1,771 | 773 | 4.80× | 3,582 → 337 |
| PLO6 | 612 × 678 | 3,218 | 1,617 | 524 | 6.14× | 3,112 → 142 |

The old solver stopped at 100 iterations in each case. The GPU stopped
at 70, 80 and 60 respectively. Smaller games can favour the CPU. On the
original `turn4` example with 21 × 36 hands, the old CPU took 74 ms,
the current CPU took 69 ms and the GPU took 343 ms including startup.

### Holding iteration count and weights fixed

Two runs per build, 100 iterations, quadratic averaging and a single
final check. Full-precision CPU EVs and gaps matched the original on all
three spots. The GPU used FP32 and gave slightly different EVs and gaps.
All nine configurations finished below 0.1 chips of exploitability.

| Game | Original CPU loop ms | Current CPU loop ms | Current GPU loop ms | GPU loop speedup | GPU process speedup |
|---|---:|---:|---:|---:|---:|
| PLO4 | 2,528 | 1,277 | 211 | 11.96× | 4.28× |
| PLO5 | 3,345 | 1,710 | 341 | 9.80× | 4.69× |
| PLO6 | 2,909 | 1,403 | 189 | 15.43× | 5.40× |

To repeat the first comparison, build the original sources from
`f3ca9b8` with GCC 14, C++23 and `-O3`. For example, set `old` to
the path to that executable and run the following commands in Bash.

```bash
args=(--game=plo4 AcKd8c7h 'AKQJ,AKQT,AKJT,AQJT' 'QJT9,JT98,T987,9876'
      100 800 50,100 500 max --algorithm=dcfr --summary --threads=12
      --target=0.001 --stats --full-precision)
time "$old" "${args[@]}" --interval=50
time bazel-bin/poker/river "${args[@]}"
time bazel-bin/poker/river "${args[@]}" --gpu-traversal
```

For fixed work, remove the target, change 500 to 100 and add `--gamma=2`
to the two current commands.

## GPU screening and sixth-power averaging

The following measurements restore the usual `3x,max` raises. They compare
the previous GPU defaults at `c1abc4f` against the new defaults at a
0.1% target. Medians of two pairs with reversed order, in loop milliseconds.

| Turn | Iterations before → after | Loop ms before → after | Saved ms (%) | GPU checks | CPU checks | Final gap in chips |
|---|---:|---:|---:|---:|---:|---:|
| PLO4 | 100 → 80 | 413 → 376 | 37 (9.0%) | 8 | 1 | 0.08351 |
| PLO5 | 100 → 70 | 694 → 543 | 151 (21.8%) | 7 | 1 | 0.08848 |
| PLO6 | 100 → 50 | 347 → 229 | 118 (34.0%) | 5 | 1 | 0.09034 |
| PLO6 monotone | 300 → 250 | 1,099 → 960 | 139 (12.6%) | 25 | 1 | 0.09746 |

With `--no-gpu-screening --interval=10` each result matched the screened
run exactly, including the stopping iteration, EV and exploitability.
With `--gamma=2 --no-gpu-screening --interval=100` the full-precision
summaries matched the earlier build.

Two CUPTI traces per deep case showed prefix scans and their queries
taking 62.8% of kernel time on PLO4 and 73.1% on PLO5. The PLO6 bitset
kernel took 60.5%. The best-response decision kernel alone took 0.5–0.8%.
Each screen also runs a reach pass, terminal kernels and chance averaging.

## Turn results with click, 3x and maximum raises

Both builds used the same menu. The main deep cases open half pot or pot on
the turn and pot on the river, with 100 in the pot and 800 behind. Adding
3x to the click and maximum menu grew FP32 training tables by about 62%.
PLO4 went from 150 to 242 MiB, PLO5 from 184 to 298 MiB and PLO6 from
136 to 219 MiB. These are table sizes from `--estimate`, excluding other
device buffers. The last two cases below use 400 behind and only click and
maximum raises to isolate wider ranges.

The baseline already used gamma 6 and GPU screening. The new build overlaps
two 32-entry prefix scans, packs medium-sized blocker tables, skips empty
opponent rows and groups PLO6 rank comparisons on tie-heavy boards.
These single runs each build a fresh game. Each row reports medians of
four before/after pairs in alternating order on an RTX 3060. Loop time
includes checkpoints. Process time also includes setup, final EV and exit.

| Case | Iterations | Gap in chips | Loop ms before → after | Loop ms saved (%) | Process ms before → after |
|---|---:|---:|---:|---:|---:|
| turn4-deep | 70 | 0.09616 | 1,676 → 1,277 | 399 (23.8%) | 2,585 → 2,223 |
| turn5-deep | 80 | 0.08284 | 3,218 → 2,275 | 943 (29.3%) | 4,171 → 3,235 |
| turn6-deep | 60 | 0.06823 | 1,290 → 1,280 | 10 (0.8%) | 2,063 → 2,029 |
| turn5-packed | 50 | 0.09296 | 2,288 → 1,495 | 793 (34.7%) | 3,126 → 2,267 |
| turn6-ties | 50 | 0.07854 | 1,108 → 984 | 125 (11.2%) | 1,739 → 1,624 |

All full-precision summaries matched, including EV, stopping iteration and
CPU-verified exploitability. Ordinary deep PLO6 stayed on the original
bitset kernel. Its timing difference was within run-to-run variation.
The 1,590-hand tie case activated the rank shortcut. The 1,728-hand PLO5
case saved 27.75 MiB of device buffers. The two smaller prefix cases
already fit 16-bit indices and used about 0.46 MiB more for row metadata.

To reproduce with a saved CUDA binary from before these changes, run

```sh
bazel build --config=cuda //poker:river
python3 -B poker/benchmark/gpu/compare_traversal.py /tmp/river-before \
    --cases turn4-deep turn5-deep turn6-deep turn5-packed turn6-ties \
    --iterations 500 --target 0.001 --interval 10 --repeat 4 > /tmp/turn-comparison.csv
```

### Reusing a game for independent solves

For `turn4-deep`, three five-iteration solves with gamma 2, 4 and 6 took
2,073 ms in separate calls to `solve` and 1,291 ms in `solve_gpu_sweep`.
Sharing setup saved 783 ms (37.7%) across three runs. These are medians
of four alternating pairs in one process after a warmup. Both timers
include the first game build, CPU evaluation and final cleanup. The short
runs isolate setup costs and do not establish time to convergence.

The [CLI sweep example](../../README.md#repeating-the-same-spot-with-different-settings)
uses a 0.1% pot target instead. It reached that target in 110, 80 and 70
iterations respectively. Each run began with empty training tables.
