# Heads-up poker solver

Solves NLH by default. Pass `--game=plo4`, `plo5` or `plo6` for Omaha and see
[the Omaha guide](omaha.md) for its ranges and betting rules. For Omaha, three board
cards select the [flop solver](flop.md) and four select the [turn solver](turn.md).
Five cards select a river solve for NLH or Omaha.

Run these from the repository root. Bazel builds the executable before running it.

```sh
bazel run //poker:river
bazel test //poker:all
```

In `//poker:river`, `//poker` selects the directory containing `BUILD.bazel` and
`river` selects the executable defined there. The executable and tests both
depend on the `solver` library. The package uses the repo's C++23 settings
and shared compiler flags. To compile without running, use `bazel build //poker:river`.

For clangd, `bazel run //:compile_commands` writes `compile_commands.json`. Rerun
it after adding files or dependencies.

## Solve to an exploitability target

```sh
bazel run //poker:river -- 2c4d6h8sTc 'TT+,ATs+,KQs,76s:0.5' 'AKo,88+,A9s+' 100 400 standard 5000 \
    --target=0.001 --interval=100 --progress --summary --algorithm=dcfr
```

The target is a fraction of the starting pot. Here 0.001 means 0.1% of the
pot, or 0.1 chips. The solver checks the average strategy every 100 iterations
and at the cap of 5,000. It stops at the first passing check. A single
iteration updates OOP and then IP across their entire ranges.

| Option | Effect |
| --- | --- |
| `--target=0.001` | Stop once the mean best-response gain meets the target. Omit for fixed iterations. |
| `--interval=N` | Check every N iterations. Defaults to 10 with GPU screening and 100 otherwise. |
| `--progress` | Write iteration count, exploitability as a percentage of the pot and elapsed seconds to stderr. |
| `--summary` | Skip constructing and printing the strategy tables. |
| `--algorithm=dcfr` | Default. Discount positive and negative regrets with exponents 1.5 and 0. |
| `--gamma=6` | DCFR averaging exponent. Use 2 to reproduce the earlier quadratic average, 1 for linear or 0 for uniform. |
| `--algorithm=cfr+` | Clip cumulative regrets at zero after each update. |
| `--algorithm=cfr` | Retain signed cumulative regrets and match on the positive part. |
| `--delay=100` | Train through iteration 100 before accumulating averages or checking convergence. Default 0. |
| `--linear` | Weight CFR or CFR+ averages by iteration since the delay. On its own this selects CFR+. Explicit DCFR rejects this flag. |

All three algorithms use alternating updates and weight the average policy
by each hand's own reach. In DCFR the additional weight is
`(iteration - delay)^gamma` after the delay and zero during it.
Changing gamma affects the average strategy and stopping time. It leaves
the regret updates unchanged. Set `SolveConfig::averaging_exponent` in C++.
For long runs the solver scales all weights by the same power of two
to keep the sums finite. It rejects negative, nonfinite or excessively
large exponents for the selected precision and iteration limit.

CFR and CFR+ give iterations equal weight
unless linear averaging is enabled. In C++, set the algorithm to CFR or
CFR+ explicitly when using `linear_averaging`.

The C++ API accepts a `SolveConfig` with an optional `on_progress`
callback. The integer overload still runs a fixed
number of iterations. `Result::exploitability` and `Progress::exploitability`
are in chips.

## Training Omaha on an NVIDIA GPU

The optional CUDA build uses the NVIDIA driver, CUDA headers and NVRTC on
Linux or WSL. Set `CUDA_HOME` for a local toolkit or install the CUDA runtime
and NVRTC Python packages. The regular CPU build has no CUDA dependency.

Bazel uses NVRTC to compile the solver kernels to PTX and embeds the result
in the executable. The standalone solver only needs the NVIDIA driver for
GPU work. The driver can still compile PTX to native code on first load.
Both GPU modes share one private context and loaded module per calling
thread on device 0. Repeated calls to `solve()` on that thread reuse them.
Each solve gets fresh game buffers and releases them before restoring
the caller's CUDA context. The private context stays allocated until the
thread exits. Each new CLI process still pays for context creation.

```sh
bazel build --config=cuda //poker:river
bazel-bin/poker/river --game=plo5 AcKd8c7h2c 'rundown&ds' 'rundown&ss' \
    100 400 standard 700 --algorithm=dcfr --target=0.001 --interval=25 \
    --gpu-traversal --threads=12 --stats --summary
python3 -B poker/benchmark/gpu/traversal.py
bazel test --config=cuda //poker:gpu_test
```

Choose one GPU mode. Both use FP32 for training and double precision on the
CPU for EV and best responses. The C++ API requires `fp32 = true` explicitly.
Both modes support suit grouping and dense reach.

* `--gpu-terminals` runs fold and showdown batches on the GPU with one CPU
  worker traversing the tree. When solving from the turn it supports river sampling.
* `--gpu-traversal` keeps regret matching, reach propagation, chance,
  terminals and regret and strategy updates on the GPU. It enumerates every
  public card or suit representative. Here `--threads` controls CPU evaluation, subject to the
  number of available subtrees.

### Repeating the same spot with different settings

Pass a list of DCFR exponents to train independent strategies on one game tree.

```sh
bazel-bin/poker/river --game=plo4 AcKd8c7h 'AKQJ,AKQT,AKJT,AQJT' 'QJT9,JT98,T987,9876' \
    100 800 50,100 500 click,3x,max --gpu-traversal --threads=12 \
    --target=0.001 --gamma=2,4,6 --stats --summary
```

In C++, `solve_gpu_sweep(spot, configs)` returns one result per configuration
in order. All runs must use full GPU traversal with the same thread count,
suit grouping, strategy export and memory settings. They can vary the
algorithm, averaging, iteration limit and stopping criteria.

The sweep builds and uploads the game once. Each run starts with zero
regrets, zero strategy sums and the original ranges. `gpu_plan_reused=1`
marks runs after the first. The workspaces are released at the end of the
call. Use `--summary` to avoid retaining every exported strategy in RAM.

### GPU exploitability screening

With `--gpu-traversal --target=0.001`, the GPU estimates exploitability
every ten iterations by default. It normalises the accumulated strategies,
propagates reach once and computes each player's best response. Only the
two vectors of root values are downloaded for that estimate.

In a 100-chip pot the CPU checks any estimate at or below 0.101 chips
against the actual target of 0.100 chips. The extra 0.001 chips are an
empirical margin. A GPU overestimate can delay stopping. The CPU always
verifies success, nonfinite estimates and the final iteration using double
precision on the trained strategy. Fixed-iteration solves without a target
or progress callback only evaluate at the end.

`--no-gpu-screening` or `SolveConfig::gpu_screening = false` selects CPU
checks at every checkpoint. Requesting `--progress` or setting `on_progress`
also does this so the reported values stay CPU-verified. Set `--interval`
explicitly to compare the two paths at the same frequency. With `--stats`,
`gpu_checks` counts estimates and `cpu_checks` counts verified checks.

### GPU memory and reach propagation

The full traversal stores rows for the expanded game on the device. Each board
shares its blocker tables across histories. The CPU builds a temporary schedule
by depth. The CPU memory estimate excludes that schedule, CUDA staging and VRAM.
With `--stats`, `gpu_bytes` counts explicit device buffers for full traversal.
The benchmark rotates the three modes and reports process wall time including
startup and a separate iteration time including evaluation checkpoints.

The GPU keeps two FP32 numbers per hand and action at each decision, the
cumulative regret and the average strategy sum. On the way back up the
tree it recomputes action probabilities from that hand's unchanged regrets
before updating them. This saves four bytes per entry at the cost of
repeating regret matching.

In full traversal, each player's first river decision reads that hand's
turn reach directly. For example, IP uses the same hand mapping after
OOP checks or bets. The turn betting history determines the reach row.
Later actions use the reach produced by that player's previous action.
When a turn all-in is called, there is no river decision, so the GPU
copies the surviving hands' reaches for the showdown scan. River
probabilities still weight the values on the way back to the turn.
See [first-decision fusion measurements](benchmark/gpu/PROFILE.md#first-river-decisions).

With prefix sums, both modes share a scan when consecutive leaves in a batch have
the same board and opponent reach. For example, when hero faces a river
bet, folding and calling both use the opponent's betting range. For each
hero hand the call already looks up the total compatible weight needed by
the fold. The GPU now writes both payoffs in that same loop. The solver
rebuilds the sums for every player pass.

With `--stats`, `gpu_pairs` counts the fold/call pairs evaluated together.
The number of evaluation rows is `gpu_folds + gpu_showdowns - gpu_pairs`.
`gpu_scans` counts scheduled prefix rows. In full traversal, a warp checks
each opponent range before scanning it. If every reach is exactly zero,
the GPU skips that scan and writes zero to both outputs of a paired job.

On long lists a warp computes two 32-entry prefix sums together, then
adds the carry in order. The three signed indices for each blocker query
take six bytes through 32,767 slots and eight bytes through 2,097,151
slots. The latter stores one shared sign and three 21-bit magnitudes.
Larger lists or more than 65,536 reach columns use 32-bit indices.
See [the turn benchmarks](benchmark/gpu/PROFILE.md#sharing-fold-and-call-queries).

### GPU blocker methods and small ranges

With `--gpu-traversal`, ungrouped PLO4, PLO5 and PLO6 ranges with at most
32 hands per seat use direct masks on flop, turn and river starts. For each
hero hand on each board the CPU stores three 32-bit words identifying
compatible opponents, wins and losses. Each bit represents one opponent.
One warp loads the current opponent reach weights and sums the weights
selected by each mask. A fold and call can share that work. Ties count
towards compatible weight and pay zero at showdown.

Use `--stats` to see `gpu_direct_masks=1`. Use `--no-direct-masks` to
compare against the previous blocker selection. Separately, traversal
kernels pack eight rows of up to 32 hands into a 128-thread block.
Each row gets 16 threads, with a second pass for hands 17 through 32.
Wider rows keep the original launch layout.

For wider PLO6 turns, the solver can use card bitsets instead.
A card bitset marks every opponent hand containing
that card. Combining the six bitsets for a hero hand identifies the blocked
opponents. The GPU sums the remaining opponents' actual reach weights,
including fractional weights, and can still evaluate a fold and call together.
For each group of 32 opponents, the GPU checks whether any reach weight
is nonzero. If all 32 are zero, every hero hand can skip that group.
This test uses the current action history and has no minimum weight cutoff.
See the [time and memory measurements](benchmark/gpu/PROFILE.md#recomputing-action-probabilities-and-skipping-empty-groups)
for skipping empty groups and recomputing action probabilities.

The [selector](gpu/bitsets.cpp) favours card bitsets when the ranges share
many card subsets. Other wide ranges use prefix scans. If any board groups
multiple hands into one reach column the whole solve keeps prefix scans.
The separate `--gpu-terminals` mode also keeps prefix scans.

For wide ranges with many ties, the GPU can compare a group of 32
opponents at once. Whole groups of ties contribute zero at showdown.
Folds still use their compatible weight. The solver sets `gpu_rank_groups=1`
when the mean river range has at least 1,024 hands and at least 60% of
opponent groups tie with the hero hand. These cutoffs are empirical.

The counter `gpu_bitsets` counts rows evaluated with either kind of mask.
For these solves `gpu_scans` will be zero. All methods enumerate every
legal river. They add weights in a different FP32 order,
so strategies and the checkpoint that meets a target can differ. See the
[measurements and comparison commands](benchmark/gpu/PROFILE.md#selective-plo6-bitsets).

## Benchmarks and verification

The test targets use GoogleTest. To run one suite or case, use Bazel's test filter.

```sh
bazel test //poker:solver_test --test_filter='NoLimit.*' --test_output=all
bazel test //poker:reference_test --test_filter=Showdown.SparseReach --test_output=all
```

See the [CPU benchmark guide](benchmark/README.md) for time-to-target runs,
sampling profiles and paired comparisons between revisions.

```sh
bazel run //poker:benchmark
bazel test //poker:all
```

The benchmark reports median wall time over five solves for QQ versus AA/JJ
(1,000 iterations) and all versus all (50 iterations). Both use the full
standard betting tree with 100 in the pot and 400 behind. Timings include
initialisation, training, best responses and constructing the strategy
tables. Compare the same case, compiler and build settings across revisions.
Iterations per second alone do not measure time to convergence.

The reference test compares every hand's linear showdown value with direct
pairwise enumeration on 1,000 seeded random boards and three full-range
boards. Both paths share the hand evaluator. Separate solver tests cover
hand rankings, analytical equilibria, range parsing, betting and stopping.

## Default bet sizes

The default example uses a 100-chip pot and a 400-chip effective stack.
Both players can check or open for any of these amounts.

| Fraction of pot | ¼ | ⅓ | ½ | ⅔ | ¾ | 1 | 1¼ | 1½ | 2 | 3 | Jam |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chips | 25 | 33 | 50 | 67 | 75 | 100 | 125 | 150 | 200 | 300 | 400 |

Use `standard` in the bet sizes argument to scale this menu to any pot and
stack. The solver rounds to the nearest chip (half up), skips zero and
duplicate amounts, and includes the effective stack exactly once. The jam
appears as `bet-400` in this example. The default ranges are QsQh against AsAh and JsJh on 2c4d6h8sTc.

```sh
bazel run //poker:river -- 2c4d6h8sTc QsQh AsAh,JsJh 100 400 standard 100000
```

## All-in threshold

After rounding, any opening bet (including a custom chip amount) or raise-to
total at least 95% of the effective stack becomes a single all-in action.
For example, with 101 behind, 95 stays separate and 96 through 101 merge.
Change `ALL_IN_THRESHOLD_PERCENT` in `solver.hpp` to tune the cutoff.
Set it to 100 to keep all distinct legal sizes.

## IP raises

Facing an OOP lead, IP can fold, call, click back, raise to 2.5x, 3x or
4x the lead, or jam. The optional last argument replaces the non-all-in
sizes. Use `jam` alone to omit them. Jam is always available with chips behind.

| Input | Meaning | Total facing 50 |
| --- | --- | ---: |
| `click` or `2x` | Minimum raise | 100 |
| `+1.5x` or `2.5x` | Add 1.5 times the bet | 125 |
| `+2x` or `3x` | Add twice the bet | 150 |
| `+3x` or `4x` | Add three times the bet | 200 |
| `jam` | Effective stack | 400 |

A bare `1.5x` is below the minimum raise to an opening bet. Use `jam` for
a short all-in. Targets are rounded to the nearest chip (half up), capped
at the effective stack and deduplicated. Output such as `raise-to-125`
shows the total river contribution. OOP can check-raise or reraise all-in
only. A player facing a jam can fold or call.

## Your own spot

Bazel passes everything after `--` to the program in this order.

```text
BOARD OOP_RANGE IP_RANGE POT EFFECTIVE_STACK BET_SIZES ITERATIONS [IP_RAISES]
```

```sh
bazel run //poker:river -- 2c4d6h8sTc QsQh,9c9d AsAh,JsJh:0.8 100 400 50,100,200 5000 click,+1.5x,3x,4x,jam
```

Amounts are positive integer chips. OOP acts first. Either player can
open for any listed size up to the stack. Include the stack or a size at the
all-in threshold to allow an opening shove when listing chip amounts. No rake.

## Range format

Each player supplies `all`, a comma-separated list of combos and hand classes
without spaces, or a file argument such as `@ranges/oop.txt`. Use ranks `23456789TJQKA` and suits `cdhs`.

| Input | Meaning |
| --- | --- |
| `TT+` | TT, JJ, QQ, KK and AA |
| `AK` | All suited and offsuit AK combos |
| `AKs`, `AKo` | Suited AK only or offsuit AK only |
| `ATs+` | ATs, AJs, AQs and AKs (first rank fixed) |
| `76s:0.5` | All available suited 76 combos with weight 0.5 |
| `QsQh` | Exactly the queen of spades and queen of hearts |
| `AsAh,JsJh:0.5` | Aces have twice the starting weight of jacks |
| `all` | All 1,081 combos that avoid the five board cards, with equal weights |

Weights default to 1 and must be greater than 0 and at most 1. Omit zero-weight
combos. Write the higher rank first in a hand class. Class expansion skips
blocked cards. Explicit combos containing board cards are errors, as are
overlaps such as `KK+,AA` and `AsAh,AhAs`. Range files may contain one or
more comma-separated entries per line. Blank lines are skipped. Relative
paths resolve from the directory where you invoked Bazel.

### How reach changes

Supply the combos and relative weights that reached this river via the earlier
betting line. Each legal deal has weight OOP weight times IP weight. The
solver excludes overlapping cards and normalizes over legal deals.

At a given history each player has one reach weight per combo. When that
player acts, multiply each combo's weight by its probability of taking the
chosen action. For example, after OOP checks in the default spot, suppose
IP plays the following strategy using one bet size.

| IP combo | Starting weight | Bet frequency | Weight after bet | Weight after check |
| --- | ---: | ---: | ---: | ---: |
| `JsJh` | 1 | 0.5 | 0.5 | 0.5 |
| `AsAh` | 1 | 1 | 1 | 0 |

OOP holds `QsQh`, so both combos are possible. Given a bet, the probability
of jacks is 0.5 / (0.5 + 1) = 1/3. CFR keeps the unnormalized weights so
it retains how often each combo took that branch.

### How showdown stays linear

On `2c4d6h8sTc`, consider our sorted range `9s9h,QsQh,KsKh` against
`7s7h,Qs8d,JsJh,AsAh`, all with weight 1. Scan from weakest to strongest,
adding newly beaten opponent combos to a running total.

| Our combo | Newly beaten by rank | Running total | Blocked weight | Win weight |
| --- | --- | ---: | ---: | ---: |
| `9s9h` | `7s7h`, `Qs8d` | 2 | 0 | 2 |
| `QsQh` | `JsJh` | 3 | 1 | 2 |
| `KsKh` | None | 3 | 0 | 3 |

The running total keeps `Qs8d` even when we hold `QsQh`. A separate total
for each card lets us subtract combos containing either hole card just for
the current lookup. A combo containing both cards would tie, so it never
enters the strictly weaker or stronger totals.

The opponent cursor advances at most once per opponent combo in each pass.
A reverse pass counts losses. After the initial sort, each showdown costs
O(N + M) for ranges of sizes N and M, compared with O(N × M) for checking
every pair. This bound applies to one showdown evaluation.

## Reading the code and output

* `card.hpp` defines the integer encoding. `parse_card("Ah")` gives 50,
  `card_name(50)` gives "Ah", `rank_of(50)` gives 14 and `suit_of(50)` gives 2.
  These small functions live in the header-only Bazel target `//poker:card`.
* `solver.hpp` defines the inputs and outputs. A `Hand` contains two card IDs,
  a showdown rank and a starting weight. A `Strategy` groups all hands at
  one public decision. Picking one hand gives the equivalent of one Kuhn
  information set. For example, at `root/check/bet-100`, OOP checked and IP
  bet 100. With actions fold and call, `probabilities[1][0]` is the first
  hand's call frequency.
* `holdem.cpp` ranks each combo once by checking all 21 five-card subsets.
* `betting_tree.cpp` builds the action tree. `solver.cpp` traverses it and alternates updates.
  Each traversal handles a vector of hands. At showdown, two passes over
  sorted hands count weaker and stronger opponent hands, subtracting blocked
  cards. Ties have zero value relative to half the starting pot.
* Training uses two flat arrays for cumulative regrets and accumulated
  strategies. Workers compute action probabilities from positive regrets
  into temporary space reused at each depth. Each decision owns the
  same slice in each array. On each board its row for action `a` starts at
  `board_offset + a * hand_count`, where `hand_count` belongs to the acting
  player. See the [board layout](turn.md#memory-layout-and-precision).
  Returned strategies still use `probabilities[action][hand]`.
* Reported strategies are averages weighted by each player's own reach.
  EV includes the share of the starting pot and deducts river contributions.
  Exploitability is the mean of both players' gains from switching to a best
  response against the other's average strategy, in chips. It measures only
  the configured tree. Decisions rarely reached can have noisy frequencies
  even when overall exploitability is low.
