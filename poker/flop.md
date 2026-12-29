# Heads-up Omaha from the flop

Give the solver a three-card board and two weighted [Omaha ranges](omaha.md).
It trains one strategy across the flop, turn and river. Use `--game=plo4`,
`--game=plo5` or `--game=plo6`. Hold'em still starts on the river.

## Run a small three-street game

```sh
bazel run //poker:flop -- --game=plo4 AcKc8c 'AKQJ&ds' 'QJT9&ds' \
    100 100 standard 400 --turn-bets=standard --river-bets=standard \
    --algorithm=dcfr --isomorphism --threads=6 --target=0.001 --interval=25 \
    --summary --stats --progress
```

This uses 100 chips in the pot and 100 behind. The target is 0.1% of the
starting pot. On a Ryzen 5 5600X, one run reached 0.09057% at iteration 325
in 30.2 seconds with about 146 MiB peak resident memory. The ranges have
21 and 36 hands. A deeper stack or wider ranges can cost much more.

## Choose the actions

The positional sizing argument sets flop openings in chips or takes
`standard`. Use `--turn-bets` and `--river-bets` independently. Both default
to `pot`. Each accepts `standard` or percentages such as `50,100` of the pot
at the start of that street. In C++, these are `Spot::turn_bet_percent` and
`Spot::river_bet_percent`. An empty vector means standard sizes.

Both players can use the [turn raise menu](turn.md#turn) repeatedly on the
flop and turn. The [river rules](turn.md#river) still allow the full raise
menu only for IP facing a lead. Other river raises use the legal maximum.

After a bet of 25 and a call in this example, the turn pot is 150 and each
player has 75 left. OOP acts first. A called flop all-in deals the remaining
two cards without creating further decisions. A fold ends play immediately.

## How the cards are dealt

Each public card removes blocked hands. The solver carries the surviving
hands' reach weights into the next round. For a given pair of hands, the
number of possible cards is smaller than the number of public branches.

| Game | Legal turns per deal | Legal rivers per turn | Ordered pairs per deal |
| --- | ---: | ---: | ---: |
| PLO4 | 41 | 40 | 1,640 |
| PLO5 | 39 | 38 | 1,482 |
| PLO6 | 37 | 36 | 1,332 |

Across the ranges, up to 49 turns and 2,352 ordered turn-river pairs can
occur. These are the `turns` and `rivers` counts under `--stats`. On the
example board, suit grouping reduces the number of turn branches to 23 and
ordered pairs to 675. A symmetry used after the turn must preserve the flop,
the starting ranges and the individual turn card. Different betting histories
on the same board have independent strategies.

Flop training and evaluation account for every legal runout. The
`--sample-rivers` option only applies to solves starting on the turn.
Start with `--summary` to avoid exporting every table. Without it, histories include both physical cards,
for example `root/check/check/turn-2d/check/check/river-3h`.

## Called all-ins

After a jam and call, neither player can bet again. For each pair of
hands, the solver counts wins minus losses across the remaining cards
once. Ties and blocked pairs contribute zero. On the flop it adds up
the turn tables, mapping each hand back to its original row.

For example, suppose a PLO6 hand wins 21 rivers, loses 13 and ties 2
against one opponent hand. A called turn jam contributes
`stake × (21 − 13) / 36 × opponent reach` to that hand's value.
Each iteration uses the current opponent reach for that betting history.
Only the count of 8 is cached. An ordinary call with chips behind still
leads to the full next betting round.

The CPU and `--gpu-traversal` use this by default for exact Omaha solves
with at most 128 surviving hands per seat. This limit bounds the cost of
building a table for every hand pair. Larger ranges, suit isomorphism,
sampled rivers, streamed GPU terminals and solves without enough host
memory for the tables use the original traversal. Use `--no-all-in-cache`
to compare, or set `SolveConfig::all_in_cache = false`.

`--stats` reports host table storage in `all_in_bytes`. A zero means the
cache was unused. `gpu_all_ins` counts called jams evaluated directly
across player passes, including GPU best-response checks. The GPU stores
both table orientations so adjacent threads read adjacent hands. Its
tables and job records are included in `gpu_bytes`.

## How the flop rank cache works

The [CPU rank cache](omaha_ranks.cpp) runs during setup for both CPU and
GPU flop solves. In PLO6, six hole cards give 15 possible pairs. Five
public cards give ten possible triples. Evaluating each combination
directly would require 150 five-card evaluations per hand on each final
board. The previous solver already shared pair scores across hands on a
single board. The cache also shares work across boards.

1. Once per process, rank the 91 possible pairs of hole-card ranks against
   the 455 possible triples of board ranks, allowing repeated ranks.
   Use the same five-card evaluator for ordinary hands and flushes.
2. For each private hand, keep the best hole pair for each triple.
   Store one row for mixed suits and one for each of the four flush suits.
3. For a completed board, read one score per triple and take the maximum
   of the ten. For a triple of one suit, the corresponding row includes
   the best ordinary score as well as any eligible flush.

With Q♣ J♣ T♣ on the board, A♣ K♣ makes a royal flush and A♣ K♥ makes a
straight. Their ranks are identical. Omaha requires exactly two hole cards,
so even four clubs on the board cannot give a player with only one club
a flush. Other triples can also make a full house or quads that beat a flush.

On a fixed flop there are 1,176 unordered pairs of remaining public cards.
Each hand temporarily needs 1,176 four-byte ranks (4,704 bytes). Blocked
entries are zero. Both orders of a pair use the same final rank, while the
solver keeps their betting histories separate. The temporary rows are
released before training. Solves starting on the turn or river continue
to use the [single-board evaluator](omaha_cards.cpp).

## Exact equity without betting

For check-down equity, use [flop_equity](omaha_equity.hpp) in C++ or
the batch tool below. It enumerates every legal runout against each
compatible opposing hand. A win counts as one and a tie as half.
These values describe showdowns with no further betting.

```sh
bazel build //poker:equity
echo 'demo Qc7s8c 1530 2920 1 AsKsAd5d4cKc QdJsTc9h8s6d,QhJcTs9c8h6h:0.4' \
    | bazel-bin/poker/equity --game=plo6 --threads=6
```

Each input line contains `id flop pot stack iterations oop_range ip_range`.
The three integers preserve the training input format and have no effect
on equity. The CLI defaults to PLO6, accepts PLO4 and PLO5, and limits
each seat to 1,024 hands. Threads split independent flops, preserving
input order. The C++ API accepts parsed ranges without this CLI limit.

The example gives OOP 46.7181% equity against the two weighted hands.
In the CSV, seat 0 is OOP. `mass` is a hand's share of the compatible
deals for its seat and `eq` is its conditional equity. The `match_*`
columns describe how that equity varies by opposing hand, and `turn_*`
describes how it varies by next card. The suffixes `std`, `low` and
`high` mean weighted standard deviation and the weight fractions below
25% and above 75%. The `villain` columns describe the opposing hands'
equities against the full hero range. The CLI omits hands with no legal
opponent. The C++ API preserves their positions with zero mass.

This feature calculation takes time proportional to the product of the
range sizes for a fixed deck. The CPU streams pair results into per-hand
totals. The CFR solver uses only the cached ranks and its existing blocker
sweeps.

### Rank inputs for a flop value network

The equity tool can return the showdown ranks it already computed.
The default CSV columns stay unchanged. Choose one extra output on
either backend, including in a persistent stream.

* `--rank-tables` adds 1,176 integer columns. Enumerate off-flop card
  IDs in ascending order, with the smaller ID first and the larger ID in
  the inner loop. Zero marks a draw containing a private card. The same
  column represents the same draw for every hand on this flop.
* `--rank-features` adds 18 inputs. The first nine are frequencies of
  high card through straight flush. The next nine sum `(leading rank − 2) / 12`
  within each category and divide by the total legal draw count. A pair
  uses its pair rank, a flush its highest card, and a wheel uses five.
  The inputs are invariant to suit renaming and runout order.

These describe the hand against the remaining deck before conditioning
on the opponent. For PLO6 a hand has 903 possible draws on the flop.
A known opposing hand reduces this to 666. The original equity columns
continue to account for the weighted opponent range and card removal.

In C++, pass a `FlopRanks::Table*` to `flop_equity` or a span of tables
to `GpuEquity::evaluate`, then call `rank_features(table[seat][hand])`.
Requesting tables on CUDA transfers the ranks once per device batch.
With the default options the table stays on the GPU.

For a PyTorch model with raw rank rows already in memory, the following
produces the same inputs as the compact CSV. Keep ranks as integers
until after pooling. Exclude padded hands from the training loss.

```python
from poker.equity.rank_inputs import rank_features
import torch

# ranks has shape [batch, hands, 1176], equity has shape [batch, hands, features].
inputs = torch.cat([equity, rank_features(ranks)], dim=-1)
```

After building `//poker:equity`, run
`python3 -B -m unittest poker.equity.test_rank_inputs` with PyTorch installed
to compare the two formats. The C++ solver has no PyTorch dependency.

## Persistent GPU equity

For repeated training batches, build the CUDA version and keep one process
open. The default evaluator is still the CPU. Both modes accept the same
input lines and produce the same CSV columns.

```sh
bazel build --config=cuda //poker:equity
bazel-bin/poker/equity --game=plo6 --gpu --stream --threads=6
```

Read the CSV header once at startup. Send one or more spot lines followed
by a blank line, flush the input and read the output through its blank
line. Repeat for the next batch. Close stdin to exit. Each request is
buffered in host memory. Without `--stream`, the tool reads ordinary
files in chunks of 256 lines and reuses the same evaluator until EOF.
See [the Python benchmark](benchmark/flop_equity.py) for a pipe example.

In C++, construct one [GpuEquity](omaha_equity.hpp) per calling thread.
Pass a span of `EquitySpot` objects to `evaluate` for each batch. Results
preserve spot order and hand order. A C++ batch may mix PLO4, PLO5 and
PLO6 flops. Create, use and destroy the evaluator on the same thread.

The evaluator uses the solver's per-thread CUDA context and embedded
kernels. It uploads the universal rank table once and retains about
37 MiB of device buffers. Each request supplies fresh boards, hands
and weights. The [first kernel](gpu/equity.cu) ranks every hand on
1,176 runouts. The second counts wins and ties for compatible pairs.
The CPU then applies the current range weights in the same order as the
CPU-only evaluator. No learned strategy or feature result is cached.

The [batcher](gpu/equity.cpp) groups up to 128 flops and 4,096 hands
total. It splits more than 131,072 compatible matchups into separate
launches without recomputing the ranks. The C++ limit per flop is 4,096
hands across both seats. Host memory for scores scales with the number
of compatible pairs in the batch. The CLI retains its 1,024-hand limit
per seat. See [the measurements](benchmark/README.md#persistent-gpu-equity).

## Estimate memory before training

```sh
bazel run //poker:flop -- --game=plo4 AcKc8c \
    'AKQJ&ds,AKQT&ds,AKJT&ds,AQJT&ds' 'QJT9&ds,JT98&ds,T987&ds,9876&ds' \
    100 1500 standard 1 --turn-bets=standard --river-bets=standard \
    --isomorphism --fp32 --summary --estimate
```

`--estimate` builds the betting template and card data, counts the training
entries and exits without allocating the two training tables. The CLI still
takes an iteration count, but runs zero iterations. C++ callers can set
`SolveConfig::estimate_only` and read `Result::stats`. EV and exploitability
are unavailable in this mode.

This example has 90 versus 117 hands. The tables would take about 642 GiB
even after suit grouping. River decisions account for 99.47% of that total.
The execution tree itself uses 95 MiB because each betting history shares
its instructions across cards. Change the stack from 1500 to 100 to see
the effect of reducing SPR from 15 to 1.

The two training array sizes are exact for the specified menus, ranges,
precision and suit grouping. The total solve estimate also allows for the
board data, temporary buffers, and requested strategy export. These costs
are approximate. The default `--memory-mib=2048` checks setup first, then
checks the full estimate before training. A dry run can report tables larger
than the budget as long as setup fits. It can still reject oversized setups.
Use the same `--summary` setting when comparing with an actual solve.

## Check a result

```sh
bazel test //poker:omaha_equity_test //poker:flop_test //poker:turn_verify --test_output=all
```

[GoogleTest](flop_test.cpp) checks card counts, betting, a known payoff,
memory limits and suit grouping. The [Python verifier](verification/verify_turn.py)
replays exported strategies against all legal private deals and ordered public
cards on small fixtures. It computes EV and both best responses independently.
See the [benchmark guide](benchmark/README.md#flop-and-turn-memory) for timings.
