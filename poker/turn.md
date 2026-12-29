# Solving heads-up Omaha from the turn

Use a four-card board with `--game=plo4`, `--game=plo5` or `--game=plo6`.
The turn and every river continuation train in a single CFR game. Both players
start with the supplied [weighted ranges](omaha.md#build-a-range).

## First solve

```sh
bazel run //poker:turn -- --game=plo4 AcKc8c7c 'AKQJ&ds' 'QJT9&ds' \
    100 400 standard 1000 --algorithm=dcfr --isomorphism --threads=4 \
    --target=0.001 --interval=50 --stats --summary
```

The example uses a pot of 100 chips, 400 behind, standard turn bets and
raises, and at most 1,000 iterations. It checks for exploitability at or
below 0.1 chips every 50 iterations. The target applies to this bet menu.

`//poker:turn` is a Bazel alias for `//poker:river`. The shared executable
uses the board length to select the street. C++ callers use the same
`river::solve(spot, config)` entry point. NLH remains river-only.

Omit `--summary` to export all decision tables. Each history includes
the actual river card. For example, `root/bet-100/call/river-Td` is OOP's
first decision on the ten of diamonds after a turn bet and call.
Output tables omit hands that cannot participate in a legal joint deal.

## Betting and stacks

### Turn

With `standard`, either player can open for ¼, ⅓, ½, ⅔, ¾ or full pot.
At 100 in the pot and 400 behind this gives 25, 33, 50, 67, 75 and 100.
The larger fractions in the shared opening menu all cap at pot in Omaha.
A stack of 52 instead gives 25, 33 and 52. Opening for 50 merges into
the jam at the 95% threshold. You can also list chip amounts such as
`25,50,100`. In C++, an empty `Spot::bets` selects standard turn sizes.

Either seat can check-raise, raise a lead or re-raise as often as the
stacks allow. The default menu is `click,2.5x,3x,4x,max`. The optional
argument after the iteration count replaces it. For instance,
`100 400 standard 1000 click,3x,max` keeps three raise options and
`100 400 100 1000 max` gives a smaller pot-only tree.

| Size | Facing 50 | Facing a raise from 50 to 125 |
| --- | ---: | ---: |
| `click` or `2x` | 100 | 200 |
| `+1.5x` or `2.5x` | 125 | 313 |
| `+2x` or `3x` | 150 | 375 |
| `+3x` or `4x` | 200 | 400 |
| `max` | 250 | 400 |

These are total commitments on the turn. A click repeats the previous
increment, so 50 → 125 adds 75 and the next click adds another 75.
Larger multiples scale the opponent's total and round half chips up.
The legal maximum is always included once. With starting pot P, opposing
total B and starting stack S, it is `min(S, P + 3B)`. When a jam is legal,
totals at or above 95% of S merge into it. A short all-in can be smaller
than a full raise. Facing any all-in, the choices are fold and call.

### River

After a call, add twice the matched contribution to the turn pot. Subtract
that contribution from each stack and reset the round's commitments.
A check-through keeps the pot and stacks unchanged. OOP acts first again.

| Option | River opening sizes |
| --- | --- |
| `--river-bets=pot` | Default. Pot or the remaining stack, whichever is smaller |
| `--river-bets=50,100` | Half and full pot, rounded to whole chips |
| `--river-bets=standard` | The standard Omaha fractions, recalculated for the river pot |

In C++, `Spot::river_bet_percent` defaults to `{100}`. An empty list selects
the standard sizes. The existing `Spot::ip_raise_to` field controls both
seats on the turn and IP facing an OOP lead on the river. River check-raises
and subsequent river raises use the legal maximum only.

For example, a pot bet and call on a 100-chip turn with 400 behind leaves
300 in the pot and 300 behind. A pot bet and repot to 400 followed by a call
leaves 900 in the pot. The latter deals a river directly to showdown.
A turn fold ends the game immediately.

## Chance and reach

For each disjoint pair of private hands, there are exactly
`52 - 4 - 2 * hole_count` legal river cards.

| Game | Rivers for a given pair of hands |
| --- | ---: |
| PLO4 | 40 |
| PLO5 | 38 |
| PLO6 | 36 |

Up to 48 different public cards can occur across the ranges. For each river
the solver removes hands containing that card and any hand with no remaining
opponent. Each seat's action reach is copied into the new showdown order.
A given hand's counterfactual utility already includes compatible opponent
reach. The chance node adds these utilities back to the original turn rows
and divides by the number of rivers **per legal pair**, once. Normalisation
uses the original turn deal weights. Renormalising either range at every
river would change the relative probabilities of the runouts.

### Exact and sampled training

Exact enumeration accounts for every possible river. A [called all-in](flop.md#called-all-ins)
can reuse the exact win and loss counts calculated at setup. With
`--sample-rivers --seed=7`, training instead draws one public river
representative uniformly per iteration. Both players and all turn histories
use that draw. Every private hand and every action on that branch still
participate. The contribution returned to the turn is multiplied by the
inverse sampling probability. DCFR discounts a river's regrets according
to the number of visits to that river. Averaging uses the global iteration.

```sh
bazel run //poker:turn -- --game=plo6 AcKc8c7c 'AKQJ95&ts' 'QJT986&ts' \
    100 400 100 10000 max --algorithm=dcfr --sample-rivers --seed=7 \
    --interval=1000 --progress --isomorphism --stats --summary
```

Both modes evaluate EV and best responses over **all** legal rivers.
Unvisited decisions have the uniform default strategy. Sampling reduces
work per iteration but can take many more iterations to reach a given
exploitability. It allocates the full policy tables so it saves no policy
memory. Use `--target` and compare elapsed time at equal exploitability.

### Suit isomorphism

`--isomorphism` uses only suit permutations preserving the turn board and
both weighted starting ranges. These permutations group turn hands and
equivalent river cards. Within a representative river, only permutations
that also keep that river card fixed may group private hands.

On a four-club turn with symmetric ranges and all runouts possible,
nine remaining clubs plus thirteen representatives for the other suits
give 22 river subtrees. Each representative carries the number of cards it
stands for. When a turn hand group splits, the solver counts how many
members survive in each river group and averages their contributions
back into the turn group. Export restores all original suits and cards.
Cross-spot reuse in `solve_batch` currently applies to river-only solves.

## Memory layout and precision

A bet of 50 after a check-through offers the same legal responses on every
river with that pot and stack. The solver stores these instructions once in
a flat vector of [execution nodes](betting_tree.hpp). Each betting history
still has its own subtree. Siblings sit next to each other. Action `a` leads
to `first_child + a`. A chance node points to one shared betting template.

Regrets and cumulative strategies remain separate for every board and history.
Suppose a decision has two actions and the first three river boards have 10,
8 and 9 hands respectively for the acting seat. The first board occupies 20
entries in each array, the second 16 and the third 18. The third board starts
at `node.offset + 2 * (10 + 8)`. The solver computes each board's prefix
once after blocker removal and suit grouping.

Within a board, action `a` and hand `h` use `board_offset + a * hands + h`.
Each worker computes current probabilities in temporary space per depth.
With `--fp32`, a 64-byte cache line holds 16 consecutive entries of one array.
The default double precision holds eight. Evaluation and strategy export
use doubles in both cases. See the [Omaha options](omaha.md) for details.

## Parallel traversal

`--threads=N` includes the calling thread. With six turn bet sizes the
solver allows up to 13 workers, one for each opening bet by either seat
plus the check-through. The number of jobs can be larger. A small tree
may run faster on fewer threads.

[TraversalPlan](traversal_plan.hpp) estimates branch sizes by counting
nodes with one river template per history. It splits large turn decisions
into smaller subtrees, including IP's choices after OOP checks. It stops
at chance nodes so a worker always sums a given history's rivers in order.
The plan is built once and reused for both seats and for best responses.

For each pass, the caller computes reach vectors down to the split points.
Workers claim the largest remaining jobs first. Each writes a distinct
action value vector and owns the CFR updates in its subtree. Only the job
counter uses relaxed atomic ordering. The pool mutex publishes the prepared
inputs and synchronizes completion. The caller then combines child values
in the original action order and updates parents before starting the next
pass. The one-thread path keeps the normal depth-first traversal.

## Code and verification

* [betting_tree.cpp](betting_tree.cpp) builds the betting rounds and creates
  one continuation template per chance node.
* [omaha_turn.cpp](omaha_turn.cpp) builds the shared runout data, including
  showdown ranks, reach mappings and chance weights. All runouts reference
  the same immutable subset ID arrays.
* [solver.cpp](solver.cpp) assigns each history and river representative
  independent training storage. It runs the same traversal for training,
  average policy evaluation and best responses.
* [verify_turn.py](verification/verify_turn.py) independently enumerates
  private deals and legal cards, reconstructs the standard and pot-only menus and
  computes EV and best responses from the printed strategy. A best response
  chooses turn actions before the river is revealed, then may adapt to the
  public card. Each choice sums over the hidden opponent hands.

```sh
bazel test //poker:turn_test //poker:turn_verify --test_output=all
```

The [benchmark guide](benchmark/README.md#two-street-measurements) covers
CPU profiling and memory. `--stats` reports the number of legal cards,
representatives, execution tree bytes and bytes in the two training arrays.
Use [`--estimate --summary`](flop.md#estimate-memory-before-training) to count
the actual training rows after suit grouping. The default 2 GiB budget also
allows for setup, workspaces and any requested output tables.
