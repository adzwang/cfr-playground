# Solving heads-up Omaha from the turn

Use a four-card board with `--game=plo4`, `--game=plo5` or `--game=plo6`.
The turn and every river continuation train in a single CFR game. Both players
start with the supplied [weighted ranges](omaha.md#build-a-range).

## First solve

```sh
bazel run //poker:turn -- --game=plo4 AcKc8c7c 'AKQJ&ds' 'QJT9&ds' \
    100 400 100 1000 max --algorithm=dcfr --isomorphism \
    --target=0.001 --interval=50 --stats --summary
```

The positional numbers specify a pot of 100 chips, 400 behind, an opening
bet of 100 chips and at most 1,000 iterations. `max` restricts raises to
the maximum legal amount. This example checks for exploitability at or
below 0.1 chips every 50 iterations. The target applies to this bet menu.

`//poker:turn` is a Bazel alias for `//poker:river`. The shared executable
uses the board length to select the street. C++ callers use the same
`river::solve(spot, config)` entry point. NLH remains river-only.

Omit `--summary` to export all decision tables. Each history includes
the actual river card. For example, `root/bet-100/call/river-Td` is OOP's
first decision on the ten of diamonds after a turn bet and call.
Output tables omit hands that cannot participate in a legal joint deal.

## Betting and stacks

The initial bet menu takes absolute chips or `standard`. Following a call,
the new pot is the old pot plus twice the matched contribution. Subtract
that contribution from each stack and reset the round's commitments.
A check-through keeps the pot and stacks unchanged. OOP acts first again.

| Option | River opening sizes |
| --- | --- |
| `--river-bets=pot` | Default. Pot or the remaining stack, whichever is smaller |
| `--river-bets=50,100` | Half and full pot, rounded to whole chips |
| `--river-bets=standard` | The standard Omaha fractions, recalculated for the river pot |

In C++, `Spot::river_bet_percent` defaults to `{100}`. An empty list selects
the standard sizes. The same IP raise menu applies on both streets.
The standard pot limit, stack cap and near-jam merge still apply.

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

Exact enumeration visits every possible river on every pass. With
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

## Code and verification

* [betting_tree.cpp](betting_tree.cpp) builds the betting rounds and creates
  one continuation template per chance node.
* [omaha_turn.cpp](omaha_turn.cpp) builds the shared runout data, including
  showdown ranks, reach mappings and chance weights. All runouts reference
  the same immutable subset ID arrays.
* [solver.cpp](solver.cpp) assigns each history and river representative
  independent training storage. It runs the same traversal for training,
  average policy evaluation and best responses. Workers split root actions.
* [verify_turn.py](verification/verify_turn.py) independently enumerates
  private deals and legal cards, reconstructs the pot-sized action menu and
  computes EV and best responses from the printed strategy. A best response
  chooses turn actions before the river is revealed, then may adapt to the
  public card. Each choice sums over the hidden opponent hands.

```sh
bazel test //poker:turn_test //poker:turn_verify --test_output=all
```

The [benchmark guide](benchmark/README.md#two-street-measurements) covers
CPU profiling and memory. `--stats` reports the number of legal cards,
representatives and bytes in the three training arrays. The default 2 GiB
memory check is a conservative sizing estimate based on up to 48 runouts
before symmetry reduction. It can reject a spot that would fit after grouping.
Start with narrow ranges and small menus. `--summary` avoids output tables.
