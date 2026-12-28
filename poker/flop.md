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

Flop training and evaluation enumerate every legal runout. The
`--sample-rivers` option only applies to solves starting on the turn.
Start with `--summary` to avoid exporting every table. Without it, histories include both physical cards,
for example `root/check/check/turn-2d/check/check/river-3h`.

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
bazel test //poker:flop_test //poker:turn_verify --test_output=all
```

[GoogleTest](flop_test.cpp) checks card counts, betting, a known payoff,
memory limits and suit grouping. The [Python verifier](verification/verify_turn.py)
replays exported strategies against all legal private deals and ordered public
cards on small fixtures. It computes EV and both best responses independently.
See the [benchmark guide](benchmark/README.md#flop-and-turn-memory) for timings.
