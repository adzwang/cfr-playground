#!/usr/bin/env python3
"""Time exact Omaha equity generation on a reproducible batch of weighted flop ranges."""

import argparse
import csv
import io
import random
import statistics
import subprocess
import time
from pathlib import Path


def games(count, width, cards):
    rng = random.Random(871)
    deck = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]
    for index in range(count):
        rng.shuffle(deck)
        flop = "".join(deck[:3])
        ranges = []
        # Start with one disjoint deal so narrow random ranges are always legal.
        for start in (3, 3 + cards):
            hands = {"".join(sorted(deck[start:start + cards])): 1}
            while len(hands) < width:
                hand = "".join(sorted(rng.sample(deck[3:], cards)))
                hands[hand] = rng.choice([.25, .5, .75, 1])
            ranges.append(",".join(f"{h}:{w}" for h, w in hands.items()))
        yield f"{index} {flop} 100 100 1 {ranges[0]} {ranges[1]}\n"


def verify(data, count):
    totals = [[0., 0., 0.] for _ in range(count)]
    for row in csv.DictReader(io.StringIO(data.decode())):
        mass, equity = float(row["mass"]), float(row["eq"])
        game = totals[int(row["game"])]
        game[int(row["seat"])] += mass
        game[2] += mass * equity

    for i, game in enumerate(totals):
        if any(not abs(value - 1) < 1e-10 for value in game):
            raise ValueError(f"Incorrect seat masses or pot shares in game {i}: {game}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("bazel-bin/poker/equity"))
    parser.add_argument("--cards", type=int, choices=[4, 5, 6], default=6)
    parser.add_argument("--games", type=int, default=272)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.games, args.repeat) < 1 or not 1 <= args.width <= 1024:
        parser.error("Use at least one game and repeat, and 1 to 1024 hands per seat")

    inputs = "".join(games(args.games, args.width, args.cards)).encode()
    command = [args.binary.resolve(), f"--game=plo{args.cards}", f"--threads={args.threads}"]
    times = []
    for trial in range(args.repeat):
        start = time.perf_counter()
        result = subprocess.check_output(command, input=inputs)
        times.append((time.perf_counter() - start) * 1000)
        if trial == 0:
            verify(result, args.games)
            reference = result
        elif result != reference:
            raise ValueError("Output changed between runs")

    print(f"PLO{args.cards} | {args.games} flops | {args.width} hands per seat | "
          f"{args.threads} threads | median {statistics.median(times):.2f} ms")


if __name__ == "__main__":
    main()
