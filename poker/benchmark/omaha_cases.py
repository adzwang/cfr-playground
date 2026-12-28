"""Shared single-board workloads for CPU profiling and wall-clock comparisons."""

CASES = {
    "plo4": ("plo4", "AcKd8c7h2c", "rundown&ss", "AA&ds"),
    "plo5": ("plo5", "AcKd8c7h2c", "rundown&ds", "rundown&ss"),
    "plo6": ("plo6", "AcKd8c7h2c", "rundown&ss", "rundown&ts"),
    "symmetric": ("plo6", "AcKc8c7c2c", "rundown&ss", "rundown&ts"),
}


def arguments(case, iterations):
    game, board, oop, ip = CASES[case]
    return [f"--game={game}", board, oop, ip, "100", "400", "standard",
            str(iterations), "--algorithm=dcfr", "--summary"]
