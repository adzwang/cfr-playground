#!/usr/bin/env python3
"""Profile a single-thread PLO solve with GNU gprof on 64-bit Linux."""

from cpu_profile import main
from omaha_cases import CASES, arguments

if __name__ == "__main__":
    main(CASES, arguments)
