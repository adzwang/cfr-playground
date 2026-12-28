"""Compiler flags shared by every C++ target in the project."""

# -O3 for optimised builds only, so `-c dbg` stays unoptimised.
COPTS = select({
    "//tools:opt_mode": ["-O3"],
    "//conditions:default": [],
})
