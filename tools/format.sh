#!/usr/bin/env bash
# Formats every C++ file in the project. Run with: bazel run //:format
set -euo pipefail

PATH="$PATH:$HOME/.local/bin"
if ! command -v clang-format >/dev/null; then
    echo "clang-format not found. Install it with: uv tool install clang-format" >&2
    exit 1
fi

# bazel run starts elsewhere; this is the real project folder.
cd "$BUILD_WORKSPACE_DIRECTORY"

# Tracked and new files, but not ignored ones.
git ls-files -z --cached --others --exclude-standard -- '*.cpp' '*.hpp' |
    while IFS= read -r -d '' file; do
        if [[ -f $file ]]; then
            clang-format --style=file -i -- "$file"
        fi
    done
