#!/usr/bin/env bash
# Build both packages at one release version, ready for PyPI.
#
#   scripts/build_release.sh <version> <out-dir>
#
# The version comes from the release tag, not from pyproject.toml. It is written into a throwaway
# copy of HEAD, so the checkout stays clean. spctr requires the sr2 built beside it, so an install
# never mixes two releases. The wheels are then installed outside the workspace and started once.
set -euo pipefail

version="${1:?usage: build_release.sh <version> <out-dir>}"
out="${2:?usage: build_release.sh <version> <out-dir>}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "not a release version: $version" >&2; exit 1; }
mkdir -p "$out"
out="$(cd "$out" && pwd)"
cd "$(dirname "$0")/.."

tree="$(mktemp -d)"
trap 'rm -rf "$tree"' EXIT
git archive HEAD | tar -x -C "$tree"

set_line() { # <file> <exact line> <replacement>
  [ "$(grep -cxF -- "$2" "$1")" = 1 ] || { echo "$1: expected one line: $2" >&2; exit 1; }
  awk -v old="$2" -v new="$3" '$0 == old { $0 = new } { print }' "$1" > "$1.new"
  mv "$1.new" "$1"
}
for package in sr2 spctr; do
  file="$tree/packages/$package/pyproject.toml"
  set_line "$file" "$(grep -m1 '^version = ' "$file")" "version = \"$version\""
done
set_line "$tree/packages/spctr/pyproject.toml" '    "sr2",' "    \"sr2==$version\","

for package in sr2 spctr; do
  uv build --quiet --package "$package" --out-dir "$out" "$tree"
done

cd "$tree"
uv run --quiet --no-project --isolated \
  --with "$out/sr2-$version-py3-none-any.whl" --with "$out/spctr-$version-py3-none-any.whl" \
  sh -c 'cd / && spctr --help' > /dev/null
echo "built and started spctr $version"
