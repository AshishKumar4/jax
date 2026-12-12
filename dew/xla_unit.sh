#!/usr/bin/env bash
# xla_unit.sh JAX_DIR WORK TARGET...: the named XLA unit tests at the XLA a jax checkout builds (MODULE.bazel's xla
# archive_override: its commit and its patch list, applied in order), run by XLA's own Bazel under its CPU
# configuration. The XLA tree the patches make is printed beside the commit, so a result names exactly what it ran.
# Each target's cases are counted in the summary (passed, failed, skipped), so a target that passes by skipping
# says so.
set -euo pipefail
jax=$(cd "$1" && pwd); work=$2; shift 2
override=$(awk '/module_name = "xla"/,/^\)/' "$jax/MODULE.bazel")
base=$(grep -oE 'strip_prefix = "xla-[0-9a-f]{40}"' <<< "$override" | grep -oE '[0-9a-f]{40}')
mapfile -t patches < <(grep -oE '"//third_party:xla/[A-Za-z0-9_.-]+\.patch"' <<< "$override" |
  sed 's|"//third_party:xla/||; s|"||')
mkdir -p "$work" && cd "$work"
[ -d xla ] || git clone -q --filter=blob:none --no-checkout https://github.com/openxla/xla.git xla
cd xla
git fetch -q origin "$base"
git -c advice.detachedHead=false checkout -q -f "$base"
for patch in "${patches[@]}"; do git apply -p1 "$jax/third_party/xla/$patch"; done
git add -A
echo "xla $base + ${#patches[@]} patches: tree $(git write-tree)"
python3 configure.py --backend=CPU > /dev/null
bazel test --test_output=errors --test_summary=testcase --keep_going --jobs="${XLA_UNIT_JOBS:-4}" "$@"
