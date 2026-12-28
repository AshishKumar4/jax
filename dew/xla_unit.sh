#!/usr/bin/env bash
# xla_unit.sh JAX_DIR WORK TARGET...: the named XLA unit tests at the XLA a jax checkout builds (MODULE.bazel's xla
# archive_override: its commit and its patch list, applied in order), run by XLA's own Bazel under its CPU
# configuration. The XLA tree the patches make is printed beside the commit, so a result names exactly what it ran.
# Each target's cases are counted in the summary (passed, failed, skipped) and per target, and a named target that
# ran no case fails the run.
set -euo pipefail
jax=$(cd "$1" && pwd); work=$2; shift 2
override=$(awk '/module_name = "xla"/,/^\)/' "$jax/MODULE.bazel")
base=$(grep -oE 'strip_prefix = "xla-[0-9a-f]{40}"' <<< "$override" | grep -oE '[0-9a-f]{40}')
mapfile -t patches < <(grep -oE '"//third_party:xla/[A-Za-z0-9_.-]+\.patch"' <<< "$override" |
  sed 's|"//third_party:xla/||; s|"||')
# A module the patches give XLA that is in no registry is one JAX holds: XLA takes it from the same path.
mapfile -t modules < <(awk '/^local_path_override\(/,/^\)/' "$jax/MODULE.bazel" |
  awk -F'"' -v jax="$jax" '/module_name/ { name = $2 } /path =/ { print "--override_module=" name "=" jax "/" $2 }')
mkdir -p "$work" && cd "$work"
[ -d xla ] || git clone -q --filter=blob:none --no-checkout https://github.com/openxla/xla.git xla
cd xla
git fetch -q origin "$base"
git -c advice.detachedHead=false checkout -q -f "$base"
for patch in "${patches[@]}"; do git apply -p1 "$jax/third_party/xla/$patch"; done
git add -A
echo "xla $base + ${#patches[@]} patches: tree $(git write-tree)"
python3 configure.py --backend=CPU > /dev/null
status=0
bazel test "${modules[@]}" --test_output=errors --test_summary=testcase --keep_going --jobs="${XLA_UNIT_JOBS:-4}" "$@" || status=$?
# A target that runs no case passes: an xla_test's own name is an empty test wherever none of its backends joins
# its suite (cpu never does, a GPU backend only with CUDA or ROCm configured), its cases under <name>_<backend>.
# Each named target's cases are counted from its own reports (one per shard), and one that ran none fails the run.
for target in "$@"; do
  package=${target#//}; package=${package%%:*}; name=${target##*:}
  cases=$({ find "bazel-testlogs/$package/$name" -name test.xml -exec grep -ho '<testcase ' {} + 2>/dev/null || true; } |
    wc -l)
  echo "$target: $cases cases"
  if [ "$cases" -eq 0 ]; then
    echo "$target ran no case: an xla_test runs as <name>_<backend> for a backend this configuration builds"
    status=1
  fi
done
exit "$status"
