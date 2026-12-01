#!/usr/bin/env bash
# darwin_llvm_flang.sh ROOT FLANG_SHA256: LLVM 22.1.8's macOS arm64 release with the Flang
# bootstrap-darwin-flang.yml built laid over it, at ROOT/llvm22, for a Bazel build on GitHub's macOS arm64 runner to
# take as rules_ml_toolchain's darwin LLVM 22 repository (--override_repository=$REPO=ROOT/llvm22): its
# BUILD the release's own, rules_ml_toolchain's at the commit's pin, with the Fortran targets it leaves empty filled
# as its Linux LLVM 22 repositories fill theirs (flang, its modules, its runtime). The release, the Flang (from the
# fork's release toolchain-flang-22.1.8-darwin-arm64) and rules_ml_toolchain's archive are each checked by sha256.
# Needs GH_TOKEN and GITHUB_REPOSITORY (gh release download).
set -euo pipefail
ROOT=$1 FLANG_SHA256=$2
RELEASE=toolchain-flang-22.1.8-darwin-arm64
PACK=flang-22.1.8-darwin-arm64
LLVM_URL=https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.8/LLVM-22.1.8-macOS-ARM64.tar.xz
LLVM_SHA256=f260f4f7c0d430828a81ae8a3826a1d63fc0963ec2459489308cc23b1f7eab4f
# rules_ml_toolchain as the commit's MODULE.bazel pins it (archive_override).
RMT_URL=https://github.com/google-ml-infra/rules_ml_toolchain/archive/67e42f8f65bb7717ed1551b5e457af8dd8ea46ed.tar.gz
RMT_SHA256=537ec7cf1cae423ac5526719a8bb4912e805e349ca960a37f24b820ec3a164b5
RMT_PREFIX=rules_ml_toolchain-67e42f8f65bb7717ed1551b5e457af8dd8ea46ed
[[ "$FLANG_SHA256" =~ ^[0-9a-f]{64}$ ]] || { echo "darwin_llvm_flang.sh: FLANG_SHA256 is no sha256" >&2; exit 1; }
mkdir -p "$ROOT" && cd "$ROOT"
curl -sSfL --retry 3 -o llvm.tar.xz "$LLVM_URL"
echo "$LLVM_SHA256  llvm.tar.xz" | shasum -a 256 -c -
mkdir llvm22 && tar -xJf llvm.tar.xz -C llvm22 --strip-components=1 && rm llvm.tar.xz
gh release download "$RELEASE" -R "$GITHUB_REPOSITORY" -p "$PACK.tar.xz"
echo "$FLANG_SHA256  $PACK.tar.xz" | shasum -a 256 -c -
tar -xJf "$PACK.tar.xz" && cp -R "$PACK"/bin "$PACK"/include "$PACK"/lib llvm22/ && rm -rf "$PACK" "$PACK.tar.xz"
curl -sSfL --retry 3 -o rmt.tar.gz "$RMT_URL"
echo "$RMT_SHA256  rmt.tar.gz" | shasum -a 256 -c -
tar -xzf rmt.tar.gz "$RMT_PREFIX/common/config/llvm22_darwin_aarch64.BUILD"
cd llvm22
runtime=$(find lib -name libflang_rt.runtime.a | head -1)
[ -n "$runtime" ] || { echo "::error::no libflang_rt.runtime.a in $PACK"; exit 1; }
decimal=$(find lib -name libFortranDecimal.a | head -1)
echo "runtime $runtime; decimal ${decimal:-none (in the runtime)}"
# The release's BUILD to its Fortran section, which is empty there, then that section filled as the Linux
# LLVM 22 repositories fill theirs (llvm22_linux_x86_64.BUILD).
build="$ROOT/$RMT_PREFIX/common/config/llvm22_darwin_aarch64.BUILD"
line=$(grep -n "^# Fortran (not bundled" "$build" | cut -d: -f1)
[ -n "$line" ] || { echo "::error::no Fortran section in $build"; exit 1; }
{ head -n $((line - 1)) "$build"
  cat <<EOF
# Fortran: the attached $PACK ($FLANG_SHA256), laid over the release by darwin_llvm_flang.sh.

filegroup(
    name = "flang",
    srcs = glob(["bin/flang", "bin/flang-*"]),
    visibility = ["//visibility:public"],
)

cc_toolchain_import(
    name = "flang_incs",
    hdrs = glob(["include/flang/**"]),
    includes = ["include/flang"],
    visibility = ["//visibility:public"],
)

cc_toolchain_import(
    name = "libfortran_runtime",
    static_library = "$runtime",
    visibility = ["//visibility:private"],
)
EOF
  if [ -n "$decimal" ]; then cat <<EOF

cc_toolchain_import(
    name = "libfortran_decimal",
    static_library = "$decimal",
    visibility = ["//visibility:private"],
)
EOF
  fi
  cat <<EOF

cc_toolchain_import(
    name = "fortran_libs",
    deps = [":libfortran_runtime"$( [ -n "$decimal" ] && echo ', ":libfortran_decimal"')],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "fortran_main",
    srcs = [],
    visibility = ["//visibility:public"],
)
EOF
} > BUILD.bazel
touch REPO.bazel
tail -n 45 BUILD.bazel
bin/flang --version | head -1
