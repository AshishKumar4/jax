#!/usr/bin/env bash
# The actions of Bazel's disk cache in ./disk, and whether a record of an output base is beside them: each file's path and
# size, NUL after each and in byte order, for two such lists to be compared.
set -euo pipefail
{
  if [ -f disk/output_base.tar ]; then printf 'disk/output_base.tar\0'; fi
  find disk/ac disk/cas -type f -printf '%p:%s\0'
} | LC_ALL=C sort -z
