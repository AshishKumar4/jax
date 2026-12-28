"""dew/wheel_matrix.py: what a hosted cell keeps for the next."""

import hashlib
import os
import time
from pathlib import Path

import wheel_matrix


def test_a_snapshot_keeps_the_outputs_its_build_stands_on_and_the_results_that_name_them(tmp_path: Path):
    """Of Bazel's disk cache a cell keeps the blobs its finished build's record names, as Bazel writes a digest there,
    those written or read since it began, as an action run here leaves its own, and the results whose every blob it
    keeps: one naming a blob no longer there would be taken for an action already done. A record that names no
    blob, as a build with no snapshot to begin from leaves, tells against none: its own and any older one stay."""
    used, unused, made = "a1" * 32, "b2" * 32, "c3" * 32
    disk, record = tmp_path / "disk", tmp_path / "action_cache"
    began = time.time() - 60
    for digest in (used, unused, made):
        (disk / "cas" / digest[:2]).mkdir(parents=True)
        (disk / "cas" / digest[:2] / digest).write_bytes(b"object")
        if digest != made:
            os.utime(disk / "cas" / digest[:2] / digest, (began - 9,) * 2)
    (disk / "ac/00").mkdir(parents=True)
    empty = hashlib.sha256().hexdigest()  # which Bazel's cache never holds
    for name, named in (("whole", [used, made, empty]), ("torn", [used, unused]), ("dangling", [used, "d4" * 32])):
        (disk / "ac/00" / name).write_bytes(b"\n\x44" + b"\x12\x40".join(digest.encode() for digest in named))
    (disk / "output_base.tar").write_bytes(b"record")
    held = {path.name for path in disk.rglob("*") if path.is_file()} - {"dangling"}

    record.mkdir()
    (record / "action_cache.blaze").write_bytes(b"\x20 a path of spaces " * 9)
    wheel_matrix.pruned(disk, record, began)
    assert {path.name for path in disk.rglob("*") if path.is_file()} == held

    (record / "action_cache.blaze").write_bytes(
        b"\x20\x07 out/a.o \x20" + bytes.fromhex(used) + b"\x06 \x20" + b"\xd4" * 32 + b"\x01")
    wheel_matrix.pruned(disk, record, began)
    assert {path.name for path in disk.rglob("*") if path.is_file()} == held - {unused, "torn"}
