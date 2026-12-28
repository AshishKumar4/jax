"""dew/wheel_matrix.py: what a hosted cell keeps for the next."""

import hashlib
import os
import subprocess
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

    def result(name: str, *named: str) -> None:
        (disk / "ac/00" / name).write_bytes(b"\n\x44" + b"\x12\x40".join(digest.encode() for digest in named))

    result("whole", used, made, hashlib.sha256().hexdigest())  # an empty output, whose blob Bazel's cache never holds
    result("torn", used, unused)
    (disk / "output_base.tar").write_bytes(b"record")
    held = {path.name for path in disk.rglob("*") if path.is_file()}

    record.mkdir()
    (record / "action_cache.blaze").write_bytes(b"\x20 a path of spaces " * 9)
    wheel_matrix.pruned(disk, record, began)
    assert {path.name for path in disk.rglob("*") if path.is_file()} == held

    absent = "d4" * 32
    result("dangling", used, absent)
    (record / "action_cache.blaze").write_bytes(
        b"\x20\x07 out/a.o \x20" + bytes.fromhex(used) + b"\x06 \x20" + bytes.fromhex(absent) + b"\x01")
    wheel_matrix.pruned(disk, record, began)
    assert {path.name for path in disk.rglob("*") if path.is_file()} == held - {unused, "torn"}


def test_a_record_restores_the_directory_of_an_output_it_leaves_to_the_disk_cache(tmp_path: Path):
    """A header made into a directory of its own, and the link a target's virtual includes hold to it: the next cell
    has the link and the directory it leads into, the action cache whole, and the header from the disk cache alone."""
    base, restored = tmp_path / "base", tmp_path / "restored"
    header = Path("execroot/_main/bazel-out/k8-opt/bin/lib/IR/IROptions.inc")
    link = Path("execroot/_main/bazel-out/k8-opt/bin/_virtual_includes/IROptionsTableGen/IROptions.inc")
    entries = Path("action_cache/action_cache_v21.blaze")
    for path in header, link, entries:
        (base / path).parent.mkdir(parents=True)
    (base / header).write_text("generated")
    (base / link).symlink_to(base / header)
    (base / entries).write_bytes(b"entries")
    wheel_matrix.recorded(base, tmp_path / "output_base.tar")
    restored.mkdir()
    subprocess.run(["tar", "-xf", tmp_path / "output_base.tar", "-C", restored], check=True)
    assert (restored / header.parent).is_dir() and not (restored / header).exists()
    assert (restored / link).readlink() == base / header
    assert (restored / entries).read_bytes() == b"entries"
