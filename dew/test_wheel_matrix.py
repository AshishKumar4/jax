"""dew/wheel_matrix.py: what a hosted cell keeps for the next."""

import hashlib
import os
import subprocess
import time
from pathlib import Path

import pytest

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


def test_a_snapshot_keeps_of_a_giant_repository_what_the_wheels_read_or_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CUDA's library, which the wheels link through a link beside it, stays and its static twin goes; LLVM, all of which
    they may read, goes whole, its marker too, so that Bazel fetches it; and rules whose largest file only Bazel itself
    loads are no giant, and stay as they are."""
    monkeypatch.setattr(wheel_matrix, "SMALL", 10)
    monkeypatch.setattr(wheel_matrix, "LARGE", 100)
    external, aside = tmp_path / "external", tmp_path / "aside"
    for name, size in {"cuda/lib/libx.so.1": 60, "cuda/lib/libx_static.a": 90, "cuda/BUILD": 5, "llvm/bin/clang": 200,
                       "rules/shas.bzl": 50, "@cuda.marker": 5, "@llvm.marker": 5, "@rules.marker": 5}.items():
        (external / name).parent.mkdir(parents=True, exist_ok=True)
        (external / name).write_bytes(b"0" * size)
    (external / "cuda/lib/libx.so").symlink_to("libx.so.1")
    needed = wheel_matrix.readable("@@cuda//:lib/libx.so (null)\n@@llvm//bin:clang (null)\n//jaxlib:setup.py (null)\n", external)
    assert needed == {external / "cuda/lib/libx.so", external / "llvm/bin/clang"}
    wheel_matrix.trimmed(external, needed, aside)
    assert {path.relative_to(external).as_posix() for path in external.rglob("*") if path.is_file()} == {
        "cuda/lib/libx.so.1", "cuda/lib/libx.so", "cuda/BUILD", "rules/shas.bzl", "@cuda.marker", "@rules.marker"}
