"""dew/wheel_matrix.py: what a hosted cell keeps for the next."""

from pathlib import Path

import pytest

import wheel_matrix


def test_a_snapshot_keeps_the_outputs_its_build_stands_on_and_the_results_that_name_them(tmp_path: Path):
    """Of Bazel's disk cache a cell keeps the blobs its finished build's record names, as Bazel writes a digest there,
    and the results whose every blob it keeps: one naming a blob no longer there would be taken for an action already
    done. A record that names none was not read, and nothing goes."""
    used, unused, disk, record = "a1" * 32, "b2" * 32, tmp_path / "disk", tmp_path / "action_cache"
    for digest in (used, unused):
        (disk / "cas" / digest[:2]).mkdir(parents=True)
        (disk / "cas" / digest[:2] / digest).write_bytes(b"object")
    (disk / "ac/00").mkdir(parents=True)
    for name, named in (("whole", [used]), ("torn", [used, unused])):
        (disk / "ac/00" / name).write_bytes(b"\n\x44" + b"\x12\x40".join(digest.encode() for digest in named))
    (disk / "output_base.tar").write_bytes(b"record")
    held = {path.name for path in disk.rglob("*") if path.is_file()}

    record.mkdir()
    (record / "action_cache.blaze").write_bytes(b"\x20 a path of spaces " * 9)
    with pytest.raises(ValueError, match="names none"):
        wheel_matrix.pruned(disk, record)
    assert {path.name for path in disk.rglob("*") if path.is_file()} == held

    (record / "action_cache.blaze").write_bytes(b"\x20\x07 out/a.o \x20" + bytes.fromhex(used) + b"\x06\x01")
    wheel_matrix.pruned(disk, record)
    assert {path.name for path in disk.rglob("*") if path.is_file()} == held - {unused, "torn"}
