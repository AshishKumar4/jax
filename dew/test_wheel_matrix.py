"""dew/wheel_matrix.py: what a hosted cell keeps for the next."""

from pathlib import Path

import wheel_matrix


def test_a_snapshot_keeps_the_outputs_its_build_stands_on_and_the_results_that_name_them(tmp_path: Path):
    """Of Bazel's disk cache a cell keeps the blobs its finished build's record names, and the results whose every blob
    it keeps: one naming a blob no longer there would be taken for an action already done."""
    used, unused = "a" * 64, "b" * 64
    for digest in (used, unused):
        (tmp_path / "cas" / digest[:2]).mkdir(parents=True)
        (tmp_path / "cas" / digest[:2] / digest).write_bytes(b"object")
    (tmp_path / "ac/00").mkdir(parents=True)
    for name, named in (("whole", [used]), ("torn", [used, unused])):
        (tmp_path / "ac/00" / name).write_bytes(b"\n\x44" + b"\x12\x40".join(digest.encode() for digest in named))
    (tmp_path / "output_base.tar").write_bytes(b"record")

    wheel_matrix.pruned(tmp_path, {used})
    assert {path.name for path in tmp_path.rglob("*") if path.is_file()} == {used, "whole", "output_base.tar"}
