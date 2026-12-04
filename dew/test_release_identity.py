import subprocess
from pathlib import Path

import pytest
import release_identity as proof


def test_manifest_binds_both_source_trees_and_the_entire_native_matrix(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "t")
    git("config", "user.email", "t@example.com")
    xla = "a" * 40
    Path("MODULE.bazel").write_text(f'strip_prefix = "xla-{xla}"\n')
    Path("jaxlib").mkdir()
    Path("jaxlib/provider.cc").write_text("one compiler")
    git("add", ".")
    git("commit", "-qm", "native")
    native = git("rev-parse", "HEAD")
    Path("jax").mkdir()
    Path("jax/version.py").write_text("post9")
    git("add", ".")
    git("commit", "-qm", "release metadata")
    head = git("rev-parse", "HEAD")
    version = "0.12.2.post9"
    one = "0" * 64
    builds = [
        "python\tcuda\tseconds\texit",
        *[f"3.{p} {g} 1 0" for p in [12, 13, 14] for g in [12, 13]],
    ]
    data = {
        "schema": 1,
        "version": version,
        "jax_base": native,
        "xla_base": xla,
        "native_source": native,
        "release_source": head,
        "release_tree": git("rev-parse", "HEAD^{tree}"),
        "native_tree": proof.native_tree(native),
        "toolchains": {
            a: {
                "arch": a,
                "platform": "manylinux_2_27_" + a,
                "abi": ["cp312", "cp313", "cp314"],
                "matrix": builds,
                "builder_sha256": one,
                "bazelisk_sha256": one,
                "wheels_receipt_sha256": one,
                "build_log_sha256": {"built": one},
            }
            for a in proof.ARCHES
        },
        "assets": [
            {"name": name, "size": 1, "sha256": one} for name in proof.cohort(version)
        ],
    }
    proof.validate(data, version)
    for bad in [
        {**data, "assets": data["assets"][:-1]},
        {**data, "xla_base": "1" * 40},
        {**data, "release_tree": "2" * 40},
        {**data, "toolchains": {}},
    ]:
        with pytest.raises(ValueError):
            proof.validate(bad, version)
    Path("jaxlib/provider.cc").write_text("different compiler")
    git("commit", "-qam", "changed native input")
    wrong = {
        **data,
        "release_source": git("rev-parse", "HEAD"),
        "release_tree": git("rev-parse", "HEAD^{tree}"),
    }
    with pytest.raises(ValueError):
        proof.validate(wrong, version)
