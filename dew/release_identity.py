"""Release identity is a checked build receipt, not a conclusion drawn from a tag name."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen


GIT_ID = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
FORK = "AshishKumar4/jax"
PYTHONS = ("312", "313", "314")
ARCHES = ("x86_64", "aarch64")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def native_tree(rev: str) -> str:
    """Digest the build input names, modes and Git blob hashes, excluding only
    known pure-Python sources. Native build scripts under jax/tools/ still count."""
    paths = subprocess.check_output(["git", "ls-tree", "-rz", "--full-tree", rev])
    out = hashlib.sha256()
    for row in paths.split(b"\0"):
        if not row:
            continue
        _, path = row.split(b"\t", 1)
        if (
            path.startswith((b"tests/", b"docs/"))
            or path == b".pre-commit-config.yaml"
            or (
                path.startswith(b"jax/")
                and path.endswith(b".py")
                and not path.startswith(b"jax/tools/")
            )
        ):
            continue
        out.update(row + b"\0")
    return out.hexdigest()


def cohort(version: str) -> set[str]:
    files = {f"jax-{version}-py3-none-any.whl"}
    for arch in ARCHES:
        platform = f"manylinux_2_27_{arch}"
        files.add(f"debug-{arch}.tar.gz")
        for py in PYTHONS:
            files.add(f"jaxlib-{version}-cp{py}-cp{py}-{platform}.whl")
            for cuda in ("12", "13"):
                files.add(
                    f"jax_cuda{cuda}_plugin-{version}-cp{py}-cp{py}-{platform}.whl"
                )
        for cuda in ("12", "13"):
            files.add(f"jax_cuda{cuda}_pjrt-{version}-py3-none-{platform}.whl")
    return files


def validate(data: dict, version: str) -> None:
    if data["schema"] != 1 or data["version"] != version:
        raise ValueError("wrong release manifest identity")
    for name in (
        "jax_base",
        "xla_base",
        "release_source",
        "release_tree",
        "native_source",
    ):
        if not GIT_ID.fullmatch(data[name]):
            raise ValueError(f"invalid {name}")
    if not DIGEST.fullmatch(data["native_tree"]):
        raise ValueError("invalid native tree digest")
    if set(data["toolchains"]) != set(ARCHES) or any(
        not info for info in data["toolchains"].values()
    ):
        raise ValueError("missing native toolchain receipts")
    for arch, info in data["toolchains"].items():
        if (
            info["arch"] != arch
            or info["platform"] != "manylinux_2_27_" + arch
            or set(info["abi"]) != {"cp" + p for p in PYTHONS}
        ):
            raise ValueError("unverified native ABI cohort")
        required = (
            info["builder_sha256"],
            info["bazelisk_sha256"],
            info["wheels_receipt_sha256"],
            *info["build_log_sha256"].values(),
        )
        if (
            not all(DIGEST.fullmatch(h) for h in required)
            or not info["build_log_sha256"]
        ):
            raise ValueError("unverified native builder identity")
        matrix = info["matrix"]
        builds = [line.split() for line in matrix[1:]]
        if (
            matrix[0].split() != ["python", "cuda", "seconds", "exit"]
            or len(builds) != 6
            or {(p, g, e) for p, g, s, e in builds}
            != {(p, g, "0") for p in ("3.12", "3.13", "3.14") for g in ("12", "13")}
        ):
            raise ValueError(
                "native build receipt does not cover every required architecture"
            )
    assets = {a["name"]: a for a in data["assets"]}
    if len(assets) != len(data["assets"]) or not cohort(version) <= assets.keys():
        raise ValueError("incomplete or duplicate release assets")
    for name, item in assets.items():
        if (
            Path(name).name != name
            or not DIGEST.fullmatch(item["sha256"])
            or item["size"] <= 0
        ):
            raise ValueError(f"invalid asset receipt: {name}")
    if git("rev-parse", data["release_source"] + "^{tree}") != data["release_tree"]:
        raise ValueError("versioned source tree does not match its receipt")
    if any(
        native_tree(rev) != data["native_tree"]
        for rev in (data["release_source"], data["native_source"])
    ):
        raise ValueError("native build inputs disagree with release tree")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", data["jax_base"], data["native_source"]],
        check=True,
    )
    module = git("show", data["native_source"] + ":MODULE.bazel")
    if not re.search(
        r'(?m)^\s*strip_prefix\s*=\s*"xla-' + data["xla_base"] + r'"', module
    ):
        raise ValueError("recorded XLA base is not the source pin")


def load(version: str) -> dict | None:
    name = f"release-manifest-{version}.json"
    url = f"https://github.com/{FORK}/releases/download/plugin-{version}/{name}"
    try:
        with urlopen(
            Request(url, headers={"User-Agent": "jax-release-provenance/1"}), timeout=30
        ) as stream:
            data = json.load(stream)
    except HTTPError as err:
        if err.code == 404:
            return None
        raise
    # Both release and native tag identities must agree, and every published
    # asset named in the receipt must still have its exact immutable digest.
    api = "https://api.github.com/repos/" + FORK
    headers = {
        "User-Agent": "jax-release-provenance/1",
        "Accept": "application/vnd.github+json",
    }
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + token

    def get(path):
        with urlopen(Request(api + path, headers=headers), timeout=30) as reply:
            return json.load(reply)

    for tag, expected in [
        ("plugin-" + version, data["native_source"]),
        ("jax-" + version, data["release_source"]),
    ]:
        ref = get("/git/ref/tags/" + tag)["object"]
        if ref["type"] == "tag":
            ref = get("/git/tags/" + ref["sha"])["object"]
        if ref["type"] != "commit" or ref["sha"] != expected:
            raise ValueError("release tag differs from verified source: " + tag)
    release = get("/releases/tags/plugin-" + version)
    remote = {a["name"]: (a["size"], a.get("digest")) for a in release["assets"]}
    if any(
        remote.get(a["name"]) != (a["size"], "sha256:" + a["sha256"])
        for a in data["assets"]
    ):
        raise ValueError(
            "published release asset differs from its checked build receipt"
        )
    # Published source ids are fetched explicitly: a plugin tag is the lookup key, never provenance.
    for field in ("native_source", "release_source", "jax_base"):
        if not GIT_ID.fullmatch(data[field]):
            raise ValueError(f"invalid {field}")
        subprocess.run(
            ["git", "fetch", "-q", "--no-tags", "origin", data[field]], check=True
        )
    validate(data, version)
    return data
