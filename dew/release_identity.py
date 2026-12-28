"""What a plugin release holds, read from the release itself.

Its tag names the commit its wheels were built from (release_commit.sh attaches none to a release naming another),
each builder attaches its machine's list of their digests (wheels-<machine>-*.sha256), and GitHub states the digest
of every file it serves. Nothing else describes a release, so nothing else can fall behind one.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wheel_matrix import matrix

FORK = "AshishKumar4/jax"
MACHINES = ("x86_64", "aarch64")
PYTHONS = ("3.12", "3.13", "3.14")
CUDAS = ("12", "13")
RECEIPT = re.compile(r"wheels-.+\.sha256")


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


def wheels(version: str) -> set[str]:
    """Every wheel a release ships: jax's own, and each machine's whole native matrix."""
    cells = matrix(list(PYTHONS), list(CUDAS))
    return {f"jax-{version}-py3-none-any.whl"} | {
        name for machine in MACHINES for cell in cells for name in cell.filenames(version, machine)}


def fetched(url: str) -> bytes:
    headers = {"User-Agent": "jax-release-provenance"}
    if url.startswith("https://api.github.com/") and (token := os.environ.get("GH_TOKEN")):
        headers["Authorization"] = "Bearer " + token
    with urlopen(Request(url, headers=headers), timeout=60) as reply:
        return reply.read()


def complete(version: str) -> bool:
    """Whether plugin-VERSION, as GitHub states it now, is `whole`."""
    try:
        release = json.loads(fetched(f"https://api.github.com/repos/{FORK}/releases/tags/plugin-{version}"))
    except HTTPError as answered:
        if answered.code == 404:
            return False
        raise
    return whole(version, release)


def whole(version: str, release: dict) -> bool:
    """Whether RELEASE, as GitHub stated plugin-VERSION, serves every wheel of a release and its core metadata, each
    wheel named by its builder's receipt. A file served with other bytes than its receipt names is an error, never an incomplete release."""
    served = {asset["name"]: asset for asset in release["assets"] if asset["state"] == "uploaded"}
    built = {}
    for name, asset in served.items():
        if RECEIPT.fullmatch(name):
            rows = fetched(asset["browser_download_url"]).decode().splitlines()
            built.update((file, digest) for digest, file in map(str.split, rows))
    for name, digest in built.items():
        if name in served and served[name]["digest"] != "sha256:" + digest:
            raise ValueError(f"plugin-{version} serves another {name} than its builder's receipt names")
    names = wheels(version)
    return names <= built.keys() and names | {f"{name}.metadata" for name in names} <= served.keys()
