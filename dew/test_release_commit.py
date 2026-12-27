"""dew/release_commit.sh over a stand-in `gh` holding one release: wheels attach only to a release whose tag (read
through an annotated tag) or, for a draft, whose target names the commit they were built from; none is made."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("release_commit.sh")
BUILT, OTHER = "f" * 40, "d" * 40

GH = r"""#!/usr/bin/env python3
import hashlib, json, os, sys
from pathlib import Path
state = json.load(open(os.environ["GH_STATE"]))
args = sys.argv[1:]
release = state.get("release")
if args[:2] == ["release", "view"]:
    if release is None or args[2] != release["name"]:
        sys.exit(1)
    if "--json" in args:
        print(release["target"])
    sys.exit(0)
if args[0] == "api":
    path = args[1].split("/", 3)[3]
    if path == "releases/tags/" + release["name"]:
        for name, digest in release.get("assets", {}).items():
            print(name, digest, sep="\t")
        sys.exit(0)
    if path.startswith("git/ref/tags/"):
        tag = (release or {}).get("tag")
        if tag is None or path != "git/ref/tags/" + release["name"]:
            sys.exit(1)
        print(tag["type"], tag["sha"])
        sys.exit(0)
    if path.startswith("git/tags/"):
        print(state["annotated"][path.removeprefix("git/tags/")])
        sys.exit(0)
if args[:2] == ["release", "upload"]:
    assets = release.setdefault("assets", {})
    files = args[5:]
    assert args[2:5] == [release["name"], "-R", "owner/jax"]
    assert not set(files).intersection(assets)
    state["sent"] = files
    for name in files:
        if name != release.get("lost"):
            assets[name] = "sha256:" + hashlib.sha256(Path(name).read_bytes()).hexdigest()
    Path(os.environ["GH_STATE"]).write_text(json.dumps(state))
    sys.exit(int("lost" in release or release.get("race", False)))
sys.exit(2)
"""


def checked(tmp_path, release, annotated=None, *, files=()):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(GH)
    (bin_dir / "gh").chmod(0o755)
    (tmp_path / "state.json").write_text(json.dumps({"release": release, "annotated": annotated or {}}))
    environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "GH_STATE": str(tmp_path / "state.json"),
                   "RELEASE": "plugin-1.0.post1", "COMMIT": BUILT, "GITHUB_REPOSITORY": "owner/jax"}
    return subprocess.run(["bash", str(SCRIPT), *files], cwd=tmp_path, env=environment,
                          capture_output=True, text=True, check=False)


@pytest.mark.parametrize("tag, target, annotated", [
    ({"type": "commit", "sha": BUILT}, "dew", None),
    ({"type": "tag", "sha": "a" * 40}, "dew", {"a" * 40: BUILT}),
    (None, BUILT, None),
])
def test_wheels_attach_to_a_release_naming_their_commit(tmp_path, tag, target, annotated):
    done = checked(tmp_path, {"name": "plugin-1.0.post1", "tag": tag, "target": target}, annotated)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("release", [
    None,
    {"name": "plugin-1.0.post1", "tag": {"type": "commit", "sha": OTHER}, "target": BUILT},
    {"name": "plugin-1.0.post1", "tag": None, "target": "dew"},
])
def test_a_missing_or_wrongly_made_release_is_refused(tmp_path, release):
    (tmp_path / "one.whl").write_bytes(b"wheel")
    done = checked(tmp_path, release, files=["one.whl"])
    assert done.returncode != 0 and "sent" not in json.loads((tmp_path / "state.json").read_text())


@pytest.mark.parametrize("event", ["batch", "race", "lost", "conflict"])
def test_the_published_set_must_match_every_local_asset_without_replacing_existing_names(tmp_path, event):
    files = ["one.whl", "one.whl.metadata", "two.whl", "two.whl.metadata"]
    for name in files:
        (tmp_path / name).write_text(name)
    prior = b"old" if event == "conflict" else b"one.whl"
    release = {"name": "plugin-1.0.post1", "tag": {"type": "commit", "sha": BUILT},
               "assets": {"one.whl": "sha256:" + hashlib.sha256(prior).hexdigest()}, "race": event == "race"}
    if event == "lost":
        release["lost"] = "two.whl"
    done = checked(tmp_path, release, files=files)
    state = json.loads((tmp_path / "state.json").read_text())
    assert (done.returncode == 0) == (event in ("batch", "race")), done.stderr
    assert set(state.get("sent", [])) == (set() if event == "conflict" else set(files[1:]))
