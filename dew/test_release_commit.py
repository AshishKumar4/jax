"""dew/release_commit.sh over a stand-in `gh` holding one release: wheels attach only to a release whose tag (read
through an annotated tag) or, for a draft, whose target names the commit they were built from; none is made."""

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("release_commit.sh")
BUILT, OTHER = "f" * 40, "d" * 40

GH = """#!/usr/bin/env python3
import json, os, sys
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
    if path.startswith("git/ref/tags/"):
        tag = (release or {}).get("tag")
        if tag is None or path != "git/ref/tags/" + release["name"]:
            sys.exit(1)
        print(tag["type"], tag["sha"])
        sys.exit(0)
    if path.startswith("git/tags/"):
        print(state["annotated"][path.removeprefix("git/tags/")])
        sys.exit(0)
sys.exit(2)
"""


def checked(tmp_path, release, annotated=None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(GH)
    (bin_dir / "gh").chmod(0o755)
    (tmp_path / "state.json").write_text(json.dumps({"release": release, "annotated": annotated or {}}))
    environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "GH_STATE": str(tmp_path / "state.json"),
                   "RELEASE": "plugin-1.0.post1", "COMMIT": BUILT, "GITHUB_REPOSITORY": "owner/jax"}
    return subprocess.run(["bash", str(SCRIPT)], env=environment, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("tag, target, annotated", [
    ({"type": "commit", "sha": BUILT}, "dew", None),
    ({"type": "tag", "sha": "a" * 40}, "dew", {"a" * 40: BUILT}),
    (None, BUILT, None),
])
def test_wheels_attach_to_a_release_naming_their_commit(tmp_path, tag, target, annotated):
    done = checked(tmp_path, {"name": "plugin-1.0.post1", "tag": tag, "target": target}, annotated)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("release, said", [
    (None, "no plugin-1.0.post1"),
    ({"name": "plugin-1.0.post1", "tag": {"type": "commit", "sha": OTHER}, "target": BUILT}, OTHER),
    ({"name": "plugin-1.0.post1", "tag": None, "target": "dew"}, "names dew"),
])
def test_a_missing_or_wrongly_made_release_is_refused(tmp_path, release, said):
    done = checked(tmp_path, release)
    assert done.returncode != 0 and said in done.stdout
