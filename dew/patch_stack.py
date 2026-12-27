"""Dew's patch stack on JAX: the fixes Dew carries in this fork until a JAX release has them, moved from one
release to the next.

    python dew/patch_stack.py next              # "OLD NEW": the newest carried release and a newer one
    python dew/patch_stack.py rebase OLD NEW    # in a clone holding jax-vOLD, jax-vNEW and the OLD branch
    python dew/patch_stack.py tests RELEASE     # the stack's own test files, in a clone holding jax-vRELEASE
    python dew/patch_stack.py plugins VERSION   # the plugin release the stack at VERSION ships beside its jax
    python dew/patch_stack.py released RELEASE  # whether upstream has released RELEASE

`next` reads the releases upstream has tagged (jax-vX.Y.Z) and the stacks this fork carries
(release/X.Y.Z.postN) and prints the newest stack's release and the newest release, where that release has no
stack yet; nothing where it has.

`rebase` carries what OLD's newest stack changes over the upstream commit it is built on, the change as a whole,
onto jax-vNEW: one three-way merge, so what a post release undid of an earlier one is not carried, nor what
jax-vNEW holds itself. (Replayed commit by commit, a family at a time, the stack conflicted with its own past:
2026-12-27, a commit that needed another family's before it.) It is one commit on jax-vNEW, made through the
clone's own pre-commit hook, as release/NEW.post1, so the build sorts after the release it patches and satisfies
`jax>=NEW`; it names the stack it was taken from, whose branch keeps its history. Its version.py is jax-vNEW's
with the stack's lines in place of its `_release_version` line, OLD in them NEW.

It exits 0 with the branch made; 2 where the change does not merge, after printing the conflicts and leaving no
branch; 3 where jax-vNEW holds all of it, so the fork has nothing left to carry for NEW.

`tests` prints the test files the stack checked out adds or changes over jax-vRELEASE: each fix's own
regressions, which the workflow runs, with the API they change, before it pushes or publishes a stack.

`plugins` prints the plugin release (plugin-X, its CUDA and PJRT plugins) the stack checked out ships beside its
jax: its own where the fork has one, else an earlier post release's built from the same native code; nothing
where neither is, and its plugins are to be built (dew/build_plugin.sh).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import release_identity

VERSION = Path("jax/version.py")
RELEASE = re.compile(r'^_release_version: str \| None = "[^"]*"$', re.MULTILINE)
UPSTREAM = "https://github.com/jax-ml/jax.git"
FORK = "https://github.com/AshishKumar4/jax.git"
TAG = re.compile(r"refs/tags/jax-v(\d+(?:\.\d+){2,3})$")
STACK = re.compile(r"refs/heads/release/(\d+(?:\.\d+){2,3})\.post\d+$")
PLUGINS = re.compile(r"refs/tags/plugin-(\d+(?:\.\d+){2,3})\.post(\d+)$")


def git(*args: str, check: bool = True) -> str:
    return subprocess.run(["git", *args], check=check, capture_output=True, text=True).stdout


def branch(version: str) -> str:
    branches = git(
        "for-each-ref",
        "--format=%(refname:short)",
        "refs/heads/release/" + version + ".post*",
    ).splitlines()
    valid = [
        b
        for b in branches
        if re.fullmatch(r"release/" + re.escape(version) + r"\.post[0-9]+", b)
    ]
    if not valid:
        raise ValueError("no published fork release for " + version)
    return max(valid,key=lambda b:int(b.rsplit('.post',1)[1]))


def tests(release: str) -> list[str]:
    """The test files HEAD adds or changes over jax-vRELEASE: the stack's fixes' own regressions."""
    return git("diff", "--name-only", "--diff-filter=d", f"jax-v{release}", "HEAD", "--", "tests/*_test.py").split()


def plugins(version: str) -> str:
    """The newest complete plugin release, VERSION's or an earlier post's, built from HEAD's native inputs."""
    release, _, post = version.rpartition(".post")
    if not post.isdigit():
        raise ValueError(f"not a post release: {version}")
    tags = git("ls-remote", "origin", "refs/tags/plugin-*").split()[1::2]
    versions = {
        int(m[2]): m[1] + ".post" + m[2]
        for tag in tags
        if (m := PLUGINS.fullmatch(tag)) is not None
        and m[1] == release
        and int(m[2]) <= int(post)
    }
    current = release_identity.native_tree("HEAD")
    for n in sorted(versions, reverse=True):
        tag = "plugin-" + versions[n]
        git("fetch", "-q", "--no-tags", "origin", f"refs/tags/{tag}")
        if release_identity.native_tree("FETCH_HEAD") == current and release_identity.complete(versions[n]):
            return tag
    return ""


def versioned(old: str, new: str, commit: str, post: int, upstream: str = "") -> str:
    """`upstream`'s version.py (jax-vNEW where none is named) with `commit`'s own lines in place of its
    `_release_version` line: the lines the commit's branch adds to jax-vOLD's (a comment and the version), OLD
    in them NEW, the version NEW.post`post`."""
    added = [line[1:] for line in git("diff", "-U0", old, commit, "--", str(VERSION)).splitlines()
             if line.startswith("+") and not line.startswith("+++")]
    lines = "\n".join(added)
    lines = RELEASE.sub(f'_release_version: str | None = "{new}.post{post}"', lines)
    upstream = upstream or f"jax-v{new}"
    pristine = git("show", f"{upstream}:{VERSION}")
    if pristine.count("\n_release_version: str | None = None\n") != 1:
        raise SystemExit(f"{upstream}'s version.py holds no unset _release_version line to set")
    return pristine.replace("\n_release_version: str | None = None\n", f"\n{lines}\n")


def rebase(old: str, new: str, base_commit: str = "") -> int:
    """The stack of `old`'s newest release carried onto jax-vNEW, or onto upstream commit `base_commit` where
    upstream has tagged no release of it (`new` the version it carries, `old` itself for a rebase of the same
    version), as release/NEW.postN, N one past `old`'s newest where NEW is OLD, else 1."""
    released = branch(old)
    upstream = base_commit or f"jax-v{new}"
    post = int(released.rsplit(".post", 1)[1]) + 1 if new == old else 1
    # The stack begins where its line leaves upstream's: at the nearest commit upstream's main or a release's tag
    # holds. Main alone would count the commits upstream itself put on a release's branch.
    git("fetch", "-q", "--no-tags", UPSTREAM, "+refs/heads/main:refs/upstream/main",
        "+refs/tags/jax-v*:refs/upstream/jax-v*")
    holds = git("for-each-ref", "--format=%(refname)", "refs/upstream/").split()
    starting = git("merge-base", released, upstream, *holds).strip()
    # The stack without its version, which every release sets anew.
    git("checkout", "-q", "--detach", released)
    git("checkout", "-q", starting, "--", str(VERSION))
    stack = git("commit-tree", "-p", starting, "-m", released, git("write-tree").strip()).strip()
    git("checkout", "-q", "-f", "--detach", upstream)
    merged = subprocess.run(["git", "merge-tree", "--write-tree", f"--merge-base={starting}", "HEAD", stack],
                            capture_output=True, text=True, check=False)
    if merged.returncode:
        print(f"{released} does not merge onto {upstream}:\n{merged.stdout}{merged.stderr}")
        return 2
    tree = merged.stdout.strip()
    if tree == git("rev-parse", "HEAD^{tree}").strip():
        print(f"{upstream} holds every fix: nothing left to carry")
        return 3
    git("read-tree", "-u", "--reset", tree)
    VERSION.write_text(versioned(starting, new, released, post, upstream))
    git("add", str(VERSION))
    if not os.access(git("rev-parse", "--git-path", "hooks/pre-commit").strip(), os.X_OK):
        raise ValueError("no installed source pre-commit hook")
    message = (f"Release {new}.post{post}: the stack of {old} carried onto {upstream}\n\n"
               f"All that {released} ({git('rev-parse', released).strip()}) changes over {starting}, as one change.\n")
    subprocess.run(["git", "commit", "-q", "--file=-"], input=message, text=True, check=True)
    target = f"release/{new}.post{post}"
    git("checkout", "-q", "-B", target)
    print(f"{target} at {git('rev-parse', 'HEAD').strip()}, version {new}.post{post}")
    return 0


def ordered(version: str) -> tuple[int, ...]:
    """A release's place among releases: 0.12.0.1 (a patch release) after 0.12.0 and before 0.12.1."""
    return tuple(int(part) for part in version.split("."))


def versions(remote: str, pattern: re.Pattern) -> list[str]:
    """The version of each ref of `remote` that `pattern` matches (X.Y.Z, or a patch release's X.Y.Z.W), oldest
    first."""
    listed = git("ls-remote", remote).split()
    return sorted({match.group(1) for match in map(pattern.match, listed[1::2]) if match}, key=ordered)


def following() -> str:
    """"OLD NEW" where the newest release NEW has no stack and OLD is the newest stack's release, else ""."""
    releases, stacks = versions(UPSTREAM, TAG), versions(FORK, STACK)
    newest = releases[-1]
    if not stacks or newest in stacks or ordered(newest) < ordered(stacks[-1]):
        return ""
    return f"{stacks[-1]} {newest}"


def released(release: str) -> str:
    """`released` where upstream has released `release` (jax-ml/jax holds its tag, or PyPI a jax of it), `unreleased`
    where both prove it has not (git's exit 2 for no such ref, PyPI's 404), and `unknown` where either cannot be
    reached (any other error fails the command, which its callers read as unknown): a failed lookup proves nothing,
    and a publish builds on an upstream commit only on proof that its release is unreleased (review: a lookup's
    failure read as an absent release would let a base build shadow a released stock one). Its caller reads the word,
    never an exit status, which an uncaught error shares."""
    import urllib.error
    import urllib.request

    tag = subprocess.run(["git", "ls-remote", "--exit-code", "--tags", UPSTREAM, f"refs/tags/jax-v{release}"],
                         capture_output=True, text=True, check=False)
    if tag.returncode == 0:
        return "released"
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/jax/{release}/json", timeout=60):
            return "released"
    except urllib.error.HTTPError as answered:
        if answered.code != 404:
            return "unknown"
    except (urllib.error.URLError, OSError):
        return "unknown"
    return "unreleased" if tag.returncode == 2 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(prog="patch_stack.py")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("next")
    rebasing = commands.add_parser("rebase")
    rebasing.add_argument("old")
    rebasing.add_argument("new")
    rebasing.add_argument("--base-commit", default="", help="the upstream jax-ml/jax commit (40 hex) to carry onto "
                          "where upstream has tagged no release of NEW")
    commands.add_parser("tests").add_argument("release")
    commands.add_parser("plugins").add_argument("version")
    commands.add_parser("released", help="say `released` where upstream has released RELEASE (its tag or PyPI's "
                        "jax), `unreleased` where both prove it has not, `unknown` where either cannot be read"
                        ).add_argument("release")
    args = parser.parse_args()
    if args.command == "next":
        print(following())
        return 0
    if args.command == "tests":
        print(" ".join(tests(args.release)))
        return 0
    if args.command == "plugins":
        print(plugins(args.version))
        return 0
    if args.command == "released":
        print(released(args.release))
        return 0
    if args.base_commit and not re.fullmatch(r"[0-9a-f]{40}", args.base_commit):
        raise SystemExit(f"--base-commit {args.base_commit!r} is not a 40-hex commit")
    return rebase(args.old, args.new, args.base_commit)


if __name__ == "__main__":
    sys.exit(main())
