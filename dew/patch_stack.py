"""Dew's patch stack on JAX: the fixes Dew carries in this fork until a JAX release has them, moved from one
release to the next.

    python dew/patch_stack.py next              # "OLD NEW": the newest carried release and a newer one
    python dew/patch_stack.py rebase OLD NEW    # in a clone holding jax-vOLD, jax-vNEW and the OLD branch
    python dew/patch_stack.py tests RELEASE     # the stack's own test files, in a clone holding jax-vRELEASE
    python dew/patch_stack.py plugins VERSION   # the plugin release the stack at VERSION ships beside its jax
    python dew/patch_stack.py fixes [--topic T] [--status S]   # the fixes the stack carries, by its manifest
    python dew/patch_stack.py released RELEASE  # whether upstream has released RELEASE

`next` reads the releases upstream has tagged (jax-vX.Y.Z) and the stacks this fork carries
(vX.Y.Z-cache-key-pool-fingerprints) and prints the newest stack's release and the newest release, where
that release has no stack yet; nothing where it has.

`rebase` takes the commits of vOLD-cache-key-pool-fingerprints past the tag jax-vOLD and folds them onto jax-vNEW as
vNEW-cache-key-pool-fingerprints, a new branch, so nothing moves backwards. The stack holds each post release's
commits in the order they were released, as dew/release.sh grows each release forward from the last: a carried patch
family's (`[stack] FAMILY: ...`), a repair of one (`fixup! [stack] FAMILY: ...`), and the release commit that sets its
version. The new branch holds one commit a family, then one release commit (row 3689):

- a commit whose change jax-vNEW already holds is dropped: an equal patch (`git cherry`), or one whose fix applies
  as nothing; a family whose every commit is dropped leaves the stack;
- each family's commits are applied in the order they came, each as a three-way merge, and committed as one under
  its first commit's message, author and date, naming every commit it was taken from; a commit named for no family
  is a family of its own. Every commit is made on armada through the fork's own commit hook (RUNNER,
  run_hooked.sh), never in this clone;
- the release commit's version.py is jax-vNEW's with the newest release commit's lines in place of its
  `_release_version` line, the version NEW.post1, so the build sorts after the release it patches and satisfies
  `jax>=NEW`;
- OLD in each message, and in version.py's comment, becomes NEW.

It prints one line a commit (`kept` into its family, `dropped` and why) and one a family committed, and exits 0 with
the branch made; 2 where a commit does not apply, after printing its conflict and leaving no branch; 3 where every fix
was dropped, so only a release commit would remain and the fork has nothing left to carry for NEW.

`tests` prints the test files the stack checked out adds or changes over jax-vRELEASE: each fix's own
regressions, which the workflow runs, with the API they change, before it pushes or publishes a stack.

`fixes` prints the stack's manifest (stack_manifest.json, beside this file), a fix a line: the topic commit that
carries it, what became of it, its name and when it can be deleted. From 0.12.2 the stack is eight topic commits,
each a family (`[stack] TOPIC: ...`), squashed from the fixes the line carried one family each (the fork audit of
2026-11-26); the manifest keeps each of those fixes, its commits on the history branch it names, so one can still be
audited and retired on its own when an upstream release holds it: its entry states its exit.

`plugins` prints the plugin release (plugin-X, its CUDA and PJRT plugins) the stack checked out ships beside its
jax: its own where the fork has one, else an earlier post release's built from the same native code; nothing
where neither is, and its plugins are to be built (dew/build_plugin.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import release_identity

VERSION = Path("jax/version.py")
RELEASE = re.compile(r'^_release_version: str \| None = "[^"]*"$', re.MULTILINE)
UPSTREAM = "https://github.com/jax-ml/jax.git"
FORK = "https://github.com/AshishKumar4/jax.git"
TAG = re.compile(r"refs/tags/jax-v(\d+(?:\.\d+){2,3})$")
STACK = re.compile(r"refs/heads/release/(\d+(?:\.\d+){2,3})\.post\d+$")
PLUGINS = re.compile(r"refs/tags/plugin-(\d+(?:\.\d+){2,3})\.post(\d+)$")
FAMILY = re.compile(r"^(?:fixup! )?\[stack\] ([^:]+):")
"""A stack commit's family, from its subject: a family's patch, or a repair of it (`fixup!`)."""
MANIFEST = Path(__file__).with_name("stack_manifest.json")
"""The stack's per-fix manifest (`fixes`): its topics, and each fix's topic, status, why and exit."""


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
    """Newest compatible cohort whose immutable build receipt matches HEAD's native inputs."""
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
        candidate = versions[n]
        proof = release_identity.load(candidate)
        if proof is not None and proof["native_tree"] == current:
            return "plugin-" + candidate
    return ''


def fixes(manifest: dict, topic: str | None = None, status: str | None = None) -> list[str]:
    """The manifest's fixes, a line each, in its topics' order: `TOPIC STATUS FIX: deleted when EXIT`, those of
    `topic` and `status` alone where named. A topic or status the manifest has none of is a SystemExit."""
    order = [entry["topic"] for entry in manifest["topics"]]
    for name, known in (("topic", order), ("status", {fix["status"] for fix in manifest["fixes"]})):
        if (wanted := {"topic": topic, "status": status}[name]) is not None and wanted not in known:
            raise SystemExit(f"no {name} {wanted!r} in the manifest: {', '.join(sorted(known))}")
    chosen = [fix for fix in manifest["fixes"]
              if topic in (None, fix["topic"]) and status in (None, fix["status"])]
    chosen.sort(key=lambda fix: (order.index(fix["topic"]), fix["status"], fix["fix"]))
    return [f"{fix['topic']} {fix['status']} {fix['fix']}: deleted when {fix['deleted_when']}" for fix in chosen]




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


def mailed(message: str, author: str, date: str, diff: str) -> str:
    """One commit's patch as `git format-patch -k` writes it (its subject unprefixed, so `[stack]` and `fixup!`
    survive): `diff` under `message`, by `author` at `date`."""
    subject, _, body = message.strip().partition("\n")
    return (f"From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001\nFrom: {author}\nDate: {date}\n"
            f"Subject: {subject}\n\n{body.strip()}\n---\n{diff}")


def composed(base: str, label: str, patches: list[str]) -> str | None:
    """Commit complete family diffs locally on the CPU worker. The calling
    worktree contains staged composition state; a detached independent worktree
    runs real hooks without writing to it or creating a public reference."""
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "src"
        git("worktree", "add", "--quiet", "--detach", str(work), base)
        try:
            hook = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(work),
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    "hooks/pre-commit",
                ],
                text=True,
            ).strip()
            if not os.access(hook, os.X_OK):
                raise ValueError("no installed source pre-commit hook")
            for i, mail in enumerate(patches):
                note = Path(scratch) / f"{i}.txt"
                diff = Path(scratch) / f"{i}.patch"
                proc = subprocess.run(
                    ["git", "-C", str(work), "mailinfo", "-k", str(note), str(diff)],
                    input=mail,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                headers = dict(
                    line.split(": ", 1) for line in proc.stdout.splitlines() if ": " in line
                )
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(work),
                        "apply",
                        "--3way",
                        "--index",
                        "--binary",
                        str(diff),
                    ],
                    check=True,
                )
                env = {
                    **os.environ,
                    "GIT_AUTHOR_NAME": headers["Author"],
                    "GIT_AUTHOR_EMAIL": headers["Email"],
                    "GIT_AUTHOR_DATE": headers["Date"],
                }
                commit = subprocess.run(
                    ["git", "-C", str(work), "commit", "--file=-"],
                    env=env,
                    text=True,
                    input=headers["Subject"] + "\n\n" + note.read_text(),
                )
                if commit.returncode:
                    return None
            return subprocess.check_output(
                ["git", "-C", str(work), "rev-parse", "HEAD"], text=True
            ).strip()
        finally:
            # Only the private throwaway worktree created above; source and other lanes untouched.
            git('worktree','remove','--force',str(work))


def rebase(old: str, new: str, base_commit: str = "") -> int:
    """The stack of `old`'s newest release carried onto jax-vNEW, or onto upstream commit `base_commit` where
    upstream has tagged no release of it (`new` the version it carries, `old` itself for a rebase of the same
    version): its families' fixes three-way, a commit a family, its release commit last, as
    release/NEW.postN, N one past `old`'s newest where NEW is OLD, else 1."""
    released = branch(old)
    upstream = base_commit or f"jax-v{new}"
    post = int(released.rsplit(".post", 1)[1]) + 1 if new == old else 1
    prior = Path("jax/version.py")
    installed = git("show", released + ":" + str(prior))
    version = re.search(r'(?m)^_release_version: str \| None = "([^"\n]+)"', installed)
    if not version:
        raise ValueError("no previous release version at " + released)
    proof = release_identity.load(version[1])
    if proof is None:
        raise ValueError("no prior release provenance: " + version[1])
    starting = proof["jax_base"]
    commits = git("rev-list", "--reverse", starting + ".." + released).split()
    held = {
        line.split()[1]
        for line in git("cherry", upstream, released, starting).splitlines()
        if line.startswith("- ")
    }
    target = f"release/{new}.post{post}"
    git("checkout", "-q", "--detach", upstream)
    # Each family's patch (`mailed`) the change its commits make, three-way, over the families before it: the index's
    # tree after it against the tree before (`write-tree`, no commit), all committed at the end through the runner.
    base = git("rev-parse", f"{upstream}^{{commit}}").strip()
    before, patches = git("write-tree").strip(), []
    # Each family's commits in the order they came, the families in the order each began; the newest release
    # commit, whose version.py lines the new release keeps.
    families: dict[str, list[str]] = {}
    release = None
    for commit in commits:
        paths = git("diff", "--name-only", f"{commit}^", commit).split()
        if str(VERSION) in paths:
            release = commit
            if paths == [str(VERSION)]:
                continue
        named = FAMILY.match(git("log", "-1", "--format=%s", commit))
        families.setdefault(named.group(1) if named else commit, []).append(commit)
    fixes = 0
    for family, members in families.items():
        taken = []
        for commit in members:
            title = git("log", "-1", "--format=%s", commit).strip()
            if commit in held:
                print(f"dropped {commit[:9]} ({upstream} holds the same patch): {title}")
                continue
            fix = [path for path in git("diff", "--name-only", f"{commit}^", commit).split() if path != str(VERSION)]
            # The fix applied as a three-way merge, onto the family's commits before it.
            patch = git("diff", "--binary", f"{commit}^", commit, "--", *fix)
            applied = subprocess.run(["git", "apply", "--3way", "--index"], input=patch, capture_output=True,
                                     text=True, check=False)
            if applied.returncode != 0:
                print(f"conflict {commit[:9]}: {title}\n{applied.stderr}{git('diff', check=False)}")
                git("reset", "-q", "--hard")
                return 2
            print(f"kept {commit[:9]} into {family}: {title}")
            taken.append(commit)
        after = git("write-tree").strip()
        if after == before:
            print(f"dropped {family} (applies as nothing on {upstream})")
            continue
        first = members[0]
        message = git("log", "-1", "--format=%B", first).replace(old, new)
        author = git("log", "-1", "--format=%an <%ae>", first).strip()
        date = git("log", "-1", "--format=%aD", first).strip()
        patches.append(mailed(f"{message.rstrip()}\n\n(cherry picked from commit {', '.join(taken)})", author, date,
                              git("diff", "--binary", before, after)))
        before = after
        print(f"{family} composed")
        fixes += 1
    if fixes == 0 or release is None:
        print(f"{upstream} holds every fix: nothing left to carry" if fixes == 0 else
              f"{branch(old)} holds no release commit to version {new}'s stack by")
        git("checkout", "-q", "--detach", upstream)
        return 3
    VERSION.write_text(versioned(starting, new, release, post, upstream))
    git("add", str(VERSION))
    author = git("log", "-1", "--format=%an <%ae>", release).strip()
    date = git("log", "-1", "--format=%aD", release).strip()
    message = f"Release {new}.post{post}: the stack carried from {old} onto {upstream}, a commit a family"
    patches.append(mailed(f"{message}\n\n(cherry picked from commit {release})", author, date,
                          git("diff", "--binary", before, git("write-tree").strip())))
    tip = composed(base, f"rebase-{new}-{int(time.time())}", patches)
    if tip is None:
        git("reset", "-q", "--hard")
        return 4
    git("checkout", "-q", "-f", "-B", target, tip)
    print(f"{target} at {tip}, version {new}.post{post}")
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
    listing = commands.add_parser("fixes", help="the fixes the stack carries, by its manifest")
    listing.add_argument("--topic")
    listing.add_argument("--status")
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
    if args.command == "fixes":
        print("\n".join(fixes(json.loads(MANIFEST.read_text()), args.topic, args.status)))
        return 0
    if args.command == "released":
        print(released(args.release))
        return 0
    if args.base_commit and not re.fullmatch(r"[0-9a-f]{40}", args.base_commit):
        raise SystemExit(f"--base-commit {args.base_commit!r} is not a 40-hex commit")
    return rebase(args.old, args.new, args.base_commit)


if __name__ == "__main__":
    sys.exit(main())
