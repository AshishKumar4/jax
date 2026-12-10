"""Dew's patch stack on JAX: the fixes Dew carries in this fork until a JAX release has them, moved from one
release to the next.

    python dew/patch_stack.py next              # "OLD NEW": the newest carried release and a newer one
    python dew/patch_stack.py rebase OLD NEW    # in a clone holding jax-vOLD, jax-vNEW and the OLD branch
    python dew/patch_stack.py tests RELEASE     # the stack's own test files, in a clone holding jax-vRELEASE
    python dew/patch_stack.py plugins VERSION   # the plugin release the stack at VERSION ships beside its jax
    python dew/patch_stack.py fixes [--topic T] [--status S]   # the fixes the stack carries, by its manifest
    python dew/patch_stack.py index MANIFEST SITE FILE...   # the package index, FILEs added to MANIFEST
    python dew/patch_stack.py index MANIFEST SITE --yank FILE... --reason WHY   # FILEs yanked (PEP 592)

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
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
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


SDIST = ".tar.gz"
"""A source distribution's suffix (PEP 625): NAME-VERSION.tar.gz."""


def metadata(file: Path) -> bytes:
    """A distribution's core metadata: a wheel's .dist-info/METADATA (PEP 658), a source distribution's PKG-INFO
    (its top folder's, PEP 643)."""
    if file.name.endswith(SDIST):
        with tarfile.open(file) as archive:
            (name,) = [member.name for member in archive.getmembers()
                       if member.name.count("/") == 1 and member.name.endswith("/PKG-INFO")]
            found = archive.extractfile(name)
            assert found is not None
            return found.read()
    with zipfile.ZipFile(file) as archive:
        (name,) = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        return archive.read(name)


def version_of(name: str) -> str:
    """The version a distribution's file name states: a wheel's second field (PEP 427), a source distribution's
    last (PEP 625)."""
    return name.removesuffix(SDIST).rsplit("-", 1)[1] if name.endswith(SDIST) else name.split("-")[1]


def index(manifest: Path, site: Path, files: list[Path], yank: list[str] = (), reason: str = "",
          package: str = "jax", projects: list[str] = (), bases: dict[str, str] | None = None,
          unreleased: set[str] = frozenset()) -> None:
    """The index's pages under `site` for `package`, PEP 503's simple API: simple/<package>/index.html, each
    file linked with its digest, its Requires-Python and its metadata's digest (PEP 658, the metadata beside it
    as FILE.metadata), and simple/index.html, which lists `package` and the index's other `projects`, so one
    package's publish keeps the others listed. `manifest` keeps every file of `package` the index has listed, so
    a run adds its own to them; a file it lists already is never replaced, as an installer may hold its
    digest. Each new FILE is copied, with its metadata, under site/packages/<package> and named on stdout.

    Each file named in `yank`, one the manifest lists, is marked yanked for `reason` (PEP 592's
    data-yanked): an installer resolving a range passes it over, and one pinned to exactly it still gets it.

    `bases` names, for each build version (X.postN) of `files` built on an upstream jax-ml/jax commit (patch-stack's
    publish `base`, its release's notes' `Base:` line), that commit: its page says so beside each of its files, so
    no one reads X.postN as a build of a released X, whatever upstream has done since. Such a build of a release
    upstream has proven unreleased (`unreleased`: `released`'s answer) needs no wheel of X here, as no index anywhere
    holds one for a lock to pin; every other build among `files` needs its release's."""
    listed = json.loads(manifest.read_text()) if manifest.is_file() else {}
    unlisted = sorted(set(yank) - set(listed))
    if unlisted:
        raise SystemExit(f"cannot yank {', '.join(unlisted)}: the index does not list it")
    for name in yank:
        listed[name]["yanked"] = reason
    # A build (X.postN) beside its base release's own wheel (X): an installer that finds the package here looks
    # for every version here (uv's first-index rule), so a lock pinning X stops resolving without it (Main,
    # 2026-10-28: qwix 0.1.8.post1 alone broke every environment main's lock built).
    # Checked for the builds this run adds alone: each listed one was when it was added, and a run that yanks or
    # adds another's must not stop on it (review: a yank of a base build's wheel could not run).
    bases = bases or {}
    incoming = {version_of(file.name) for file in files if file.name not in listed}
    versions = {version_of(name) for name in listed} | incoming

    def waived(version: str) -> bool:
        """Whether build `version` is on a commit of a release upstream has proven unreleased."""
        return version in bases and version.split(".post")[0] in unreleased

    bare = sorted({version.split(".post")[0] for version in incoming if ".post" in version and not waived(version)}
                  - versions)
    if bare:
        raise SystemExit(f"cannot index {package}'s builds of {', '.join(bare)}: the index lacks those releases' "
                         "own wheels, which an installer finding the package here then cannot resolve; index "
                         "them with it")
    packages = site / "packages" / package
    packages.mkdir(parents=True, exist_ok=True)
    for file in files:
        if file.name in listed:
            print(f"kept {file.name}: listed already", file=sys.stderr)
            continue
        print(file.name)
        (packages / file.name).write_bytes(file.read_bytes())
        core = metadata(file)
        python = next((line.split(":", 1)[1].strip() for line in core.decode().splitlines()
                       if line.startswith("Requires-Python:")), "")
        # A wheel's metadata served beside it (PEP 658); a source distribution's PKG-INFO may leave fields to its
        # build (PEP 643), so none is served for it, an installer building it reading its own.
        sdist = file.name.endswith(SDIST)
        if not sdist:
            (packages / f"{file.name}.metadata").write_bytes(core)
        listed[file.name] = {"sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                             **({} if sdist else {"metadata_sha256": hashlib.sha256(core).hexdigest()}),
                             "requires_python": python,
                             **({"base": bases[version]} if (version := version_of(file.name)) in bases
                                else {})}
    manifest.write_text(json.dumps(listed, indent=1, sort_keys=True) + "\n")
    links = "".join(
        f'<a href="../../packages/{package}/{name}#sha256={entry["sha256"]}"'
        f' data-requires-python="{html.escape(entry["requires_python"])}"'
        + (f' data-dist-info-metadata="sha256={entry["metadata_sha256"]}"'
           f' data-core-metadata="sha256={entry["metadata_sha256"]}"' if "metadata_sha256" in entry else "")
        + (f' data-yanked="{html.escape(entry["yanked"])}"' if "yanked" in entry else "")
        + f'>{name}</a>'
        + (f' built on upstream jax-ml/jax commit {entry["base"]}, not on a released '
           f'{version_of(name).split(".post")[0]}' if "base" in entry else "")
        + '<br>\n'
        for name, entry in sorted(listed.items()))
    (site / "simple" / package).mkdir(parents=True, exist_ok=True)
    root(site, [package, *projects])
    (site / "simple" / package / "index.html").write_text(PAGE.format(title=f"Links for {package}", body=links))


PAGE = ('<!DOCTYPE html>\n<html><head><meta name="pypi:repository-version" content="1.1">'
        "<title>{title}</title></head>\n<body><h1>{title}</h1>\n{body}</body></html>\n")
"""A page of PEP 503's simple API (PEP 629's repository version 1.1: PEP 658's and 714's metadata attributes)."""


STAGED = ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")
"""The projects a release stages on its GitHub releases before Dew's index lists them (`indexable`)."""


def canonical(name: str) -> str:
    """A project's name as PEP 503 normalizes it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def pinned(locks: list[str]) -> dict[str, set[str]]:
    """What Dew's locks (`uv pip compile --generate-hashes` files, given as their text) pin of STAGED: each
    `project==version` (its name normalized, its extras dropped), the sha256 of every file the locks allow for it
    (every machine's and Python's)."""
    pins: dict[str, set[str]] = {}
    for text in locks:
        for block in re.split(r"\n(?=[^\s#-])", text):
            found = re.match(r"([A-Za-z0-9_.-]+)(?:\[[^]]*\])?==([^\s;\\]+)", block)
            if found and canonical(found[1]) in STAGED:
                pins.setdefault(f"{canonical(found[1])}=={found[2]}", set()).update(
                    re.findall(r"--hash=sha256:([0-9a-f]{64})", block))
    return pins


def unindexed(pins: dict[str, set[str]], pages: dict[str, str]) -> list[str]:
    """The jax versions Dew's main pins (`pinned`) whose release the index holds not whole: some project and version
    main pins (jax, jaxlib or a CUDA plugin) of which its project's page (`pages`, each project's HTML, none where
    the index has no page for it) lists no wheel. A release whose pin head has passed its train, to be indexed
    (`indexable`) as it lands, never by a hand that remembers (2026-11-17: main pinned post104, then post106, and
    the site's build failed to resolve each until a hand indexed it); one whose index stopped partway, its jax
    listed and a plugin not, among them (review)."""
    missing = False
    for pin in pins:
        project, _, version = pin.partition("==")
        prefix = f"{project.replace('-', '_')}-{version}-"
        listed = re.findall(r">([^<]+\.whl)<", pages.get(project, ""))
        missing = missing or not any(name.startswith(prefix) for name in listed)
    return sorted(pin.partition("==")[2] for pin in pins if pin.startswith("jax==")) if missing else []


def released(release: str) -> str:
    """`released` where upstream has released `release` (jax-ml/jax holds its tag, or PyPI a jax of it), `unreleased`
    where both prove it has not (git's exit 2 for no such ref, PyPI's 404), and `unknown` where either cannot be
    reached (any other error fails the command, which its callers read as unknown): a failed lookup proves nothing,
    and a build on a commit is waived its release's own wheel on proof alone (review: a lookup's failure read as an
    absent release would let a base build shadow a released stock one). Its caller reads the word, never an exit
    status, which an uncaught error shares."""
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


def indexable(pins: dict[str, set[str]], wheels: list[Path], version: str) -> list[Path]:
    """Of a release's staged `wheels`, those Dew's main pins (`pinned`), byte for byte, to be indexed: a wheel of a
    pinned project and version whose sha256 the pin does not allow is refused (the bytes differ from what main's train
    ran), as is a set in which main pins no jax of `version` (a pin head that uses the release has not landed); a
    wheel main does not pin is left unindexed."""
    if f"jax=={version}" not in pins:
        raise SystemExit(f"main's locks pin no jax=={version}: its pin head has not landed, so nothing is indexed")
    chosen = []
    for wheel in wheels:
        project, wheel_version = wheel.name.split("-")[:2]
        pin = f"{canonical(project)}=={wheel_version}"
        # A wheel's file name holds its project as the wheel spec normalizes it (lowercase, underscores), which the
        # index step's per-project globs read; another spelling is refused, never left out unsaid (review).
        if pin in pins and project != canonical(project).replace("-", "_"):
            raise SystemExit(f"{wheel.name}: its project is not spelled as a wheel's file name normalizes it")
        if pin not in pins:
            continue
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        if digest not in pins[pin]:
            raise SystemExit(f"{wheel.name}'s sha256 {digest} is none main's locks pin for {pin}: refused")
        chosen.append(wheel)
    return chosen


def staged(site: Path, version: str, base: str, manifests: dict[str, dict], assets: list[dict]) -> list[str]:
    """A staging simple index of release `version`, under site/staging/<version>/<digest>/simple/: the fork's own
    projects (STAGED) alone, each with the files Dew's index lists of it (`manifests`, as index() keeps them: linked
    absolutely at `base`, their yanks kept) and the release's staged wheels of it (`assets`: GitHub's {name, digest,
    browser_download_url} of each, from `gh api releases/tags/<tag>`, linked at the asset with GitHub's sha256). A
    lock of the pin head that uses the release resolves those from it, every file of every machine hashed (a
    find-links page gives uv the one wheel it picks: uv #10308), and every other package from /simple, which stays its
    authority (a later release or yank there is seen: Main, 2026-11-16); installs read /simple, which gets nothing
    until that head has landed (`indexable`). `<digest>` names the pages' content, so a page is never rewritten under
    a path a lock names. The pages written, relative to `site`."""
    pages: dict[str, list[str]] = {}
    for project, listed in manifests.items():
        if project not in STAGED:
            continue
        pages[project] = [
            f'<a href="{base}/packages/{project}/{name}#sha256={entry["sha256"]}"'
            f' data-requires-python="{html.escape(entry["requires_python"])}"'
            + core_metadata(entry.get("metadata_sha256"))
            + (f' data-yanked="{html.escape(entry["yanked"])}"' if "yanked" in entry else "")
            + f'>{name}</a><br>\n' for name, entry in sorted(listed.items())]
    # A wheel's core metadata, where its release holds it beside it (attach-plugin.yml's FILE.metadata).
    beside = {found["name"].removesuffix(".metadata"): found.get("digest") or "" for found in assets
              if found["name"].endswith(".whl.metadata")}
    for asset in sorted(assets, key=lambda found: found["name"]):
        name = asset["name"]
        if not name.endswith(".whl"):
            continue
        digest = asset.get("digest") or ""
        if not digest.startswith("sha256:"):
            raise SystemExit(f"{name}: GitHub states no sha256 of it, so no page can name its digest")
        project = canonical(name.split("-")[0])
        if project not in STAGED or name in manifests.get(project, {}):
            continue
        held = beside.get(name, "")
        pages.setdefault(project, []).append(
            f'<a href="{asset["browser_download_url"]}#sha256={digest.removeprefix("sha256:")}"'
            + core_metadata(held.removeprefix("sha256:") if held.startswith("sha256:") else None)
            + f'>{name}</a><br>\n')
    rendered = {project: PAGE.format(title=f"Links for {project}", body="".join(links))
                for project, links in sorted(pages.items())}
    rendered[""] = PAGE.format(title="Simple index",
                               body="".join(f'<a href="{name}/">{name}</a><br>\n' for name in sorted(pages)))
    digest = hashlib.sha256("".join(f"{name}\0{page}\0" for name, page in sorted(rendered.items())).encode())
    prefix = f"staging/{version}/{digest.hexdigest()[:16]}/simple/"
    written = []
    for project, page in rendered.items():
        (site / prefix / project).mkdir(parents=True, exist_ok=True)
        (site / prefix / project / "index.html").write_text(page)
        written.append(prefix + (f"{project}/" if project else ""))
    return sorted(written, key=lambda page: (page == prefix, page))


def core_metadata(digest: str | None) -> str:
    """A link's PEP 658 and 714 attributes for a wheel whose core metadata lies beside it as FILE.metadata, of
    sha256 `digest`; none where it has none, which an installer then reads from the wheel itself: a lock of a
    staging index without them fetched every staged wheel of every machine from GitHub's releases, and 35 at
    once were refused (Dew's train 1273)."""
    if digest is None:
        return ""
    return f' data-dist-info-metadata="sha256={digest}" data-core-metadata="sha256={digest}"'


def root(site: Path, projects: list[str]) -> None:
    """The index's root page, site/simple/index.html, listing each of `projects`."""
    (site / "simple").mkdir(parents=True, exist_ok=True)
    listing = "".join(f'<a href="{name}/">{name}</a><br>\n' for name in sorted(set(projects)))
    (site / "simple" / "index.html").write_text(PAGE.format(title="Simple index", body=listing))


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
    indexing = commands.add_parser("index")
    indexing.add_argument("manifest", type=Path)
    indexing.add_argument("site", type=Path)
    indexing.add_argument("files", type=Path, nargs="*")
    indexing.add_argument("--yank", nargs="+", default=[], metavar="FILE", help="the listed files to mark yanked")
    indexing.add_argument("--reason", default="", help="why they are yanked, shown by installers")
    indexing.add_argument("--package", default="jax", help="the package the files and the manifest are of")
    indexing.add_argument("--projects", nargs="*", default=[], help="the index's other packages, for its root")
    indexing.add_argument("--bases", nargs="*", default=[], metavar="VERSION=COMMIT",
                          help="each build version built on an upstream commit, and the commit")
    indexing.add_argument("--unreleased", nargs="*", default=[], metavar="RELEASE",
                          help="the releases upstream has proven unreleased (`released`)")
    commands.add_parser("released", help="say `released` where upstream has released RELEASE (its tag or PyPI's "
                        "jax), `unreleased` where both prove it has not, `unknown` where either cannot be read"
                        ).add_argument("release")
    pinning = commands.add_parser("pinned", help="what Dew's locks pin of the staged projects, for `indexable`")
    pinning.add_argument("locks", type=Path, nargs="+")
    missing = commands.add_parser("unindexed", help="the jax versions main pins whose release the index lacks")
    missing.add_argument("pins", type=Path, help="`pinned`'s output")
    missing.add_argument("pages", type=Path, help="a directory of <project>.html, the index's page of each")
    choosing = commands.add_parser("indexable", help="the staged wheels main pins, byte for byte")
    choosing.add_argument("pins", type=Path, help="`pinned`'s output")
    choosing.add_argument("version", help="the release's jax version, e.g. 0.12.0.1.post101")
    choosing.add_argument("wheels", type=Path, nargs="*")
    staging = commands.add_parser("staged", help="a release's staging simple index, beside /simple")
    staging.add_argument("site", type=Path)
    staging.add_argument("version")
    staging.add_argument("base", help="the index's address, e.g. https://pypi.dewml.dev")
    staging.add_argument("manifests", type=Path, help="a directory of <project>.json, each project's manifest")
    staging.add_argument("assets", type=Path, nargs="+", help="each release's `gh api releases/tags/<tag>` JSON")
    rooting = commands.add_parser("root")
    rooting.add_argument("site", type=Path)
    rooting.add_argument("--projects", nargs="*", default=[], help="every package the root lists")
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
    if args.command == "pinned":
        print(json.dumps({pin: sorted(digests) for pin, digests in sorted(pinned([lock.read_text() for lock in
                                                                                  args.locks]).items())}))
        return 0
    if args.command == "unindexed":
        pins = {pin: set(digests) for pin, digests in json.loads(args.pins.read_text()).items()}
        pages = {path.stem: path.read_text() for path in sorted(args.pages.glob("*.html"))}
        print("\n".join(unindexed(pins, pages)))
        return 0
    if args.command == "indexable":
        pins = {pin: set(digests) for pin, digests in json.loads(args.pins.read_text()).items()}
        print("\n".join(str(wheel) for wheel in indexable(pins, args.wheels, args.version)))
        return 0
    if args.command == "staged":
        manifests = {path.stem: json.loads(path.read_text()) for path in sorted(args.manifests.glob("*.json"))}
        assets = [asset for path in args.assets for asset in json.loads(path.read_text())["assets"]]
        print("\n".join(staged(args.site, args.version, args.base, manifests, assets)))
        return 0
    if args.command == "root":
        root(args.site, args.projects)
        return 0
    if args.command == "index":
        index(args.manifest, args.site, args.files, args.yank, args.reason, args.package, args.projects,
              dict(pair.split("=", 1) for pair in args.bases), set(args.unreleased))
        return 0
    if args.command == "released":
        print(released(args.release))
        return 0
    if args.base_commit and not re.fullmatch(r"[0-9a-f]{40}", args.base_commit):
        raise SystemExit(f"--base-commit {args.base_commit!r} is not a 40-hex commit")
    return rebase(args.old, args.new, args.base_commit)


if __name__ == "__main__":
    sys.exit(main())
