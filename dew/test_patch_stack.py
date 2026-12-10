"""The patch stack's choice of the release to carry next, over remotes' refs as git ls-remote lists them, and
the test files it runs, over a repository of its own."""

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

import patch_stack


def listing(*refs: str) -> str:
    return "".join(f"{index:040x}\t{ref}\n" for index, ref in enumerate(refs))


def test_a_patch_release_is_carried_onto_and_one_with_a_stack_is_not(monkeypatch):
    """A patch release (0.12.0.1, four parts) sorts after its release and before the next, is offered as the
    release to carry, and is the newest stack once carried."""
    remotes = {
        patch_stack.UPSTREAM: listing(
            "refs/tags/jax-v0.11.2",
            "refs/tags/jax-v0.12.0",
            "refs/tags/jax-v0.12.0.1",
            "refs/tags/jax-v0.12.0.1^{}",
        ),
        patch_stack.FORK: listing(
            "refs/heads/dew",
            "refs/heads/release/0.11.2.post5",
            "refs/heads/release/0.12.0.post2",
        ),
    }
    monkeypatch.setattr(patch_stack, "git", lambda *args, check=True: remotes[args[1]])
    assert patch_stack.following() == "0.12.0 0.12.0.1"
    remotes[patch_stack.FORK] += listing("refs/heads/release/0.12.0.1.post39")
    assert patch_stack.following() == ""
    remotes[patch_stack.UPSTREAM] += listing("refs/tags/jax-v0.12.1")
    assert patch_stack.following() == "0.12.0.1 0.12.1"


def wheel(directory, name: str, version: str):
    """A wheel of `name` at `version` holding its metadata alone, as `index` reads it."""
    import zipfile

    path = directory / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}-{version}.dist-info/METADATA",
                         f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nRequires-Python: >=3.10\n")
    return path


def test_each_package_has_its_own_pages_and_the_root_lists_every_one(tmp_path):
    """The index holds Dew's builds of several packages (JAX's, Qwix's): each package's files and pages are its
    own (packages/<name>/, simple/<name>/), and the root page lists every package the index holds, so one's
    publish never drops another's (Main, 2026-10-28: qwix 0.1.8.post1 joins jax)."""
    site = tmp_path / "site"
    jax = wheel(tmp_path, "jax", "0.12.0.1.post31")
    patch_stack.index(tmp_path / "jax.json", site, [wheel(tmp_path, "jax", "0.12.0.1"), jax])
    qwix = wheel(tmp_path, "qwix", "0.1.8.post1")
    patch_stack.index(tmp_path / "qwix.json", site, [wheel(tmp_path, "qwix", "0.1.8"), qwix], package="qwix",
                      projects=["jax"])
    assert (site / "packages" / "qwix" / qwix.name).read_bytes() == qwix.read_bytes()
    assert f'href="../../packages/qwix/{qwix.name}#sha256=' in (site / "simple" / "qwix" / "index.html").read_text()
    assert "qwix" not in (site / "simple" / "jax" / "index.html").read_text()
    root = (site / "simple" / "index.html").read_text()
    assert '<a href="jax/">jax</a>' in root and '<a href="qwix/">qwix</a>' in root
    patch_stack.index(tmp_path / "jax.json", site, [], projects=["qwix"])
    assert '<a href="qwix/">qwix</a>' in (site / "simple" / "index.html").read_text()


def test_the_stacks_tests_are_the_test_files_it_adds_or_changes_over_its_release(tmp_path, monkeypatch):
    """Each test file the stack adds or changes over its release, nested ones among them, and none it leaves
    alone or deletes, nor any file outside tests/ or not a test."""
    def run(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    def write(files: dict[str, str]) -> None:
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)

    run("init", "-q")
    write({"tests/kept_test.py": "", "tests/changed_test.py": "", "tests/gone_test.py": "",
           "tests/mosaic/gpu_test.py": "", "jax/core.py": ""})
    run("add", "-A")
    run("commit", "-qm", "release")
    run("tag", "jax-v0.12.0.1")
    write({"tests/changed_test.py": "fixed", "tests/mosaic/gpu_test.py": "fixed", "tests/new_test.py": "",
           "tests/conftest.py": "", "jax/core.py": "fixed"})
    (tmp_path / "tests/gone_test.py").unlink()
    run("add", "-A")
    run("commit", "-qm", "the stack")
    monkeypatch.chdir(tmp_path)
    assert patch_stack.tests("0.12.0.1") == ["tests/changed_test.py", "tests/mosaic/gpu_test.py",
                                             "tests/new_test.py"]


def test_a_version_tag_without_provenance_does_not_authorize_a_native_cohort(
    monkeypatch,
):
    tags = (
        "a" * 40
        + "\trefs/tags/plugin-0.12.2.post9\n"
        + "b" * 40
        + "\trefs/tags/plugin-0.12.2.post8\n"
    )
    monkeypatch.setattr(patch_stack, "git", lambda *args: tags)
    monkeypatch.setattr(patch_stack.release_identity, "native_tree", lambda r: "actual")
    docs = {"0.12.2.post9": None, "0.12.2.post8": {"native_tree": "actual"}}
    monkeypatch.setattr(patch_stack.release_identity, "load", docs.get)
    assert patch_stack.plugins("0.12.2.post9") == "plugin-0.12.2.post8"
    docs["0.12.2.post9"] = {"native_tree": "unrelated"}
    assert patch_stack.plugins("0.12.2.post9") == "plugin-0.12.2.post8"
    docs.clear()
    assert patch_stack.plugins("0.12.2.post9") == ""
    docs["0.12.2.post9"] = {"native_tree": "actual"}
    assert patch_stack.plugins('0.12.2.post9')=='plugin-0.12.2.post9'


def test_a_stacks_native_change_is_any_a_build_reads_an_xla_patch_among_them(tmp_path, monkeypatch):
    """`native` lists what a stack changes over its release that a build reads: none for jax's Python, tests and
    docs alone; an XLA patch under third_party/ and MODULE.bazel, which reach a user through Dew's own jaxlib and
    plugins (post98: the publish read jaxlib/ and jax_plugins/ alone and would have shipped XLA's patches as jax
    alone)."""
    clone = tmp_path / "clone"
    clone.mkdir()

    def run(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=clone, check=True,
                       capture_output=True)

    def commit(files: dict[str, str]) -> None:
        for name, text in files.items():
            (clone / name).parent.mkdir(parents=True, exist_ok=True)
            (clone / name).write_text(text)
        run("add", "-A")
        run("commit", "-qm", "a change")

    run("init", "-q")
    commit({"jax/core.py": "release", "MODULE.bazel": "release"})
    run("tag", "jax-v0.12.0.1")
    monkeypatch.chdir(clone)
    commit({"jax/core.py": "a fix", "tests/core_test.py": "its test", "docs/notes.md": "its note",
            ".pre-commit-config.yaml": "its hooks"})
    old = patch_stack.release_identity.native_tree("jax-v0.12.0.1")
    assert patch_stack.release_identity.native_tree('HEAD')==old
    commit({"third_party/xla/early_exit.patch": "the patch", "MODULE.bazel": "lists it"})
    assert patch_stack.release_identity.native_tree('HEAD')!=old




def test_a_releases_source_distribution_is_indexed_beside_its_wheels(tmp_path):
    """A release's source distribution is indexed beside its wheels: an installer that finds the package on this
    index looks for its files here alone (uv's first-index rule), so a Python no wheel fits builds it from the
    sdist (2026-12-02: fasttext-numpy2-wheel indexed without its sdist failed every Python 3.13 and 3.14 Linux
    environment). Its link states its digest and its Requires-Python, read from its PKG-INFO, and no metadata
    file, which a source distribution may leave to its build; its version is read off its name as PEP 625 forms
    it, a project name's underscores among its fields."""
    import io
    import tarfile

    sdist = tmp_path / "fasttext_numpy2_wheel-0.9.2.tar.gz"
    info = b"Metadata-Version: 2.1\nName: fasttext-numpy2-wheel\nVersion: 0.9.2\nRequires-Python: >=3.8\n"
    with tarfile.open(sdist, "w:gz") as archive:
        member = tarfile.TarInfo("fasttext_numpy2_wheel-0.9.2/PKG-INFO")
        member.size = len(info)
        archive.addfile(member, io.BytesIO(info))
    built = wheel(tmp_path, "fasttext_numpy2_wheel", "0.9.2")
    site = tmp_path / "site"
    patch_stack.index(tmp_path / "fasttext.json", site, [built, sdist], package="fasttext-numpy2-wheel")
    page = (site / "simple" / "fasttext-numpy2-wheel" / "index.html").read_text()
    (link,) = [line for line in page.splitlines() if sdist.name + "</a>" in line]
    assert f"#sha256={hashlib.sha256(sdist.read_bytes()).hexdigest()}" in link
    assert 'data-requires-python="&gt;=3.8"' in link and "metadata" not in link
    assert "data-core-metadata" in next(line for line in page.splitlines() if built.name + "</a>" in line)
    stored = site / "packages" / "fasttext-numpy2-wheel"
    assert (stored / sdist.name).read_bytes() == sdist.read_bytes()
    assert not (stored / f"{sdist.name}.metadata").exists() and (stored / f"{built.name}.metadata").exists()


def test_a_build_is_refused_where_the_index_lacks_its_base_release(tmp_path):
    """A fork's build (0.1.8.post1) is indexed only beside its base release's own wheel (0.1.8), listed already or
    indexed with it: an installer that finds the package on this index looks for every version here (uv's
    first-index rule), so a lock pinning the base would stop resolving (Main, 2026-10-28: qwix 0.1.8.post1 alone
    broke every environment main's lock built)."""
    site = tmp_path / "site"
    qwix = wheel(tmp_path, "qwix", "0.1.8.post1")
    try:
        patch_stack.index(tmp_path / "qwix.json", site, [qwix], package="qwix")
    except SystemExit as refused:
        assert "0.1.8" in str(refused) and not (tmp_path / "qwix.json").exists()
    else:
        raise AssertionError("a build without its base release was indexed")
    patch_stack.index(tmp_path / "qwix.json", site, [wheel(tmp_path, "qwix", "0.1.8")], package="qwix")
    patch_stack.index(tmp_path / "qwix.json", site, [qwix], package="qwix")
    assert qwix.name in (site / "simple" / "qwix" / "index.html").read_text()




def test_a_build_on_an_unreleased_upstream_commit_is_indexed_saying_so_without_a_base_release(tmp_path):
    """A build on an upstream commit (0.12.2.post3, patch-stack's publish `base`) has its page say beside it that
    it is built on that commit, not on a released 0.12.2, whatever upstream has done since; while upstream proves it
    has released no 0.12.2 (`unreleased`) the build needs no wheel of 0.12.2, which no index holds for a lock to pin.
    The waiver is the build's alone: another release's build beside it still needs its release's wheel, a run that
    yanks it or names it again runs, and once upstream releases 0.12.2 a build on the commit needs 0.12.2's wheel,
    its note kept."""
    site, base = tmp_path / "site", "afba2e5757" + "0" * 30
    manifest = tmp_path / "jaxlib.json"
    post3, post4 = wheel(tmp_path, "jaxlib", "0.12.2.post3"), wheel(tmp_path, "jaxlib", "0.12.2.post4")
    bases = {"0.12.2.post3": base, "0.12.2.post4": base}

    def refused(*files: Path, **given) -> str:
        try:
            patch_stack.index(manifest, site, list(files), package="jaxlib", **given)
        except SystemExit as said:
            return str(said)
        raise AssertionError("a build without its release's own wheel was indexed")

    assert "0.12.1" in refused(post3, wheel(tmp_path, "jaxlib", "0.12.1.post6"), bases=bases,
                               unreleased={"0.12.2"})
    patch_stack.index(manifest, site, [post3], package="jaxlib", bases=bases, unreleased={"0.12.2"})
    page = (site / "simple" / "jaxlib" / "index.html").read_text()
    assert f">{post3.name}</a> built on upstream jax-ml/jax commit {base}, not on a released 0.12.2<br>" in page
    patch_stack.index(manifest, site, [post3], yank=[post3.name], reason="a bad base build", package="jaxlib")
    assert 'data-yanked="a bad base build"' in (site / "simple" / "jaxlib" / "index.html").read_text()
    assert "0.12.2" in refused(post4, bases=bases)
    patch_stack.index(manifest, site, [post4, wheel(tmp_path, "jaxlib", "0.12.2")], package="jaxlib", bases=bases)
    assert f">{post4.name}</a> built on upstream jax-ml/jax commit {base}" in (
        site / "simple" / "jaxlib" / "index.html").read_text()


GH = """#!/usr/bin/env python3
# gh as release.sh calls it: a dispatch recorded with its token, the run named for it listed (gh having applied
# the caller's --jq) from the second listing after it, unless the fork says its runs never appear, and that run's
# conclusion success, unless the fork says its stage goes red; a staged release's jax wheel and its `Base:` line
# (STAGED_BASE), as the caller's --jq reads them, unless the fork says none is staged.
import json, os, sys
from pathlib import Path
state = Path(__file__).with_name("gh.json")
calls = json.loads(state.read_text()) if state.exists() else []
calls.append(sys.argv[1:])
state.write_text(json.dumps(calls))
if sys.argv[1:3] == ["run", "list"] and not os.environ.get("RUNS_NEVER_APPEAR"):
    query = sys.argv[sys.argv.index("--jq") + 1]
    dispatched = [call for call in calls if call[:2] == ["workflow", "run"]]
    listings = sum(call[:2] == ["run", "list"] for call in calls)
    token = next(arg for arg in dispatched[-1] if arg.startswith("token=")) if dispatched else ""
    if dispatched and listings >= 2 and token.removeprefix("token=") in query:
        print(7)
if sys.argv[1:3] == ["run", "view"]:
    print(os.environ.get("RUN_ENDED") or ("completed failure" if os.environ.get("STAGE_RED") else "completed success"))
if sys.argv[1:3] == ["release", "view"]:
    if os.environ.get("UNSTAGED"):
        sys.exit(print("release not found", file=sys.stderr) or 1)
    print(f"{sys.argv[3]}-py3-none-any.whl")
    print(f"Base: {os.environ.get('STAGED_BASE', '')}")
if sys.argv[1] == "api":
    if os.environ.get("STAGED"):
        sys.exit(0)
    sys.exit(print("gh: Server Error (HTTP 502)" if os.environ.get("LOOKUP_FAILS") else "gh: Not Found (HTTP 404)",
                   file=sys.stderr) or 1)
"""


# run_hooked.sh as release.sh calls it, composing where armada would: BASE's tree, each `pick:SHA` cherry-picked and
# each patch file applied as its commit (`git am -k`), the tip fetched into --into as refs/hooked/LABEL; a series
# that does not apply exits 2, as the runner does, having fetched nothing.



def isolated(tmp_path) -> dict:
    """An environment whose git reads no configuration but its own and installs no hooks or templates, and
    finds gh and sleep in tmp_path/bin first, then git where this machine has it."""
    (tmp_path / "templates").mkdir()
    git = Path(shutil.which("git") or "/usr/bin/git").parent
    return {"PATH": f"{tmp_path / 'bin'}:{git}:/usr/bin:/bin", "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TEMPLATE_DIR": str(tmp_path / "templates"),
            **{f"GIT_{who}_{what}": value for who in ("AUTHOR", "COMMITTER")
               for what, value in (("NAME", "t"), ("EMAIL", "t@example.com"))}}





def fork(tmp_path, environment):
    """A fork whose release/0.12.0.1.post39 and stack branch hold one commit, a clone of it, and branches of
    the clone's: a family's fix to carry, two families that conflict with each other, and a commit of no family
    that sets a near-miss version."""
    def run(cwd, *args):
        return subprocess.run(["git", "-C", str(cwd), *args], env=environment, check=True, capture_output=True,
                              text=True).stdout.strip()

    origin, checkout = tmp_path / "origin.git", tmp_path / "checkout"
    run(tmp_path, "init", "-q", "--bare", str(origin))
    run(tmp_path, "init", "-q", "-b", "main", str(checkout))
    (checkout / "jax").mkdir()
    (checkout / "jax" / "version.py").write_text('_release_version: str | None = "0.12.0.1.post39"\n')
    (checkout / "lax.py").write_text("one\n")
    run(checkout, "add", "-A")
    run(checkout, "commit", "-qm", "post39")
    run(checkout, "remote", "add", "origin", str(origin))
    run(checkout,"push","-q","origin","HEAD:refs/heads/release/0.12.0.1.post39")
    commits = {}
    for name, path, text in (("fix", "fix.py", "fixed\n"), ("other", "lax.py", "two\n"),
                             ("conflicting", "lax.py", "three\n"),
                             ("near", "jax/version.py", '_release_version: str | None = "0.12.0.1+post40"\n')):
        run(checkout, "checkout", "-q", "-b", name, "main")
        (checkout / path).write_text(text)
        run(checkout, "add", "-A")
        run(checkout, "commit", "-qm", name if name == "near" else f"[stack] {name}: {name}")
        commits[name] = run(checkout, "rev-parse", "HEAD")
        # On the fork, as every commit a release picks is (the runner fetches it there).
        run(checkout, "push", "-q", "origin", f"{name}:refs/heads/{name}")
    return origin, checkout, commits, run


def test_release_composes_locally_through_real_hooks_and_does_not_publish_on_conflict(
    tmp_path,
):
    env = isolated(tmp_path)
    origin, checkout, commits, run = fork(tmp_path, env)
    hook = checkout / ".git/hooks/pre-commit"
    hook.parent.mkdir(exist_ok=True)
    counter = tmp_path / "invocations"
    hook.write_text("#!/bin/sh\necho ran >> " + str(counter) + "\n")
    hook.chmod(0o755)

    def attempt(*families, built=None):
        return subprocess.run(
            [
                "bash",
                str(Path(patch_stack.__file__).with_name("release.sh")),
                str(checkout),
                "0.12.0.1.post39",
                "0.12.0.1.post40",
                "candidate",
                *[commits[k] for k in families],
            ],
            env=env | ({"BUILT_AT": built} if built else {}),
            capture_output=True,
            text=True,
        )

    refs = run(origin, "for-each-ref", "--format=%(refname) %(objectname)")
    for families in [("other", "conflicting"), ("near",)]:
        assert attempt(*families).returncode and refs == run(
            origin, "for-each-ref", "--format=%(refname) %(objectname)"
        )
        run(checkout, "reset", "--hard", "main")
    assert attempt("fix", built=run(checkout, "rev-parse", "main")).returncode != 0
    run(checkout, "reset", "--hard", "main")
    before = counter.read_text().count("ran")
    result = attempt("fix", built=commits["fix"])
    assert result.returncode == 0, result.stderr
    assert counter.read_text().count("ran") - before == 2
    assert run(checkout, "rev-parse", "release/0.12.0.1.post40") in result.stdout
    assert run(checkout, "show", "release/0.12.0.1.post40:fix.py") == "fixed"
    assert refs==run(origin,'for-each-ref','--format=%(refname) %(objectname)')




def test_a_rebase_folds_the_stack_into_a_commit_a_family_and_one_release(tmp_path, monkeypatch):
    """`rebase` carries OLD's stack onto jax-vNEW as one commit a family, each family's repairs (`fixup!`) folded
    into it in order, a family jax-vNEW holds dropped, and one release commit versioned NEW.post1 last, however many
    post releases OLD's stack grew through; onto an untagged upstream commit, the same version's next post."""
    def run(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout

    def commit(files: dict[str, str], message: str) -> None:
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        run("add", "-A")
        run("commit", "-qm", message)

    unset = "_version: str = '0.12.0'\n_release_version: str | None = None\n"
    run("init", "-q", "-b", "main")
    commit({"jax/version.py": unset, "jax/a.py": "a\n", "jax/b.py": "b\n"}, "jax 0.12.0")
    run("tag", "jax-v0.12.0")
    run("checkout", "-q", "-b", "release/0.12.0.post2")
    commit({"jax/a.py": "a fixed\n"}, "[stack] fix-a: a is fixed")
    commit({"jax/version.py": unset.replace("None = None", 'None = "0.12.0.post1"')}, "Release 0.12.0.post1: fix-a")
    commit({"jax/b.py": "b fixed\n"}, "[stack] fix-b: b is fixed")
    commit({"jax/a.py": "a fixed again\n"}, "fixup! [stack] fix-a: a is fixed")
    commit({"jax/version.py": unset.replace("None = None", 'None = "0.12.0.post2"')}, "Release 0.12.0.post2: fix-b")
    run("checkout", "-q", "main")
    commit({"jax/version.py": unset.replace("0.12.0", "0.12.1"), "jax/b.py": "b fixed\n"}, "jax 0.12.1: b fixed")
    run("tag", "jax-v0.12.1")
    monkeypatch.chdir(tmp_path)
    # A committer, as the workflow's runner configures one: a machine with no git identity (an armada vessel) has none.
    for who, value in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_COMMITTER_{who}", value)
    monkeypatch.setattr(
        patch_stack.release_identity,
        "load",
        lambda v: {"jax_base": run("rev-parse", "jax-v" + v[:6]).strip()},
    )
    hook = tmp_path / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\nexit 0\n")
    hook.chmod(0o755)

    assert patch_stack.rebase("0.12.0", "0.12.1") == 0
    subjects = run("log", "--format=%s", "jax-v0.12.1..release/0.12.1.post1").splitlines()
    assert subjects == ["Release 0.12.1.post1: the stack carried from 0.12.0 onto jax-v0.12.1, a commit a family",
                        "[stack] fix-a: a is fixed"]
    assert run("show", "release/0.12.1.post1:jax/a.py") == "a fixed again\n"
    assert '_release_version: str | None = "0.12.1.post1"' in run(
        "show", "release/0.12.1.post1:jax/version.py")
    run("checkout", "-q", "main")
    commit({"jax/c.py": "c\n"}, "jax main: c")
    assert patch_stack.rebase("0.12.1", "0.12.1", run("rev-parse", "main").strip()) == 0
    assert run("show", "release/0.12.1.post2:jax/a.py") == "a fixed again\n"
    assert run("show", "release/0.12.1.post2:jax/c.py") == "c\n" and '"0.12.1.post2"' in run(
        "show", "release/0.12.1.post2:jax/version.py")


def test_a_release_is_indexed_only_as_mains_locks_pin_it_byte_for_byte(tmp_path):
    """What patch-stack's index takes of a staged release: the wheels Dew's main pins (`pinned` of its locks), each
    whose sha256 the pin allows; a pinned wheel whose bytes differ is refused, and nothing is indexed where main
    pins no jax of the release (its pin head has not landed) (Main, 2026-11-15: post98 and post99 were indexed
    before any Dew test ran on them)."""
    jax = wheel(tmp_path, "jax", "0.12.0.1.post101")
    jaxlib = wheel(tmp_path, "jaxlib", "0.12.0.1.post101")
    unpinned = wheel(tmp_path, "jax_cuda13_plugin", "0.12.0.1.post101")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    lock = (f"jax[cuda12]==0.12.0.1.post101 ; sys_platform == 'linux' \\\n"
            f"    --hash=sha256:{digest(jax)}\n    # via dewml\n"
            f"jaxlib==0.12.0.1.post101 \\\n    --hash=sha256:{'0' * 64} \\\n    --hash=sha256:{digest(jaxlib)}\n"
            f"numpy==2.3.0 \\\n    --hash=sha256:{'1' * 64}\n")
    pins = patch_stack.pinned([lock])
    assert set(pins) == {"jax==0.12.0.1.post101", "jaxlib==0.12.0.1.post101"}
    assert patch_stack.indexable(pins, [jax, jaxlib, unpinned], "0.12.0.1.post101") == [jax, jaxlib]
    other = tmp_path / "other"
    other.mkdir()
    changed = wheel(other, "jaxlib", "0.12.0.1.post101")
    with zipfile.ZipFile(changed, "a") as archive:
        archive.writestr("changed", "bytes")
    with pytest.raises(SystemExit):
        patch_stack.indexable(pins, [jax, changed], "0.12.0.1.post101")
    with pytest.raises(SystemExit):
        patch_stack.indexable(pins, [jax], "0.12.0.1.post102")
    # Indexed as it lands: the jax version main pins while any project and version it pins is on no page of the
    # index (a version only a longer one's prefix matches is not one); its jax listed and its jaxlib not, a release
    # indexed partway, still asked; all listed, not asked again.
    def page(name: str) -> str:
        return f'<a href="https://x/{name}#sha256=0">{name}</a><br>\n'

    jaxed = page("jax-0.12.0.1.post10-py3-none-any.whl")
    assert patch_stack.unindexed(pins, {"jax": jaxed}) == ["0.12.0.1.post101"]
    jaxed += page("jax-0.12.0.1.post101-py3-none-any.whl")
    assert patch_stack.unindexed(pins, {"jax": jaxed}) == ["0.12.0.1.post101"]
    whole = {"jax": jaxed, "jaxlib": page("jaxlib-0.12.0.1.post101-cp312-cp312-manylinux_2_27_x86_64.whl")}
    assert patch_stack.unindexed(pins, whole) == []



def test_a_staging_index_states_each_wheels_core_metadata_where_it_lies_beside_it(tmp_path):
    """A staging page (`staged`) states a file's core metadata (PEP 658 and 714) where it lies beside it: an indexed
    file's at /packages (its manifest's digest), a release's wheel's as its release's FILE.metadata asset (GitHub's
    sha256 of it); a wheel with none beside it is linked without, which an installer reads from the wheel itself."""
    manifests = {"jaxlib": {"jaxlib-0.12.0.1-cp312-cp312-manylinux_2_27_x86_64.whl": {
        "sha256": "1" * 64, "metadata_sha256": "2" * 64, "requires_python": ">=3.12"}}}
    url = "https://github.com/AshishKumar4/jax/releases/download/plugin-0.12.0.1.post101"
    held, bare = (f"jaxlib-0.12.0.1.post101-cp312-cp312-manylinux_2_27_{machine}.whl"
                  for machine in ("x86_64", "aarch64"))
    assets = [{"name": name, "digest": "sha256:" + digit * 64, "browser_download_url": f"{url}/{name}"}
              for name, digit in ((held, "3"), (f"{held}.metadata", "4"), (bare, "5"))]
    prefix = patch_stack.staged(tmp_path, "0.12.0.1.post101", "https://pypi.dewml.dev", manifests, assets)[-1]
    links = {found[1]: found[0] for found in re.findall(r'(<a href="[^"]*/([^/"#]+)#[^>]*>)',
                                                        (tmp_path / prefix / "jaxlib" / "index.html").read_text())}
    indexed = links["jaxlib-0.12.0.1-cp312-cp312-manylinux_2_27_x86_64.whl"]
    assert 'data-core-metadata="sha256=' + "2" * 64 + '"' in indexed
    assert 'data-core-metadata="sha256=' + "4" * 64 + '"' in links[held]
    assert "data-core-metadata" not in links[bare] and "data-dist-info-metadata" not in links[bare]
    assert f"{held}.metadata" not in links


def test_a_staging_index_lists_the_forks_projects_alone_every_file_hashed(tmp_path):
    """A release's staging simple index (`staged`): the fork's own projects alone, each with the files the index lists
    of it (linked absolutely, their yanks kept) and the release's staged wheels at their GitHub assets with GitHub's
    sha256, every machine's (a lock resolving from it hashes them all: uv #10308); every other package left to /simple
    (a later release or yank there is seen); its path named by its content, so a rendering of other pages never lands
    under one a lock names; a non-wheel asset left out; an asset GitHub states no sha256 of refused."""
    manifests = {"jaxlib": {"jaxlib-0.12.0.1-cp312-cp312-manylinux_2_27_x86_64.whl": {
        "sha256": "1" * 64, "metadata_sha256": "2" * 64, "requires_python": ">=3.12", "yanked": "why"}},
        "dewml": {"dewml-0.2.0-py3-none-any.whl": {"sha256": "7" * 64, "metadata_sha256": "8" * 64,
                                                    "requires_python": ">=3.12"}}}
    url = "https://github.com/AshishKumar4/jax/releases/download"
    assets = [{"name": f"jaxlib-0.12.0.1.post101-cp312-cp312-manylinux_2_27_{machine}.whl",
               "digest": f"sha256:{d * 64}",
               "browser_download_url": f"{url}/plugin-0.12.0.1.post101/jaxlib-{machine}.whl"}
              for machine, d in (("x86_64", "3"), ("aarch64", "4"))]
    assets += [{"name": "debug-x86_64.tar.gz", "digest": "sha256:" + "5" * 64, "browser_download_url": f"{url}/d"},
               {"name": "jax-0.12.0.1.post101-py3-none-any.whl", "digest": "sha256:" + "6" * 64,
                "browser_download_url": f"{url}/jax-0.12.0.1.post101/jax.whl"}]
    written = patch_stack.staged(tmp_path, "0.12.0.1.post101", "https://pypi.dewml.dev", manifests, assets)
    prefix = written[-1]
    assert prefix.startswith("staging/0.12.0.1.post101/") and prefix.endswith("/simple/")
    simple = tmp_path / prefix
    jaxlib = (simple / "jaxlib" / "index.html").read_text()
    assert 'href="https://pypi.dewml.dev/packages/jaxlib/jaxlib-0.12.0.1-cp312' in jaxlib
    assert 'data-yanked="why"' in jaxlib
    assert "#sha256=" + "3" * 64 in jaxlib and "#sha256=" + "4" * 64 in jaxlib and "debug" not in jaxlib
    root = (simple / "index.html").read_text()
    assert 'href="jax/"' in root and 'href="jaxlib/"' in root and "dewml" not in root
    assert not (simple / "dewml").exists()
    again = patch_stack.staged(tmp_path / "again", "0.12.0.1.post101", "https://pypi.dewml.dev", manifests, assets)
    other = patch_stack.staged(tmp_path / "other", "0.12.0.1.post101", "https://pypi.dewml.dev", {}, assets)
    assert again[-1] == prefix and other[-1] != prefix
    with pytest.raises(SystemExit):
        patch_stack.staged(tmp_path, "0.12.0.1.post102", "https://pypi.dewml.dev", manifests,
                           [{**assets[0], "digest": None}])


def test_fixes_lists_the_manifests_fixes_by_topic_and_status():
    """`fixes` lists the manifest's fixes in its topics' order, those of a topic or a status alone where named, and
    refuses a topic or status the manifest has none of, naming those it has."""
    manifest = {"topics": [{"topic": "xla", "title": "X"}, {"topic": "pallas", "title": "P"}], "fixes": [
        {"fix": "b", "topic": "pallas", "status": "carried", "deleted_when": "upstream #2"},
        {"fix": "a", "topic": "pallas", "status": "retired", "deleted_when": "none stated"},
        {"fix": "c", "topic": "xla", "status": "carried", "deleted_when": "XLA 1234"}]}
    assert patch_stack.fixes(manifest) == [
        "xla carried c: deleted when XLA 1234", "pallas carried b: deleted when upstream #2",
        "pallas retired a: deleted when none stated"]
    assert patch_stack.fixes(manifest, topic="pallas", status="carried") == [
        "pallas carried b: deleted when upstream #2"]
    with pytest.raises(SystemExit, match="no topic 'mosaic' in the manifest: pallas, xla"):
        patch_stack.fixes(manifest, topic="mosaic")
    with pytest.raises(SystemExit, match="no status 'moved'"):
        patch_stack.fixes(manifest, status="moved")


def test_the_manifest_states_every_fix_in_one_of_its_topics():
    """The stack's own manifest: each fix in one of its topics, with a status and an exit stated."""
    manifest = json.loads(patch_stack.MANIFEST.read_text())
    topics = {entry["topic"] for entry in manifest["topics"]}
    assert len(topics) == len(manifest["topics"])
    for fix in manifest["fixes"]:
        assert fix["topic"] in topics, fix["fix"]
        assert fix["status"] in ("carried", "reworked", "moved", "retired", "withdrawn"), fix["fix"]
        assert fix["deleted_when"], fix["fix"]

