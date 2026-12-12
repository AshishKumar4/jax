"""The patch stack's choice of the release to carry next, over remotes' refs as git ls-remote lists them, and
the test files it runs, over a repository of its own."""

import json
import shutil
import subprocess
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

