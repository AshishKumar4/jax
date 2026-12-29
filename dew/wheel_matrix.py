"""Build each Linux native wheel once, in the same Bazel invocation as its siblings.

A hosted runner builds one matrix cell. On a dedicated Linux builder the same cells
run side by side, each with its own persistent output base and JAX configuration.
Bazel keys shared actions by their inputs even when the wheel version changes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time


HOSTED_SECONDS = 19_800
"""What a hosted cell's Bazel build may take: GitHub ends a job at six hours and keeps none of it, and this one's cache
is what its next run goes on from."""
CUT = 124
"""This program's exit where a build took longer, as `timeout`'s."""


@dataclass(frozen=True)
class Cell:
    python: str
    cuda: str
    wheels: tuple[str, ...]

    @property
    def abi(self) -> str:
        return f"cp{self.python.replace('.', '')}"

    @property
    def name(self) -> str:
        return f"{'pjrt' if self.wheels == ('jax-cuda-pjrt',) else self.abi}-cuda{self.cuda}"

    def filenames(self, version: str, machine: str) -> list[str]:
        abi = self.abi
        files = []
        for wheel in self.wheels:
            name = wheel.replace("cuda", f"cuda{self.cuda}").replace("-", "_")
            tag = "py3-none" if wheel.endswith("-pjrt") else f"{abi}-{abi}"
            files.append(f"{name}-{version}-{tag}-manylinux_2_27_{machine}.whl")
        return files


def matrix(pythons: list[str], cudas: list[str], *, cpu: bool = False) -> list[Cell]:
    """A machine's cells, each of two wheels at most. The PJRT plugin names no Python: it goes with the first one's CUDA
    plugin, but where that cell builds jaxlib too it has a cell of its own, which lends and borrows actions as its
    CUDA's others do. The one cell of three wheels took 9 to 10 minutes of a release where those of two take 5 or 6."""
    cells = []
    for py in pythons:
        for cu in cudas:
            wheels = ["jaxlib"] if cu == cudas[0] else []
            if not cpu:
                wheels.append("jax-cuda-plugin")
                if py == pythons[0]:
                    if "jaxlib" in wheels:
                        cells.append(Cell(py, cu, ("jax-cuda-pjrt",)))
                    else:
                        wheels.append("jax-cuda-pjrt")
            if wheels:
                cells.append(Cell(py, cu, tuple(wheels)))
    return cells


def pruned(disk: Path, record: Path, began: float) -> None:
    """Bazel's disk cache at DISK left what the build that BEGAN then stands on: the blobs RECORD names, its action
    cache's directory after it, and those it wrote or read, which Bazel touches; and the results that name no other. A
    cell's snapshot grew with each source it had built, by some 300 MB for two releases', and each cell downloads its
    own. The record holds the digest of each output left in the cache as its length, 32, and its bytes
    (MetadataDigestUtils), what else in it reads so naming no blob, but none of an action run here, whose outputs
    are files: a build with no snapshot to begin from leaves a record that names no blob, and such a record tells
    against none. Its dump prints every header of every compile beside them, for minutes."""
    held = b"".join(path.read_bytes() for path in record.iterdir())
    named = {found[1].hex() for found in re.finditer(rb"\x20(?=(.{32}))", held, re.DOTALL)}
    blobs = {path.name: path for path in (disk / "cas").rglob("*") if path.is_file()}
    told = not named.isdisjoint(blobs)
    kept = {name for name, path in blobs.items() if not told or name in named or path.stat().st_mtime >= began}
    for name in blobs.keys() - kept:
        blobs[name].unlink()
    # Bazel stores no empty blob, which nearly every result names.
    present = kept | {hashlib.sha256().hexdigest()}
    for path in [path for path in (disk / "ac").rglob("*") if path.is_file()]:
        if not {digest.decode() for digest in re.findall(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", path.read_bytes())
                } <= present:
            path.unlink()
    print(f"{len(kept)} of {len(blobs)} cached blobs are this build's", flush=True)


def recorded(base: Path, record: Path) -> None:
    """RECORD left what the output base at BASE knows of the actions that filled it and no cache holds: Bazel's action
    cache, without which it hashes each action's whole input tree to ask the disk cache for it, and the links and the
    directories among its outputs. Bazel makes an output's directory as it runs the action, not as its action cache
    answers for it, and a link made again to an output whose directory is missing is a dangling one to it
    (bazelbuild/bazel#32453)."""
    kept = subprocess.check_output(["find", "action_cache", "execroot/_main/bazel-out", "(", "-type", "l", "-o",
                                    "-type", "d", "-o", "-path", "action_cache/*", "-type", "f", ")", "-print0"], cwd=base)
    subprocess.run(["tar", "--no-recursion", "--null", "--files-from=-", "-cf", record], cwd=base, input=kept,
                   check=True)


def moved(held: Path, to: Path) -> None:
    """The directory HELD, where there is one, in TO's place."""
    if held.exists():
        shutil.rmtree(to, ignore_errors=True)
        held.rename(to)


SMALL, LARGE = 1 << 20, 1 << 29


def readable(listed: str, external: Path) -> set[Path]:
    """The files under EXTERNAL that LISTED names, `bazel cquery`'s labels of a build's source files."""
    return {external / repo / package / name
            for repo, package, name in re.findall(r"^@@([^/\s]+)//([^:\s]*):(\S+) \(null\)$", listed, re.MULTILINE)}


def trimmed(external: Path, needed: set[Path], aside: Path) -> None:
    """The repositories under EXTERNAL left as a snapshot keeps them. One over `LARGE` goes without its files over `SMALL`
    that are none of NEEDED nor lead to one, as the static twins of CUDA's libraries are, and where it is as large still,
    as LLVM's is, goes whole with its marker: it takes as long to unpack from a snapshot as from its own archive. What goes
    is moved to ASIDE, on the same disk, as deleting it takes the release's time and the machine is not kept."""
    aside.mkdir()
    held = {path.resolve() for path in needed}
    for repo in [path for path in external.iterdir() if path.is_dir() and not path.is_symlink()]:
        files = {path: path.stat().st_size for path in repo.rglob("*") if path.is_file() and not path.is_symlink()}
        if (whole := sum(files.values())) <= LARGE:
            continue
        for path in [path for path, size in files.items() if size > SMALL and path not in held]:
            path.rename(aside / f"{len(files)} of {repo.name}")
            del files[path]
        if (left := sum(files.values())) > LARGE:
            repo.rename(aside / repo.name)
            (external / f"@{repo.name}.marker").unlink()
            left = 0
        print(f"{repo.name}: {left >> 20} of {whole >> 20} MB kept", flush=True)


def build(cell: Cell, tree: Path, out: Path, version: str, jobs: int, options: list[str],
          snapshot: Path | None = None) -> int:
    """`cell`'s wheels. SNAPSHOT is the disk cache a hosted cell restores on an empty machine and keeps for the next.
    What an output base that outlives its build knows of the actions that filled it goes with it (`recorded`). Its
    action cache names each output the build stands on by its digest: the disk cache keeps those alone (`pruned`).
    Beside SNAPSHOT, `repos` holds the repositories the last build fetched, each with the marker by which Bazel tells
    whether it is still the one asked for, and is left holding this one's as the next build is to find them (`trimmed`); one
    is fetched again where the wheels come to read a file it was left without. A cell spent 200 of its 350 seconds
    unpacking the same archives each time.
    Past `HOSTED_SECONDS` such a build is cut (`subprocess.TimeoutExpired`), its actions left in SNAPSHOT."""
    machine = platform.machine()
    began, started = time.time(), time.monotonic()
    path = tree.parent / cell.name
    # Each configure writes .jax_configure.bazelrc and bazel-bin in its own workspace.
    if path.exists():
        shutil.rmtree(path)
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(path), "HEAD"], cwd=tree, check=True)
    shutil.copyfile(tree / "jax/version.py", path / "jax/version.py")
    bazel = os.environ["DEW_BAZEL"]
    config = f"ci_linux_{machine}"
    gpu = cell.wheels != ("jaxlib",)
    repos = snapshot and snapshot.with_name("repos")
    if gpu:
        config += "_cuda" + cell.cuda
    log = out / f"plugin-{cell.name}.log"
    with log.open("w") as output:
        def run(*args: str, timeout: float | None = None) -> None:
            subprocess.run(args, check=True, cwd=path, stdout=output, stderr=subprocess.STDOUT, timeout=timeout)

        try:
            # Let the pinned JAX configure its hermetic toolchains, then ask Bazel for all
            # targets together. build.py's ordinary loop waits for one wheel before the next.
            run(sys.executable, "build/build.py", "build", "--configure_only", f"--bazel_path={bazel}",
                f"--wheels={','.join(cell.wheels)}", f"--cuda_major_version={cell.cuda}",
                f"--python_version={cell.python}", f"--bazel_options=--config={config}",
                *(f"--bazel_options={option}" for option in options))
            if snapshot:
                base = subprocess.check_output([bazel, "info", "output_base"], cwd=path, stderr=output, text=True).strip()
                if (record := snapshot / "output_base.tar").exists():
                    subprocess.run(["tar", "-xf", record, "-C", base], check=True)
                moved(repos, Path(base, "external"))
            targets = ["//jaxlib/tools:" + name.replace("cuda", f"cuda{cell.cuda}").replace("-", "_") + "_wheel"
                       for name in cell.wheels]
            settings = [f"--repo_env=HERMETIC_PYTHON_VERSION={cell.python}",
                        *(["--config=cuda_libraries_from_stubs"] if gpu else [])]
            if snapshot:
                # The analysis is the build's own, which takes it up where this leaves it.
                needed = readable(subprocess.check_output(
                    [bazel, "cquery", *settings, f"kind('source file', deps({' + '.join(targets)}))"],
                    cwd=path, stderr=output, text=True), Path(base, "external"))
                for repo in sorted({each.relative_to(Path(base, "external")).parts[0] for each in needed if not each.exists()}):
                    run(bazel, "fetch", "--force", *settings, f"--repo=@@{repo}")
            run(bazel, "build", f"--jobs={jobs}", *settings, f"--profile={out / f'profile-{cell.name}.gz'}", *targets,
                timeout=HOSTED_SECONDS if snapshot else None)
            for name in cell.filenames(version, machine):
                shutil.copyfile(path / "bazel-bin/jaxlib/tools/dist" / name, out / "dist" / name)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            print("\n".join(log.read_text(errors="replace").splitlines()[-60:]), file=sys.stderr)
            raise
        finally:
            status = subprocess.run([bazel, "shutdown"], cwd=path, stdout=output, stderr=subprocess.STDOUT)
            if status.returncode:
                print(f"{cell.name}: Bazel shutdown returned {status.returncode}, see {log}", file=sys.stderr)
            shutil.rmtree(path)
    if snapshot:
        trimmed(Path(base, "external"), needed, Path(base, "external.aside"))
        moved(Path(base, "external"), repos)
        pruned(snapshot, Path(base, "action_cache"), began)
        recorded(Path(base), record)
    elapsed = round(time.monotonic() - started)
    print(f"{cell.name} completed in {elapsed}s", flush=True)
    for line in log.read_text(errors="replace").splitlines():
        if " processes:" in line or "Elapsed time:" in line:
            print(line, flush=True)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pythons")
    parser.add_argument("cudas")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--cell")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--machine")
    parser.add_argument("--version")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--suffix")
    parser.add_argument("--cache")
    args = parser.parse_args()
    pythons, cudas = args.pythons.split(), args.cudas.split()
    for values, match in ((pythons, r"3\.1\d"), (cudas, r"1\d")):
        if not values or len(set(values)) != len(values) or not all(re.fullmatch(match, v) for v in values):
            parser.error(f"invalid matrix dimension: {values}")
    only = os.environ.get("DEW_PLUGIN_WHEELS")
    if only not in (None, "jaxlib"):
        parser.error(f"unknown wheel selection {only}")
    cells = matrix(pythons, cudas, cpu=only == "jaxlib")
    if args.matrix:
        print(json.dumps({"cell": [cell.name for cell in cells]}))
        return
    if args.verify:
        expected = {name for cell in cells for name in cell.filenames(args.version, args.machine)}
        got = {path.name for path in args.verify.glob("*.whl")}
        if expected != got:
            parser.error(f"incomplete native matrix: missing {expected - got}, unexpected {got - expected}")
        return
    if args.cell:
        cells = [cell for cell in cells if cell.name == args.cell]
        if not cells:
            parser.error(f"no cell {args.cell} in this matrix")
    tree, out = Path.cwd(), args.out.resolve()
    hosted = os.environ.get("DEW_PUBLIC_CACHE") == "1" and bool(args.cell)
    opts = [f"--disk_cache={args.cache}", "--repo_env=ML_WHEEL_TYPE=release",
            f"--repo_env=ML_WHEEL_VERSION_SUFFIX={args.suffix}"]
    if os.environ.get("DEW_PUBLIC_CACHE") == "1":
        opts.extend(["--config=public_cache", "--remote_download_toplevel"])
        if hosted:
            # The hosted builder publishes its wheels as release assets. Keeping another
            # copy in the shared compiler cache would rewrite every snapshot on a version bump.
            opts.append("--modify_execution_info=^BuildJaxWheel$=+no-cache")
            # Each repository in the output base itself, where `build` keeps it, and no link to a cache beside it.
            opts.append("--repo_contents_cache=")
    else:
        opts.append("--remote_cache=")
    if os.environ.get("DEW_PLUGIN_DEBUG") == "1":
        opts.extend(["--copt=-g1", "--strip=never", "--linkopt=-Wl,--build-id"])
    cores = len(os.sched_getaffinity(0))
    workers = min(len(cells), cores)
    with ThreadPoolExecutor(workers) as pool, (out / "builds.tsv").open("w") as log:
        print("python\tcuda\tseconds\texit", file=log)
        builds = {cell: pool.submit(build, cell, tree, out, args.version, cores // workers, opts,
                                    Path(args.cache) if hosted else None) for cell in cells}
        for cell, result in builds.items():
            try:
                print(cell.python, cell.cuda, result.result(), 0, sep="\t", file=log, flush=True)
            except subprocess.TimeoutExpired:
                sys.exit(CUT)


if __name__ == "__main__":
    main()
