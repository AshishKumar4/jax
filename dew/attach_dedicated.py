"""Attach verified build-node bytes to an immutable fork release. No build on Actions."""

import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request


REPO = "AshishKumar4/jax"
BASE = "https://api.github.com/repos/" + REPO
HEAD = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "jax-native-release",
    "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
}


def metadata(method, path, body=None):
    url = path if path.startswith("https://") else BASE + path
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers=HEAD,
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def digest(stream):
    h = hashlib.sha256()
    n = 0
    while block := stream.read(1048576):
        h.update(block)
        n += len(block)
    return h.hexdigest(), n


def publish(rel, path, sha, size):
    existing = {
        row["name"]: row
        for row in metadata("GET", f"/releases/{rel['id']}/assets?per_page=100")
    }
    if path.name in existing:
        asset = existing[path.name]
        if (asset["digest"], asset["size"]) != ("sha256:" + sha, size):
            raise ValueError(f"{path.name}: refusing to overwrite")
    else:
        dest = urllib.parse.urlsplit(rel["upload_url"].split("{")[0])
        query = urllib.parse.urlencode({"name": path.name})
        conn = http.client.HTTPSConnection(dest.hostname, timeout=600)
        with path.open("rb") as src:
            conn.request(
                "POST",
                dest.path + "?" + query,
                body=src,
                headers={
                    **HEAD,
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(size),
                },
            )
            ans = conn.getresponse()
            data = ans.read()
            conn.close()
        if ans.status != 201:
            raise RuntimeError(
                f"{path.name}: upload returned {ans.status}, {data[:120]!r}"
            )
        asset = json.loads(data)
    if (asset.get("digest"), asset["size"]) != ("sha256:" + sha, size):
        raise ValueError(f"{path.name}: release digest/size mismatch")
    with urllib.request.urlopen(asset["browser_download_url"], timeout=300) as rd:
        if digest(rd) != (sha, size):
            raise ValueError(f"{path.name}: public readback mismatch")
    print("verified", path.name, size, sha, flush=True)


def main():
    version = os.environ["VERSION"]
    arch = os.environ["ARCH"]
    source = os.environ["NATIVE_SOURCE"]
    host = os.environ["SOURCE_HOST"]
    if (
        not re.fullmatch(r"\d+(\.\d+){2}(\.post\d+)?", version)
        or arch not in ("x86_64", "aarch64")
        or not re.fullmatch("[0-9a-f]{40}", source)
    ):
        raise ValueError("invalid release identity")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", host):
        raise ValueError("invalid build host")
    tag = "plugin-" + version
    ref = metadata("GET", "/git/ref/tags/" + tag)
    obj = ref["object"]
    if obj["type"] == "tag":
        obj = metadata("GET", "/git/tags/" + obj["sha"])["object"]
    if obj["type"] != "commit" or obj["sha"] != source:
        raise ValueError("build source does not match native release tag")
    try:
        rel = metadata("GET", "/releases/tags/" + tag)
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
        rel = metadata(
            "POST",
            "/releases",
            {
                "tag_name": tag,
                "target_commitish": source,
                "name": tag,
                "body": "Native artifacts from dedicated Dew build nodes, individually SHA-256 verified.",
            },
        )
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as space:
        root = Path(space)
        key = root / "key"
        key.write_text(os.environ.pop("RELEASE_SOURCE_KEY") + "\n")
        key.chmod(0o600)
        known = root / "known"
        known.write_text(host + " " + os.environ["HOST_KEY"] + "\n")
        ssh = [
            "ssh",
            "-T",
            "-i",
            str(key),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "UserKnownHostsFile=" + str(known),
            "ubuntu@" + host,
        ]
        manifest = json.loads(subprocess.check_output([*ssh, "manifest"], timeout=60))
        expected = os.environ["MANIFEST_SHA"]
        if (
            hashlib.sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            != expected
        ):
            raise ValueError("manifest changed")
        if (
            manifest["source"] != source
            or manifest["arch"] != arch
            or manifest["version"] != version
        ):
            raise ValueError("manifest identity mismatch")
        names = set()
        for item in manifest["assets"]:
            name = item["name"]
            sha = item["sha256"]
            size = item["size"]
            if (
                name in names
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name)
                or not re.fullmatch("[a-f0-9]{64}", sha)
                or size <= 0
            ):
                raise ValueError("invalid asset")
            names.add(name)
            path = root / name
            with path.open("wb") as dst:
                subprocess.run(
                    [*ssh, "asset", name], stdout=dst, check=True, timeout=600
                )
            with path.open("rb") as src:
                if digest(src) != (sha, size):
                    raise ValueError(f"{name}: source differs from manifest")
            publish(rel, path, sha, size)
            path.unlink()


if __name__ == "__main__":
    main()
