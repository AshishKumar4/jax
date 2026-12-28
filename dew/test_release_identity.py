import hashlib
import json
from urllib.error import HTTPError

import pytest
import release_identity

VERSION = "0.12.2.post9"


def test_a_release_is_complete_where_it_serves_every_wheel_its_builders_receipts_name(monkeypatch):
    """Both machines' receipts together name a release's wheels: a machine not attached yet, a wheel no receipt
    names, one still uploading, one without its metadata and a version never released are each incomplete, and other
    bytes an error."""
    names = sorted(release_identity.wheels(VERSION))
    files = {name: name.encode() for name in names}
    for machine in release_identity.MACHINES:
        own = [name for name in names if machine in name or (machine == "x86_64" and name.startswith("jax-"))]
        files[f"wheels-{machine}-py3.12-3.13-3.14.sha256"] = "".join(
            f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in own).encode()
    files.update({f"{name}.metadata": b"Name: jax" for name in names})
    served = dict(files)
    uploading = set()

    def fetched(url):
        if not url.startswith("https://api.github.com/"):
            return served[url]
        if not url.endswith("/tags/plugin-" + VERSION):
            raise HTTPError(url, 404, "Not Found", None, None)
        return json.dumps({"assets": [
            {"name": name, "state": "open" if name in uploading else "uploaded", "browser_download_url": name,
             "digest": "sha256:" + hashlib.sha256(data).hexdigest()} for name, data in served.items()]}).encode()

    monkeypatch.setattr(release_identity, "fetched", fetched)
    assert len(names) == 23 and release_identity.complete(VERSION)
    assert not release_identity.complete("0.12.2.post10")
    arm = "jaxlib-0.12.2.post9-cp313-cp313-manylinux_2_27_aarch64.whl"
    uploading.add(arm)
    assert not release_identity.complete(VERSION)
    uploading.clear()
    for missing in (arm, f"{arm}.metadata", "wheels-aarch64-py3.12-3.13-3.14.sha256"):
        del served[missing]
        assert not release_identity.complete(VERSION)
        served[missing] = files[missing]
    served[arm] = b"another build"
    with pytest.raises(ValueError, match="cp313"):
        release_identity.complete(VERSION)
