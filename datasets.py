"""Fetch only the two pinned GitHub archives and authenticate every file in memory."""
import csv
import hashlib
import json
from pathlib import Path
import re
import stat
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf8"))
CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def members(label):
    with (ROOT / "config" / (label + ".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {r["member"]: (int(r["bytes"]), r["sha256"]) for r in rows}
    spec = SOURCES[label]
    require(len(rows) == len(index) == spec["members"], "Invalid member list")
    require(sum(n for n, _ in index.values()) == spec["uncompressed_bytes"], "Bad size total")
    return index


def verify_archive(path, revision, expected):
    """Normalize only the codeload root prefix. Never materialize files from the ZIP."""
    seen = set()
    root = None
    with zipfile.ZipFile(path) as archive:
        require(archive.comment == revision.encode("ascii"), "Wrong Git commit in ZIP comment")
        for info in archive.infolist():
            raw = info.filename
            parts = raw.rstrip("/").split("/")
            require("\\" not in raw and ":" not in raw and raw == info.orig_filename
                    and not any(x in ("", ".", "..") for x in parts), "Invalid ZIP member")
            require(not stat.S_ISLNK(info.external_attr >> 16), "Unexpected symbolic link")
            if root is None:
                root = parts[0]
            require(parts[0] == root, "Unexpected second ZIP prefix")
            if info.is_dir():
                continue
            name = "/".join(parts[1:])
            require(name in expected and name not in seen, "Extra or duplicate file " + name)
            size, digest = expected[name]
            require(info.file_size == size, "Wrong member size " + name)
            with archive.open(info) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            require(actual == digest, "Wrong member contents " + name)
            seen.add(name)
    require(seen == set(expected), "Missing files " + str(sorted(set(expected) - seen)))


def fetch(label, spec, path, expected):
    revision = spec["revision"]
    repo = spec["repository"]
    require(re.fullmatch("[0-9a-f]{40}", revision), "Expected full Git revision")
    require(re.fullmatch(r"[\w.-]+/[\w.-]+", repo), "Invalid GitHub repository")
    url = f"https://codeload.github.com/{repo}/zip/{revision}"
    path.parent.mkdir(exist_ok=True)
    print("Fetching", url, flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "download.zip"
        request = urllib.request.Request(url, headers={"User-Agent": "GateScope-replication"})
        with urllib.request.urlopen(request, timeout=120) as response, part.open("xb") as output:
            require(response.status == 200 and response.url == url, "Unexpected download response")
            while chunk := response.read(CHUNK):
                require(output.tell() + len(chunk) <= 256 * CHUNK, "Archive is too large")
                output.write(chunk)
        verify_archive(part, revision, expected)
        require(not path.exists(), "Refusing to replace a local archive")
        part.rename(path)


def check(download=False):
    for label, spec in SOURCES.items():
        path = ROOT / "data" / (label + ".zip")
        expected = members(label)
        if not path.exists() and download:
            fetch(label, spec, path, expected)
        else:
            require(path.is_file() and not path.is_symlink(), f"Supply data/{label}.zip or run fetch")
            verify_archive(path, spec["revision"], expected)
        print(f"{label} verified, {len(expected)} files at {spec['revision']}", flush=True)
