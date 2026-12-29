"""Check a clean source distribution and, optionally, local Git history.

No network access or third-party packages are required. Findings show the
kind of problem and a location, never the matched contents.
"""
import argparse
import gzip
import hashlib
import io
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "f383c4b34a1a2c5dd05dd3772bc271672351d7a2f8ac7027ea5438ba35099a53"
EXTRAS = {
    ".gitattributes", ".gitignore", ".github/workflows/checks.yml",
    "README.md", "CITATION.cff", "SECURITY.md", "SHA256SUMS",
    "docs/DESIGN.md", "docs/HISTORY.md", "docs/OUTPUTS.md",
    "docs/VALIDATION.md", "docs/theory.md", "docs/references.bib",
    "scripts/release_audit.py", "tests/test_distribution.py",
}
LIMIT = 1 << 20
EXPANDED = 12 << 20
SITES = {
    "github.com", "codeload.github.com", "doi.org", "ieeexplore.ieee.org",
    "proceedings.neurips.cc", "nowak.ece.wisc.edu", "arxiv.org", "openreview.net",
}
# Only this rule table is excluded from content matching in this file.
# BEGIN PATTERNS
RULES = {
    "P0 authentication": (
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|(?:AKIA|ASIA)[A-Z0-9]{16}"
        r"|\b(?:gh[pousr]_|github_pat_|hf_|glpat-|xox[baprs]-|sk-)[a-z0-9_-]{12,}"
        r"|\bAIza[a-z0-9_-]{30,}|\beyJ[\w-]{12,}\.[\w-]{12,}\.[\w-]{8,}"
        r"|(?:api[_-]?key|access[_-]?key|client[_-]?secret|password|passwd|cookie"
        r"|authorization|secret|token|credential|session[_-]?id)[\x22']?\s*[:=]\s*\S+"
        r"|\bbearer\s+[a-z0-9_.-]{8,}|https?://[^\s/]+:[^\s/]+@"
        r"|[?&](?:key|sig|signature|auth|access_token|token|x-amz-signature)="
    ),
    "P1 machine or path": (
        r"(?:(?<![\w])[a-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|users|mnt|volumes|root|srv|"
        r"scratch|data|private|opt|media|tmp)/(?=[a-z0-9_.-]))|\b(?:proxyjump|tailscale|ssh-rsa|"
        r"ssh-ed25519|ssh://|smb://|file://|localhost)\b|(?:^|\s)(?:ssh|scp)\s+\S"
        r"|(?:host(?:name)?|server|username|proxy)[ \t]*[:=][ \t]*\S"
        r"|\b[a-z0-9.-]+\.(?:local|internal|lan|ts\.net)\b"
        r"|^[ \t]*(?:HostName|ProxyCommand|Host)[ \t]+\S"
        r"|\b(?:drive|docs)\.google\.com|(?:drive|folder|document)[_-]?id[ :=]+\S{10,}"
        r"|\b(?:\d{1,3}\.){3}\d{1,3}\b|(?:[\da-f]{1,4}:){3,}[\da-f:]+"
    ),
    "P1 contact": r"[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
    "P2 publication": (
        r"\b(?:submitted\s+to|under[ _-]+review|target(?:ing)?[ _-]+(?:venue|journal|conference)"
        r"|reviewer[ _-]+response|rebuttal|submission|cover[ _-]+letter|manuscript[ _-]+for)\b"
        r"|(?<![a-z0-9])(?:t(?:pami|dsc|ifs|sc|se|mm|nnls|ip)|icse|icml|iclr|ase|"
        r"fse|issta|neurips(?!\.cc)|cvpr|ijcai|aaai)(?![a-z0-9])"
        r"|\btransactions\s+on\s+software\s+engineering\b|投稿|拟投|审稿|返修"
    ),
    "P2 coordination": (
        r"research[ _-]*os\b|(?:current[ _-]decision|next[ _-]action|latest[ _-]handoff|"
        r"project[ _-]state|idea[ _-]decision|experiment[ _-]execution|paper[ _-]writing)"
        r"|\b(?:handoffs?|chatgpt|codex|ai[ _-]assistant|go/no-go|gs-[a-z]+\d+|"
        r"return-to-chat|server_logs|old_versions)\b"
    ),
}
# END PATTERNS
CHECKS = [(name, re.compile(pattern, re.I | re.M)) for name, pattern in RULES.items()]
RULE_FILE = "scripts/release_audit.py"
PACKED = {f"reference/{key}.csv.gz" for key in ("paired", "probe", "stress")}


def require(condition, category):
    if not condition:
        raise ValueError(category)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def risks(text):
    """Return categories only. Paths, text and Git metadata use the same rules."""
    hits = {key for key, pattern in CHECKS if pattern.search(text)}
    for url in re.findall(r"[a-zA-Z][a-zA-Z0-9+.-]{1,12}://[a-zA-Z0-9][^\s)>\]}]+", text):
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in SITES:
            hits.add("P1 unrecognized link")
    return hits


def examine(text, label):
    findings = risks(text)
    require(not findings, f"{label} ({', '.join(sorted(findings))})")


def read_text(name, raw):
    require(len(raw) <= LIMIT, "P1 oversized file")
    if name in PACKED:
        require(raw[:4] == b"\x1f\x8b\x08\x08", "P1 unexpected compressed header")
        require(raw[10:].split(b"\0", 1)[0] in {b"paired.csv", b"stress.csv"},
                "P1 unexpected compressed name")
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as source:
            raw = source.read(EXPANDED + 1)
        require(len(raw) <= EXPANDED, "P1 expansion limit")
        # Numeric columns are repetitive. Scan all distinct field contents.
        raw = b"\n".join(sorted(set(re.split(rb"[,\r\n]", raw))))
    text = raw.decode("utf-8", errors="strict")
    require("\x00" not in text, "P1 binary file")
    if name == RULE_FILE:
        start, end = "# BEGIN " + "PATTERNS", "# END " + "PATTERNS"
        require(text.count(start) == text.count(end) == 1, "Invalid rule boundaries")
        text = text[:text.index(start)] + text[text.index(end) + len(end):]
    if name in {"config/benchmark.csv", "experiments/pilot/corpora.py"}:
        # The upstream Derby release numbers have four dotted components.
        text = re.sub(r"(?<=derby-)10\.\d\.\d\.\d(?=[_.])", "version", text)
        if name.endswith("corpora.py"):
            text = re.sub(r"(?<=')10\.\d\.\d\.\d(?=')", "version", text)
    if name in {"docs/DESIGN.md", "docs/references.bib"}:
        # Published third-party conference titles and DOI suffixes.
        text = re.sub(r"(?i)\b(?:ics[e]|aaa[i])\b", "", text)
    examine(text, name)
    return text


def contract():
    raw = (ROOT / "SHA256SUMS").read_bytes()
    require(sha(raw) == SNAPSHOT, "Unexpected scientific manifest")
    entries = dict()
    for line in raw.decode("ascii").splitlines():
        digest, path = line.split("  ", 1)
        require(path not in entries, "Duplicate member")
        entries[path] = digest
    return entries


def inventory(expected):
    """Check all files, including ignored files. Never follow links."""
    folders = {str(p).replace("\\", "/") for n in expected for p in Path(n).parents}
    seen = set()
    pending = [p for p in ROOT.iterdir() if p.name != ".git"]
    while pending:
        p = pending.pop()
        name = p.relative_to(ROOT).as_posix()
        examine(name, "path")
        require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(),
                "P1 link in source tree")
        if p.is_dir():
            require(name in folders, "P1 unexpected directory")
            pending.extend(p.iterdir())
            continue
        require(name in expected and p.is_file(), "P1 unexpected file")
        require(p.stat().st_size <= LIMIT, "P1 oversized file")
        seen.add(name)
    require(seen == expected, "Missing distribution files")


def check_tree():
    hashes = contract()
    allowed = set(hashes) | EXTRAS
    inventory(allowed)
    docs = {}
    for name in sorted(allowed):
        raw = (ROOT / name).read_bytes()
        if name in hashes:
            require(sha(raw) == hashes[name], f"Scientific content changed in {name}")
        text = read_text(name, raw)
        if name in EXTRAS:
            docs[name] = text
        if name.endswith(".md"):
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if link.startswith("https://"):
                    continue
                target = (ROOT / name).parent / unquote(link.split("#")[0])
                require(target.resolve().is_relative_to(ROOT) and target.exists(),
                        f"Broken local link in {name}")
    expected = {
        "README.md": ["GateScope", "reproduce.py quick", "reproduce.py smoke",
                      "No software license has been specified", "SECURITY.md", "CITATION.cff",
                      "Hewang Nie", "Xuemei Yuan", "docs/DESIGN.md"],
        "CITATION.cff": ["cff-version: 1.2.0", "title: GateScope", "type: software",
                         "family-names: Nie", "family-names: Yuan", "given-names: Hewang",
                         "given-names: Xuemei"],
        "SECURITY.md": ["private", "synthetic"],
        ".gitignore": ["/work/", "/data/", "__pycache__/", ".env", "*.pem", "*.key"],
        ".github/workflows/checks.yml": [
            'python-version: "3.12.1"', "fetch-depth: 0", "contents: read",
            "persist-credentials: false", "compileall", "unittest discover",
            "reproduce.py smoke", "reproduce.py quick", "release_audit.py --history",
        ],
    }
    for name, fragments in expected.items():
        require(all(item in docs[name] for item in fragments), f"Incomplete {name}")
    require(not re.search(r"(?im)^\s*license(?:-url)?:", docs["CITATION.cff"]),
            "Unexpected software terms")
    print(f"Clean distribution: {len(allowed)} files, {len(hashes)} scientific hashes.")
    return allowed


def git(*args):
    result = subprocess.run(["git", "--no-replace-objects", *args], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    require(result.returncode == 0, "Git inspection failed")
    return result.stdout


def metadata(raw):
    # GitHub privacy aliases may appear in commit and tag identities.
    text = raw.decode("utf8")
    text = re.sub(r"(?i)(?:[\w.+-]+@users\.noreply\.github\.com|noreply@github\.com)\b",
                  "[masked]", text)
    examine(text, "Git metadata")


def history(allowed):
    require((ROOT / ".git").exists(), "History needs a Git checkout at this root")
    require(git("rev-parse", "--is-shallow-repository").strip() == b"false",
            "History needs a complete checkout")
    refs = git("for-each-ref", "--format=%(refname) %(objecttype) %(objectname)")
    metadata(refs)
    for row in refs.splitlines():
        _, typ, oid = row.decode().rsplit(" ", 2)
        while typ == "tag":
            content = git("cat-file", "tag", oid)
            metadata(content)
            oid = content.splitlines()[0].split()[1].decode()
            typ = git("cat-file", "-t", oid).decode().strip()
        require(typ == "commit", "Unexpected ref type")
    commits = git("rev-list", "--all", "HEAD").decode().splitlines()
    require(bool(commits), "No commits to inspect")
    seen = set()
    for commit in commits:
        metadata(git("cat-file", "commit", commit))
        for entry in git("ls-tree", "-r", "-z", commit).split(b"\0"):
            if not entry:
                continue
            info, path = entry.split(b"\t", 1)
            mode, typ, oid = info.decode().split()
            name = path.decode("utf8")
            examine(name, "historical path")
            require(name in allowed and mode in {"100644", "100755"} and typ == "blob",
                    "P1 unexpected historical path or type")
            if (name, oid) not in seen:
                require(int(git("cat-file", "-s", oid)) <= LIMIT, "P1 oversized Git blob")
                read_text(name, git("cat-file", "blob", oid))
                seen.add((name, oid))
    print(f"Local history: {len(commits)} commits, {len(seen)} distinct path/blob pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="also inspect complete local history")
    args = parser.parse_args()
    try:
        approved = check_tree()
        if args.history:
            history(approved)
    except (OSError, EOFError, UnicodeError):
        sys.exit("Cannot safely read a distribution member or Git object.")
    except ValueError as problem:
        sys.exit(f"Check failed: {problem}")
