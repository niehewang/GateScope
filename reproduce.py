"""Portable front end. Only 'fetch' uses the network."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
STAGES = json.loads((ROOT / "config/design.json").read_text(encoding="utf8"))["stages"]
CORE = ("main", "stress", "replay", "probe")
HISTORY = ("dev", "tune", "plan", "pilot")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def release():
    with (ROOT / "SHA256SUMS").open(encoding="utf8") as f:
        records = [s.rstrip("\n").split("  ", 1) for s in f]
    require(records, "Empty release manifest")
    for sha, name in records:
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT) and path.is_file()
                and digest(path) == sha, f"Missing or changed release file {name}")
    pinned = {s for _, s in records if s.endswith(".py")}
    actual = {p.relative_to(ROOT).as_posix()
              for pattern in ("*.py", "experiments/**/*.py", "analysis/**/*.py")
              for p in ROOT.glob(pattern)}
    require(actual == pinned, "Unexpected source module in the package")
    print("Package integrity verified for", len(records), "files", flush=True)


def runtime():
    from importlib.metadata import version
    info = {"python": ".".join(str(v) for v in sys.version_info[:3])}
    for row in (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines():
        name, expected = row.split("==")
        info[name] = version(name)
        if info[name] != expected:
            print("Version differs", name, info[name], "expected", expected, flush=True)
    return info


def invoke(*args):
    subprocess.run([sys.executable, "-B", *(str(x) for x in args)], cwd=ROOT, check=True)


def hashes(folder):
    return {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}


def audit_files(stage):
    folder = WORK / stage
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf8"))
    out = folder / "out"
    require(receipt["stage"] == stage and receipt["outputs"] == hashes(out),
            f"Missing or altered output in {stage}")
    require(receipt["inputs"] == {p.name: digest(p) for p in folder.iterdir()
                                 if p.is_file() and p.name != "receipt.json"},
            f"Changed runtime source or input manifest in {stage}")
    src = ROOT / "experiments" / stage
    require(hashes(src) == {k: v for k, v in receipt["inputs"].items() if k.endswith(".py")},
            f"Run and packaged source differ in {stage}")
    return receipt


def inputs(stage, prior):
    spec = STAGES[stage]
    suffix = spec.get("subset", ".npz")
    rows = sorted((key, value) for key, value in prior["outputs"].items() if key.endswith(suffix))
    count = 34 if "subset" in spec else STAGES[spec["requires"]]["archives"]
    require(len(rows) == count, f"Unexpected upstream archive count for {stage}")
    return rows


def execute(stage, done):
    """Run a dependency once. Reuse only completed stages whose inputs still agree."""
    if stage in done:
        return done[stage]
    spec = STAGES[stage]
    previous = spec["requires"]
    rows = inputs(stage, execute(previous, done)) if previous else []
    folder = WORK / stage
    files = ROOT / "experiments" / stage
    if folder.exists():
        require((folder / "receipt.json").is_file(),
                f"Unfinished work/{stage}. Preserve it and start from a fresh package.")
        result = audit_files(stage)
        if rows:
            with (folder / "manifest.csv").open(encoding="utf8", newline="") as handle:
                require(list(csv.reader(handle)) == [list(row) for row in rows],
                        f"Upstream data changed for {stage}")
        print("Reusing verified stage", stage, flush=True)
    else:
        require(shutil.disk_usage(ROOT).free > 3_000_000_000, "At least 3 GB free required")
        print("Running", spec["label"], stage, flush=True)
        folder.mkdir(parents=True, exist_ok=False)
        for path in files.glob("*.py"):
            shutil.copyfile(path, folder / path.name)
        if rows:
            with (folder / "manifest.csv").open("x", encoding="utf8", newline="") as handle:
                csv.writer(handle, lineterminator="\n").writerows(rows)
        sources = hashes(folder)
        invoke(folder / "test.py")
        out = folder / "out"
        out.mkdir()
        invoke(ROOT / "launch.py", stage)
        require((out / spec["summary"]).is_file()
                and len(list(out.glob("*.npz"))) == spec["archives"],
                f"Stage {stage} returned incomplete outputs")
        require(sources == hashes(folder), f"Inputs changed during {stage}")
        result = dict(stage=stage, runtime=runtime(), inputs=sources, outputs=hashes(out))
        with (folder / "receipt.json").open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2)
    done[stage] = result
    return result


def main():
    commands = ["smoke", "quick", "fetch", "check-data", "history", "all", "verify",
                "summary", "deeper", "compare", *STAGES]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    cmd = parser.parse_args().command
    require(__debug__ and not os.getenv("PYTHONOPTIMIZE"), "Use Python without optimization")
    require(sys.version_info >= (3, 11), "Python 3.11 or newer is required")
    release()
    if cmd in ("fetch", "check-data"):
        import datasets
        datasets.check(download=cmd == "fetch")
        return
    print(json.dumps(runtime()), flush=True)
    if cmd == "smoke":
        invoke("smoke.py")
        invoke("analysis/verify.py")
        invoke("experiments/replay/test.py")
        return
    if cmd == "quick":
        invoke("analysis/compare.py")
        return
    if cmd in STAGES or cmd in ("history", "all"):
        import datasets
        datasets.check()
        targets = HISTORY + CORE if cmd == "all" else HISTORY if cmd == "history" else [cmd]
        completed = {}
        for target in targets:
            execute(target, completed)
        if cmd != "all":
            return
    if cmd in ("all", "verify", "summary", "deeper", "compare"):
        audit_files("main")
        invoke("analysis/verify.py", "work/main", "306")
    if cmd in ("all", "summary", "deeper"):
        invoke("analysis/summary.py", "work/main/out", "work/stats")
    if cmd in ("all", "deeper", "compare"):
        for stage in CORE[1:]:
            audit_files(stage)
    if cmd in ("all", "compare"):
        invoke("analysis/compare.py", "work")
    if cmd in ("all", "deeper"):
        invoke("analysis/deeper.py", "work", "work/stats")
    if cmd == "all":
        for table in ("paths", "unique", "cohorts"):
            invoke(f"analysis/{table}.py", "work/main/out", "work/stats")


if __name__ == "__main__":
    main()
