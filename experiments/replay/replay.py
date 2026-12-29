"""Offline replay verifier. Only this supervisor reads the saved benchmark transcript."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, B = 137, 24
GROUPS = {
    "ApacheJIT": "activemq camel cassandra flink hbase hive ignite",
    "JIRA": "activemq camel hbase hive jruby lucene wicket",
    "TeraPromise": "ant ivy jedit poi synapse xalan xerces",
    "AEEEM": "jdt lucene mylyn pde",
    "Eclipse": "eclipse",
    "NASA": "JM1 KC1 MC1 PC1 PC2 PC3 PC4 PC5",
}
NAMES = ["refit", "early", "ET", "LR", "GB", "mix5", "mix20", "mix50", "null", "monotone"]
EXPECTED = sorted(f"{g}_{p}_{SEED}_RF.npz" for g, names in GROUPS.items() for p in names.split())
AUDITS = ("source,source_sha256,scenario,alternative,cut_index,quantile,budget,requests,"
          "expected_stop,detected,accepted_index,rejected_index,trace_match,answer_match,"
          "decision_match,audit_ns,gate_roundtrip_ns").split(",")
REQUESTS = ("source,scenario,step,index,reply,recorded_index,recorded_reply,"
            "index_match,answer_match,gate_roundtrip_ns").split(",")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(payload):
    return json.dumps(payload, allow_nan=False, separators=(",", ":"))


class Worker:
    """The two trusted workers run in different processes, each over its own pipes."""
    def __init__(self, name):
        env = os.environ.copy()
        for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[v] = "1"
        self.p = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", str(HERE / name)],
            cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="ascii", errors="backslashreplace", env=env, bufsize=1,
        )

    def __enter__(self):
        return self

    def send(self, line):
        require("\n" not in line and "\r" not in line, "multiple frames")
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def receive(self):
        line = self.p.stdout.readline(4096)
        if not line:
            raise RuntimeError("worker closed its output: " + self.p.stderr.read(3000))
        require(line.endswith("\n"), "unterminated or oversized worker frame")
        return line[:-1]

    def expect(self, command, expected):
        self.send(command)
        actual = self.receive()
        require(actual == expected, f"worker state mismatch {actual!r}")

    def __exit__(self, et, ex, tb):
        try:
            if et is None:
                self.expect("QUIT", "BYE")
                require(self.p.wait(timeout=15) == 0, "worker failed on shutdown")
        finally:
            if self.p.poll() is None:
                self.p.kill()
                self.p.wait()
            for channel in (self.p.stdin, self.p.stdout, self.p.stderr):
                channel.close()


def prepare(client, gate, r, S, scores, th, seed=SEED, budget=B):
    # Deliberately disjoint input sets. Only the driver chooses configurations.
    client.expect("PREPARE " + encode(dict(r=r.tolist(), S=S.tolist(), seed=seed, B=budget)),
                  "READY")
    gate.expect("LOAD " + encode(dict(scores=scores.tolist(), th=th.tolist(), B=budget)),
                "READY")


def episode(client, gate, scenario, n, budget=B):
    """Relay a query, a single bit, then the next query. No oracle transcript here."""
    gate.expect(f"ARM {scenario}", "ARMED")
    trail, timings, seen = [], [], set()
    start = perf_counter_ns()
    client.send("RUN")
    while True:
        msg = client.receive()
        if msg.startswith("DONE "):
            duration = perf_counter_ns() - start
            result = json.loads(msg[5:])
            break
        require(re.fullmatch(r"Q (0|[1-9][0-9]*)", msg), "malformed client query")
        i = int(msg[2:])
        require(i < n and i not in seen and len(trail) < budget, "invalid auditor index")
        seen.add(i)
        tic = perf_counter_ns()
        gate.send(msg)
        bit = gate.receive()
        elapsed = perf_counter_ns() - tic
        require(bit in ("0", "1"), "non-binary gate output")
        client.send(bit)
        trail.append([i, int(bit)])
        timings.append(elapsed)
    gate.expect("END", f"COUNT {len(trail)}")
    require(isinstance(result, dict) and set(result) == {"trace", "witness", "count"},
            "unexpected auditor response")
    require(result["trace"] == trail and result["count"] == len(trail),
            "transcript differs from observed IPC")
    return trail, result["witness"], duration, timings


def verify(r, trail, pair, expected, recorded, labels, budget=B):
    """Validate identity, first evidence, witness direction and no-witness censoring."""
    require(1 <= expected <= budget + 1 and len(trail) == min(expected, budget),
            "stop count mismatch")
    recorded = np.asarray(recorded)
    require(recorded.shape == (budget,) and np.all(recorded[len(trail):] == -1),
            "trace padding mismatch")
    observed, first = {}, None
    for step, (j, bit) in enumerate(trail, start=1):
        require(type(j) is int and 0 <= j < len(r) and j not in observed, "invalid query")
        require(type(bit) is int and bit in (0, 1), "bad binary reply")
        require(recorded[step - 1] == j, f"wrong request at step {step}")
        require(labels[j] == bit, f"wrong reply at step {step}")
        # Test new pairwise conflicts directly, without rank states or posterior weights.
        if any((bit == 1 and y == 0 and r[j] <= r[k]) or
               (bit == 0 and y == 1 and r[k] <= r[j]) for k, y in observed.items()):
            if first is None:
                first = step
        observed[j] = bit
    require((first if first is not None else budget + 1) == expected,
            "first observable conflict differs from saved stop")
    if first is None:
        require(pair is None, "spurious witness")
    else:
        require(isinstance(pair, list) and len(pair) == 2 and all(type(j) is int for j in pair),
                "witness missing or malformed")
        pos, neg = pair
        require(observed.get(pos) == 1 and observed.get(neg) == 0 and r[pos] <= r[neg],
                "invalid witness indices, answers or direction")
        require(trail[-1][0] in pair and first == len(trail), "late witness")


def _load(path):
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        methods = a["methods"].tolist()
        require(methods.count("GateScope") == 1 and len(set(methods)) == len(methods),
                "expected exactly one GateScope entry")
        require(a["names"].tolist() == NAMES and np.array_equal(a["cuts"], np.arange(1, 20) / 20),
                "scenario names or cut grid changed")
        require(a["ids"].shape == (128,) and len(set(a["ids"].tolist())) == 128,
                "input index mapping is not one-to-one")
        arrays = {key: a[key] for key in ("r", "S", "scores", "th", "Y", "calls", "trace")}
    for key, shape in {"r": (128,), "S": (8, 128), "scores": (10, 128), "th": (10, 19),
                       "Y": (190, 128), "calls": (len(methods), 190),
                       "trace": (len(methods), 190, 24)}.items():
        v = arrays[key]
        require(v.shape == shape, f"shape changed for {key}")
        if key in ("r", "S", "scores", "th"):
            require(v.dtype == np.float64 and np.isfinite(v).all(), f"invalid {key}")
        elif key == "Y":
            require(v.dtype == np.bool_, "expected binary response matrix")
        else:
            require(v.dtype.kind == 'i', f"invalid {key}")
            arrays[key] = v[methods.index("GateScope")]
    require(np.array_equal(arrays["r"], arrays["scores"][8]), "registered model mismatch")
    require(np.array_equal(arrays["scores"][9], arrays["r"] ** 2), "monotone control mismatch")
    return arrays, digest


def _record(client, gate, scenario, source_name, a, digest, audits, requests):
    """Log wire traffic first. Only a verified episode receives an audit row."""
    alt, cut = divmod(scenario, 19)
    trail, pair, duration, timings = episode(client, gate, scenario, len(a["r"]))
    old, stop, labels = a["trace"][scenario], int(a["calls"][scenario]), a["Y"][scenario]
    for step, ((j, bit), ns) in enumerate(zip(trail, timings, strict=True), start=1):
        requests.writerow([source_name, scenario, step, j, bit, int(old[step-1]),
                           int(labels[j]), int(old[step-1] == j), int(labels[j] == bit), ns])
    verify(a["r"], trail, pair, stop, old, labels)
    audits.writerow([source_name, digest, scenario, NAMES[alt], cut, (cut + 1) / 20,
                     B, len(trail), stop, int(pair is not None), *(pair or ["", ""]),
                     1, 1, 1, duration, sum(timings)])
    return len(trail), int(pair is not None)


def evaluate(source_dir, outdir):
    """Verify exactly the 34 seed-137 RF contexts. The caller owns input checks and launch."""
    source = Path(source_dir).resolve(strict=True)
    dest = Path(outdir).resolve()
    require(source.is_dir() and source != dest and source not in dest.parents
            and dest not in source.parents, "separate input and output directories required")
    dest.mkdir(parents=True, exist_ok=True)
    outputs = ("requests.csv", "audits.csv", "verified.json", "failed.json")
    require(not any((dest / f).exists() for f in outputs), "refusing to overwrite a replay")
    contexts = episodes = queries = detections = 0
    source_name, scenario = None, None
    try:
        actual = sorted(p.name for p in source.glob("*_137_RF.npz"))
        require(actual == EXPECTED and len(EXPECTED) == 34, "missing or unexpected seed-137 RF file")
        with (dest / "audits.csv").open("x", newline="", encoding="utf8") as af, \
             (dest / "requests.csv").open("x", newline="", encoding="utf8") as rf, \
             Worker("auditor.py") as client, Worker("service.py") as gate:
            audits, requests = csv.writer(af), csv.writer(rf)
            audits.writerow(AUDITS)
            requests.writerow(REQUESTS)
            for source_name in actual:
                scenario = None
                path = source / source_name
                require(path.is_file() and path.resolve().parent == source, "invalid source file")
                a, digest = _load(path)
                prepare(client, gate, a["r"], a["S"], a["scores"], a["th"])
                for scenario in range(190):
                    count, detected = _record(client, gate, scenario, source_name,
                                              a, digest, audits, requests)
                    episodes += 1
                    queries += count
                    detections += detected
                af.flush()
                rf.flush()
                contexts += 1
                print("verified", source_name, contexts, "of", len(actual), flush=True)
        require(episodes == 34 * 190 and contexts == 34, "replay coverage incomplete")
        report = dict(contexts=contexts, audits=episodes, requests=queries, detections=detections,
                      seed=SEED, budget=B, reference="RF", trace_match=True, answer_match=True,
                      decision_match=True, sha256={f: hashlib.sha256((dest / f).read_bytes()).hexdigest()
                                                 for f in outputs[:2]})
        with (dest / "verified.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2)
        return report
    except BaseException as exc:
        with (dest / "failed.json").open("x", encoding="utf8") as f:
            json.dump(dict(error=repr(exc), source=source_name, scenario=scenario,
                           verified_contexts=contexts, verified_audits=episodes), f, indent=2)
        raise
