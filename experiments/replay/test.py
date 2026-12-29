"""Synthetic controls only. Never reads benchmark data, transcripts or measurements."""
import os
import sys
sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import importlib.util
import io
import json
import numpy as np

from auditor import audit
from replay import (Worker, prepare, verify, evaluate, _load, _record,
                    NAMES, EXPECTED, AUDITS, REQUESTS)


class ObservedWorker(Worker):
    def __init__(self, name):
        super().__init__(name)
        self.incoming = []

    def send(self, line):
        self.incoming.append(line)
        super().send(line)


def benchmark():
    here = Path(__file__).resolve().parent
    source = here.parent / "main" / "planner.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "1d114914870dd44299afd37cac4aced2b0d817796f50ec829953a169d0eaa123":
        raise ValueError("wrong reference planner")
    spec = importlib.util.spec_from_file_location("reference_planner", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.search


def should_reject(f, *args):
    try:
        f(*args)
    except (ValueError, RuntimeError):
        return
    raise AssertionError(f"invalid input passed {f}")


def main():
    if not __debug__:
        raise RuntimeError("do not disable checks")
    search = benchmark()
    rows = 0
    # Exhaustive monotonicity and first-conflict checks on hand-constructed tied scores.
    for r in [np.arange(6, dtype=float), np.arange(6, dtype=float) // 2, np.ones(6)]:
        S = np.stack([r, r[::-1]])
        Y = np.asarray(list(product([False, True], repeat=6)))
        calls, trace = search(r, S, Y, .85, .22, 1, 6, 137, "joint", 3)
        for y, stop, expected in zip(Y, calls, trace, strict=True):
            observed = []
            def ask(j):
                observed.append(j)
                return int(y[j])
            result = audit(r, S, ask, B=6)
            assert observed == expected[expected >= 0].tolist()
            assert len(observed) == result["count"]
            verify(r, result["trace"], result["witness"], stop, expected, y, 6)
            feasible = any(np.array_equal(y, r >= t) for t in (*r, np.inf))
            assert feasible == (result["witness"] is None)
            rows += 1
    should_reject(lambda: audit(r, S, lambda i: "1", B=6))
    should_reject(lambda: audit(r, S, lambda i: 2, B=6))
    should_reject(lambda: audit(r, S, lambda i: np.array([1]), B=6))

    # Corrupt exactly one property at a time. Include a witness on the final query.
    r = np.array([.3, .3, .7])
    y = np.array([True, False, True])
    t = [[0, 1], [1, 0]]
    verify(r, t, [0, 1], 2, [0, 1], y, 2)
    for args in [
        (t, [1, 0], 2, [0, 1], y), (t, None, 2, [0, 1], y),
        (t, [0, 1], 3, [0, 1], y), (t, [0, 1], 2, [1, 0], y),
        (t, [0, 1], 2, [0, 1], ~y), ([[0, 1], [0, 1]], None, 3, [0, 0], y)
    ]:
        should_reject(verify, r, *args, 2)
    should_reject(verify, r, t, [0, 1], 2, [0, 1, 2], y, 3)
    should_reject(verify, r, t + [[2, 1]], [0, 1], 3, [0, 1, 2], y, 3)
    verify(r, [[0, 1], [2, 1]], None, 3, [0, 2], y, 2)  # conflict remains unobserved

    # Full-dimensional fixture uses only synthetic arithmetic and a synthetic score bank.
    rng = np.random.default_rng(731)
    n = 128
    r = np.round(rng.random(n), 2)
    S = rng.random((8, n))
    scores = np.vstack([rng.random((4, n)), np.zeros(n), np.ones(n), r[::-1],
                        np.roll(r, 1), r, r ** 2])
    cuts = np.arange(1, 20) / 20
    th = np.tile(cuts, (len(scores), 1))
    Y = (scores[:, None, :] >= th[:, :, None]).reshape(190, n)
    calls, trace = search(r, S, Y, .85, .22, 1, 24, 137, "joint", 3)
    assert np.any(calls <= 24) and np.any(calls == 25)
    with ObservedWorker("auditor.py") as client, ObservedWorker("service.py") as gate:
        assert client.p.pid != gate.p.pid and os.getpid() not in (client.p.pid, gate.p.pid)
        prepare(client, gate, r, S, scores, th)
        assert client.incoming[0].startswith("PREPARE ") and gate.incoming[0].startswith("LOAD ")
        assert json.loads(client.incoming[0][8:]) == dict(r=r.tolist(), S=S.tolist(), B=24, seed=137)
        assert json.loads(gate.incoming[0][5:]) == dict(scores=scores.tolist(), th=th.tolist(), B=24)
        data = dict(r=r, Y=Y, trace=trace, calls=calls)
        af, rf = io.StringIO(), io.StringIO()
        aw, rw = csv.writer(af), csv.writer(rf)
        aw.writerow(AUDITS)
        rw.writerow(REQUESTS)
        for case in range(190):
            client.incoming.clear()
            gate.incoming.clear()
            count, detected = _record(client, gate, case, "toy.npz", data, "toy", aw, rw)
            ids = trace[case][trace[case] >= 0]
            assert count == len(ids) and detected == (calls[case] <= 24)
            assert client.incoming == ["RUN"] + [str(int(Y[case, j])) for j in ids]
            assert gate.incoming == [f"ARM {case}"] + [f"Q {j}" for j in ids] + ["END"]
        af.seek(0)
        rf.seek(0)
        requests = iter(csv.DictReader(rf))
        for case, row in zip(range(190), csv.DictReader(af), strict=True):
            ids = trace[case][trace[case] >= 0]
            ns = 0
            assert int(row["requests"]) == len(ids) and int(row["scenario"]) == case
            assert int(row["expected_stop"]) == calls[case]
            assert int(row["detected"]) == (calls[case] <= 24)
            assert row["trace_match"] == row["answer_match"] == row["decision_match"] == "1"
            for step, j in enumerate(ids, start=1):
                q = next(requests)
                assert int(q["scenario"]) == case and int(q["step"]) == step
                assert int(q["index"]) == int(q["recorded_index"]) == j
                assert int(q["reply"]) == int(q["recorded_reply"]) == Y[case, j]
                assert q["index_match"] == q["answer_match"] == "1"
                ns += int(q["gate_roundtrip_ns"])
            assert ns == int(row["gate_roundtrip_ns"]) <= int(row["audit_ns"])
        assert next(requests, None) is None
        # Wrong saved labels cannot change queries. A failed verification leaves no audit row.
        before = af.getvalue()
        should_reject(_record, client, gate, 0, "wrong.npz", {**data, "Y": ~Y}, "toy", aw, rw)
        assert af.getvalue() == before
        # Switch configuration and check that tie scores use >= and no state survives.
        prepare(client, gate, r[:2], S[:, :2], np.array([[.5, .49]]), np.array([[.5]]), budget=2)
        gate.expect("ARM 0", "ARMED")
        gate.expect("Q 0", "1")
        gate.expect("Q 1", "0")
        gate.expect("END", "COUNT 2")
    # An auditor cannot be configured using private fields. An endpoint refuses duplicates.
    def leak():
        with Worker("auditor.py") as client:
            client.expect('PREPARE {"r":[],"S":[],"seed":137,"B":2,"Y":[]}', "READY")
    def invalid_query(j, budget):
        with Worker("service.py") as gate:
            gate.expect("LOAD " + json.dumps(dict(scores=[[0, 1]], th=[[.5]], B=budget)), "READY")
            gate.expect("ARM 0", "ARMED")
            gate.expect("Q 1", "1")
            gate.send(f"Q {j}")
            frame = gate.receive()
            raise AssertionError(f"invalid query got a response {frame}")
    should_reject(leak)
    for j, budget in [(1, 2), (0, 1), (-1, 2), (2, 2)]:
        should_reject(invalid_query, j, budget)
    # Verify a fresh synthetic file and the driver's stop on incomplete/incorrect inputs.
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        d = Path(tmp)
        src = d / "fixture"
        src.mkdir()
        f = src / "toy.npz"
        entry = dict(r=r, S=S, scores=scores, th=th, Y=Y, cuts=cuts,
                     names=np.array(NAMES), methods=["GateScope"], ids=np.arange(n).astype(str),
                     calls=calls[None, :].astype(np.int16), trace=trace[None, :].astype(np.int16))
        np.savez_compressed(f, **entry)
        data, digest = _load(f)
        assert np.array_equal(data["trace"], trace) and len(digest) == 64
        entry["names"] = entry["names"][::-1]
        np.savez_compressed(f, **entry)
        should_reject(_load, f)
        assert len(EXPECTED) == len(set(EXPECTED)) == 34
        should_reject(evaluate, src, d / "out")
        assert json.loads((d / "out" / "failed.json").read_text())["verified_audits"] == 0
        assert not (d / "out" / "verified.json").exists()
        should_reject(evaluate, src, d / "out")
    print(f"Artificial fixtures only. {rows} exhaustive six-input cases and 190 subprocess "
          "cases matched all queries, replies, first conflicts and stops. Tie, negative, "
          "wire contents, CSV rows, process separation, source identity and refusal checks passed.")


if __name__ == "__main__":
    main()
