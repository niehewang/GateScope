"""Rebuild headline estimates from compact tables and compare fresh trajectories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
DESIGN = json.loads((ROOT / "config/design.json").read_text(encoding="utf8"))
METHODS = DESIGN["main"]["methods"]
VARIANTS = DESIGN["probe"]
FIELDS = {
    "main": ("ids", "train", "cal", "labels", "methods", "names", "Y", "visible", "calls", "trace"),
    "stress": ("methods", "condition", "Y", "trace"),
    "probe": ("methods", "calls", "trace"),
}


def read(path, **kwargs):
    # The string "null" is a model name. Only empty numeric fields indicate missing data.
    return pd.read_csv(path, keep_default_na=False, na_values=[""],
                       float_precision="round_trip", **kwargs)


def signature(path, stage):
    """Hash named arrays in C order with explicit encoding, shape and length."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for field in FIELDS[stage]:
            array = z[field]
            kind = array.dtype.kind
            if kind == "U":
                data = json.dumps(array.tolist(), ensure_ascii=True, separators=(",", ":")).encode("ascii")
            elif kind in "iub":
                data = array.astype("u1" if kind == "b" else "<i4", copy=False).tobytes(order="C")
            else:
                raise TypeError((field, array.dtype))
            meta = json.dumps([field, kind, list(array.shape), len(data)], separators=(",", ":"))
            h.update(meta.encode("ascii") + b"\n")
            h.update(data)
    return h.hexdigest()


def check_calls(df, names):
    assert df[names].isin(range(2, 26)).all().all()
    assert (df.loc[~df.visible, names] == 25).all().all()


def rates(data, methods):
    calls = data[methods]
    by_budget = pd.DataFrame({f"q{b}": (calls <= b).mean() for b in range(2, 25)})
    # Direct integration of the discovery curve provides an independent area check.
    by_budget["area"] = by_budget.iloc[:, :15].mean(axis=1)
    by_budget["conditional"] = (17 - calls.loc[data.visible]).clip(lower=0).mean() / 15
    return by_budget


def bootstrap(data, merge):
    cfg = DESIGN["main"]["bootstrap"]
    cluster = data.project.replace({p: "eclipse" for p in merge})
    diff = (17 - data.GateScope).clip(lower=0) - (17 - data.FBI).clip(lower=0)
    cells = diff.groupby(cluster, sort=True).agg(["size", "sum"])
    n = len(cells)
    ix = np.random.default_rng(cfg["seed"]).integers(n, size=(cfg["replicates"], n))
    d = cells["sum"].to_numpy()
    w = cells["size"].to_numpy()
    boot = d[ix].sum(1) / (15 * w[ix].sum(1))
    return [d.sum() / (15 * w.sum()), *np.quantile(boot, [.025, .975]),
            (d > 0).sum(), (d < 0).sum(), n]


def verify_counts():
    a = read(REF / "paired.csv.gz")
    b = read(REF / "probe.csv.gz")
    assert len(a) == len(b) == 58140 and a.id.nunique() == 306
    assert (a.groupby("id").size() == 190).all()
    a["row"] = a.groupby("id").cumcount()
    z = a.merge(b, on=["id", "row"], validate="one_to_one", sort=False)
    assert len(z) == 58140 and list(b.columns[2:]) == VARIANTS
    assert (z.alt.eq("null") == z.row.between(152, 170)).all()
    assert (z.alt.eq("monotone") == z.row.ge(171)).all()
    np.testing.assert_array_equal(z.cut, (z.row % 19 + 1) / 20)
    check_calls(z, METHODS + VARIANTS)
    f = z[z.row < 152]
    assert len(f) == 46512 and f.visible.sum() == 36628
    assert not z.loc[z.row >= 152, "visible"].any()
    expected = read(REF / "main.csv", index_col=0)
    actual = rates(f, METHODS + VARIANTS)
    np.testing.assert_allclose(actual.loc[METHODS], expected.loc[METHODS, actual.columns],
                               rtol=0, atol=1e-12)
    extended = read(REF / "extended.csv", index_col=0)
    for field in ["area"] + [f"q{i}" for i in range(2, 25)]:
        np.testing.assert_allclose(actual[field], extended.loc[actual.index, field.replace("q", "d")],
                                   rtol=0, atol=1e-12)
    print("46,512 substitutions, 11,628 controls,", f.visible.sum(), "visible substitutions")
    print(actual[["area", "conditional", "q8", "q12", "q24"]].round(6).to_string())
    for key, aliases in [("ci", []), ("familyci", ["pde", "jdt"])]:
        x = bootstrap(f, aliases)
        np.testing.assert_allclose(x, read(REF / (key + ".csv"), index_col=0).loc["FBI"],
                                   rtol=0, atol=1e-12)
        print(f"{x[-1]} clusters, GateScope minus FBI {x[0]:.6f}, 95% CI [{x[1]:.6f}, {x[2]:.6f}]")
    s = read(REF / "stress.csv.gz")
    assert len(s) == 36822
    check_calls(s, METHODS)
    ss = z[(z.seed == 137) & (z.ref == "RF")]
    extra = ss[ss.row < 152].assign(pool=128, condition="substitution")
    s = pd.concat([s, extra[s.columns]], ignore_index=True)
    expected_stress = read(REF / "stress.csv").set_index(["pool", "condition", "method"]).sort_index()
    for key, g in s.groupby(["pool", "condition"]):
        table = expected_stress.loc[key].loc[METHODS]
        metrics = rates(g, METHODS).drop(columns="conditional")
        np.testing.assert_allclose(table[[k.replace("q", "d") for k in metrics]], metrics,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(table.visible, g.visible.mean(), rtol=0, atol=1e-12)
        assert (table.n == len(g)).all()
    exact = read(REF / "exact.csv")
    assert len(exact) == 55 and (exact[["lower", "upper", "optimal", "worst"]].nunique(axis=1) == 1).all()
    assert (exact.legal_count + exact.bad_count + exact.outside_count == 2**exact.n).all()
    replay = json.loads((REF / "replay.json").read_text(encoding="utf8"))
    assert len(ss) == replay["audits"] and ss.id.nunique() == replay["contexts"]
    assert ss.GateScope.clip(upper=24).sum() == replay["requests"]
    assert (ss.GateScope <= 24).sum() == replay["detections"]
    print("Primary, diagnostic, stress, exact-cost and replay counts agree.")


def compare_history(run):
    recorded = read(REF / "history.csv")
    for stage, expected in recorded.groupby("stage"):
        base = run / stage / "out"
        if not base.exists():
            print("Optional history stage absent", stage)
            continue
        data = read(base / ("results.csv" if stage == "dev" else "summary.csv"))
        if stage == "dev":
            data["area"] = (17 - data.calls).clip(lower=0) / 15
            for budget in (8, 12):
                data[f"d{budget}"] = data.calls <= budget
        elif stage == "pilot":
            data = data[~data.alt.isin(["null", "monotone"])]
        else:
            data["method"] = data["variant"]
        measures = ["area", "d8", "d12"]
        totals = data.groupby("method")[measures].mean()
        expected = expected.set_index("method").sort_index()
        assert totals.index.equals(expected.index)
        np.testing.assert_allclose(totals, expected[measures], rtol=0, atol=5.01e-9)
        print("Development table agrees", stage, len(totals), "policies")


def check_pairs(run, report):
    """Resolve historical column names by the actual bit, independent of the docstring."""
    logs = run / "replay/out"
    audits = read(logs / "audits.csv",
                  dtype={"accepted_index": "Int64", "rejected_index": "Int64"})
    audits.rename(columns={"accepted_index": "blocked_index",
                           "rejected_index": "passed_index"}, inplace=True)
    wire = read(logs / "requests.csv")
    keys = ["source", "scenario"]
    assert len(audits) == report["audits"] and len(wire) == report["requests"]
    assert not audits.duplicated(keys).any() and not wire.duplicated(keys + ["index"]).any()
    assert (audits.detected.isin([0, 1])).all()
    detected = audits.detected.eq(1)
    assert detected.sum() == report["detections"]
    assert audits.loc[~detected, ["blocked_index", "passed_index"]].isna().all().all()
    witnesses = audits.loc[detected]
    for name, bit in [("blocked_index", 1), ("passed_index", 0)]:
        lookup = wire[keys + ["index", "reply"]].rename(columns={"index": name})
        matched = witnesses.merge(lookup, on=keys + [name], how="left", validate="one_to_one")
        assert len(matched) == len(witnesses) and (matched.reply == bit).all()
    for source, group in witnesses.groupby("source"):
        with np.load(run / "main/out" / source, allow_pickle=False) as data:
            r, y = data["r"], data["Y"]
            k = group.scenario.to_numpy(dtype=int)
            i = group.blocked_index.to_numpy(dtype=int)
            j = group.passed_index.to_numpy(dtype=int)
            assert y[k, i].all() and not y[k, j].any() and (r[i] <= r[j]).all()
    print("Verified blocked and passed roles for", len(witnesses), "witnesses.",
          len(audits) - len(witnesses), "sessions have empty witness fields.")


def compare(run):
    with (REF / "trajectories.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    mismatches = []
    for stage in FIELDS:
        root = run / stage / "out"
        expected = {r["archive"]: r["sha256"] for r in rows if r["stage"] == stage}
        assert len(expected) == DESIGN["stages"][stage]["archives"]
        assert sorted(expected) == sorted(p.name for p in root.glob("*.npz"))
        for name, sha in expected.items():
            if signature(root / name, stage) != sha:
                mismatches.append(stage + "/" + name)
    if mismatches:
        raise ValueError("Different discrete outcomes, split IDs or paths in "
                         f"{len(mismatches)} archive(s): " + ", ".join(mismatches[:10]))
    for name in ("exact.csv", "scaling.csv", "stress.csv.gz"):
        pd.testing.assert_frame_equal(read(run / "stress/out" / name), read(REF / name))
    pd.testing.assert_frame_equal(read(run / "probe/out/paired.csv.gz"), read(REF / "probe.csv.gz"))
    report = json.loads((run / "replay/out/verified.json").read_text(encoding="utf8"))
    expected = json.loads((REF / "replay.json").read_text(encoding="utf8"))
    assert {key: report[key] for key in expected} == expected
    for name, sha in report["sha256"].items():
        with (run / "replay/out" / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    check_pairs(run, report)
    rank = read(run / "stress/out/ranks.csv.gz")
    rank["eligible"] = rank.span <= rank.w
    rank["promised"] = rank.eligible & (rank.span > 0)
    assert (rank.loc[rank.eligible, "found"] == rank.loc[rank.eligible, "promised"]).all()
    grouped = rank.groupby("w").agg(covered=("eligible", "sum"), promised=("promised", "sum"),
                                    mean=("cost", "mean"), max=("cost", "max"), total=("found", "sum"))
    pd.testing.assert_frame_equal(grouped.reset_index(), read(REF / "rank.csv"))
    compare_history(run)
    print("Discrete trajectories agree for", len(rows), "archives. Replay counts and checks agree.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Optimized Python disables assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    options = parser.parse_args()
    verify_counts()
    if options.run:
        compare(options.run)
