"""Recreate sample sizes, overlap counts and repeated response counts.

Run from the repository root after the main experiment. The only inputs are
the checked data archives and completed main blocks. No classifiers are fit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "main"))
import corpora

CONFIG = json.loads((ROOT / "config/design.json").read_text(encoding="utf8"))["main"]


def names(group, ids):
    """Drop only release and synthetic row prefixes, preserving source paths."""
    prefix = {"JIRA": 1, "Eclipse": 2, "TeraPromise": 2}.get(group, 0)
    return [str(identifier).split("/", prefix)[-1] for identifier in ids]


def vectors(matrix):
    x = matrix.copy()
    x[x == 0] = 0.0
    return [row.tobytes() for row in x]


def cohort(group, project, seed, base):
    # Observe the full imputed matrix immediately before the fitted scaler.
    # Delegate all numerical operations to the original transformation.
    matrices = []

    class Capture(corpora.StandardScaler):
        def transform(self, X, copy=None):
            matrices.append(X.copy())
            return super().transform(X, copy=copy)

    pool = CONFIG["pool"]
    with patch.object(corpora, "StandardScaler", Capture):
        _, _, _, q, labels, ids, train, cal = corpora.split(group, project, pool, seed)
    full, = matrices
    a, b = len(train), len(train) + len(cal)
    idx = np.random.default_rng(seed).permutation(np.arange(b, len(full)))[:pool]
    pool_rows = vectors(full[idx])
    queries = names(group, ids)
    stats = Counter(slots=pool, duplicate_pool=pool - len(set(pool_rows)))
    for tag, original, matrix in (("train", train, full[:a]), ("cal", cal, full[a:b])):
        known_names = set(names(group, original))
        known_vectors = set(vectors(matrix))
        stats["names_" + tag] = sum(x in known_names for x in queries)
        stats["features_" + tag] = sum(x in known_vectors for x in pool_rows)
    repeats = Counter()
    for ref in CONFIG["references"]:
        with np.load(base / f"{group}_{project}_{seed}_{ref}.npz", allow_pickle=False) as z:
            for key, arr in (("ids", ids), ("train", train), ("cal", cal), ("labels", labels)):
                np.testing.assert_array_equal(z[key], arr)
            np.testing.assert_allclose(z["q"], q, rtol=0, atol=1e-12)
            m, k = CONFIG["substitutions"], CONFIG["cut_count"]
            y = z["Y"].reshape(-1, k, pool)
            for thresholds, replies in zip(z["th"][:m], y[:m], strict=True):
                repeats["thresholds"] += k - len(np.unique(thresholds))
                repeats["responses"] += k - len(np.unique(replies, axis=0))
            repeats["control_disagreements"] += int(np.any(y[-2] != y[-1], axis=1).sum())
    sizes = (full.shape[1], a, b - a, len(full) - b)
    return sizes, stats, set(ids), repeats


def main(base, dest):
    sizes, overlap, repeats = [], [], Counter()
    for group, project in corpora.cohort:
        previous = None
        seen, total = set(), Counter()
        for seed in CONFIG["seeds"]:
            dims, stats, ids, dup = cohort(group, project, seed, base)
            if previous is not None and dims != previous:
                raise ValueError("Inconsistent split sizes")
            previous = dims
            seen.update(ids)
            total.update(stats)
            repeats.update(dup)
        sizes.append((group, project, *previous))
        overlap.append(dict(dataset=group, project=project, **total, distinct=len(seen)))
    sizes = pd.DataFrame(sizes, columns=["dataset", "project", "features", "train", "cal", "test"])
    overlap = pd.DataFrame(overlap)
    dest.mkdir(parents=True, exist_ok=True)
    sizes.to_csv(dest / "sizes.csv", index=False)
    overlap.to_csv(dest / "overlap.csv", index=False)
    pd.DataFrame([dict(repeats)]).to_csv(dest / "repetitions.csv", index=False)
    print(sizes.groupby("dataset")[["train", "cal", "test"]].sum().to_string())
    print(overlap.drop(columns="project").groupby("dataset").sum().to_string())
    print(dict(repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.base, args.dest)
