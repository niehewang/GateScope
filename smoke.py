"""Offline synthetic checks. These fixtures never load fitted models or real inputs."""
import hashlib
import io
from itertools import product
from pathlib import Path
import sys
import warnings
import zipfile

import numpy as np
from datasets import verify_archive

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/main"))
sys.path.insert(1, str(ROOT / "experiments/stress"))
from algorithms import method, methods
import cert


def archives():
    revision = "2" * 40
    payload = b"artificial"
    expected = {"file.csv": (len(payload), hashlib.sha256(payload).hexdigest())}

    def candidate(paths, content=payload, commit=revision):
        stream = io.BytesIO()
        with warnings.catch_warnings(), zipfile.ZipFile(stream, "w") as output:
            warnings.simplefilter("ignore", UserWarning)
            output.comment = commit.encode("ascii")
            for path in paths:
                output.writestr(path, content)
        return stream

    valid = ["p/file.csv"]
    for root in ["p", "branch", revision]:
        verify_archive(candidate([root + "/file.csv"]), revision, expected)
    for archive in (candidate([]), candidate(valid + valid), candidate(["p/../file.csv"]),
                    candidate(valid + ["p/unused"]), candidate(valid, b"ArtificiaL"),
                    candidate(valid, commit="0" * 40)):
        try:
            verify_archive(archive, revision, expected)
        except ValueError:
            continue
        raise AssertionError("The archive checker accepted a corrupted fixture")


def selectors():
    n = 8
    r = np.array([.1, .2, .2, .3, .5, .6, .8, .9])
    y = np.array(list(product([False, True], repeat=n)))
    d = dict(r=r, S=np.vstack([r, r[::-1]]), labels=r >= .4, q=r[:, None], Y=y)
    for name in methods:
        counts, paths = method(d, name, seed=137, B=n)
        for row, count, path in zip(y, counts, paths, strict=True):
            observed = []
            first = n + 1
            for i in path[path >= 0]:
                assert i < n and i not in observed
                observed.append(i)
                if any(row[p] and not row[q] and r[p] <= r[q]
                       for p in observed for q in observed):
                    first = min(first, len(observed))
            assert count == first and len(observed) == min(first, n)
            feasible = any(np.array_equal(row, r >= cut) for cut in [*r, np.inf])
            assert (count == n + 1) == feasible
    for row in y:
        for w in (1, 2, 4):
            span = max([j - i for i in range(n) for j in range(i + 1, n)
                        if row[i] and not row[j]] + [0])
            asked = []
            def ask(i):
                assert 0 <= i < n and i not in asked
                asked.append(i)
                return int(row[i])
            pair = cert.query(n, w, ask)
            if pair:
                p, q = pair
                assert p in asked and q in asked and p < q and row[p] and not row[q]
            if span <= w:
                assert bool(pair) == (span > 0) and len(asked) <= cert.bound(n, w)
    print(f"{len(methods)} selectors, 256 labelings, 3 rank promises and ZIP controls passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Optimized Python disables assertions")
    archives()
    selectors()
