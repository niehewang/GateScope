"""A single interactive GateScope audit. No target array, score vector or target ID."""
import json
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def _prior(r, shadows):
    n = len(r)
    a = (rankdata(r) - .5) / n
    b = (rankdata(shadows, axis=1) - .5) / n
    tau = (np.arange(64) + .5) / 64
    grid = [(.08, .006), (.36, .024), (1., .065), (1., .18)]
    return np.vstack([
        expit((a[None, :] + scale * (b.mean(axis=0) - a)[None, :]
               - tau[:, None]) / noise)
        for scale, noise in grid
    ])


def _lookahead(P, w, g, L, H, avail, pivots):
    # Keep the benchmark's multiplication order, masks and asymmetric tie rules.
    J = (P[:, pivots] * w[:, None]).T @ P
    py = w @ P
    legal = avail[None, :] & (np.arange(len(g))[None, :] != pivots[:, None])
    a, b = g[None, :], g[pivots, None]
    alarm0 = np.where(a <= b, py[None, :] - J,
                      np.where(a >= H, 1 - py[pivots, None] - py[None, :] + J, 0))
    alarm1 = np.where(a >= b, py[pivots, None] - J, np.where(a < L, J, 0))
    return np.where(legal, alarm0, 0).max(1) + np.where(legal, alarm1, 0).max(1)


def audit(r, S, ask, *, seed=137, B=24):
    """Use only ask(i) -> 0/1. A witness lists the accepted then rejected index."""
    r, S = np.asarray(r, dtype=float), np.asarray(S, dtype=float)
    n = r.size
    if (r.ndim != 1 or S.ndim != 2 or not len(S) or S.shape[1] != n
            or not np.isfinite(r).all() or not np.isfinite(S).all()
            or type(B) is not int or not 1 <= B <= min(24, n)):
        raise ValueError("invalid registered scores, shadows or budget")
    g = np.unique(r, return_inverse=True)[1].ravel()
    L, H = 0, g.max() + 1
    tie = np.random.default_rng(seed).permutation(n) * 1.e-12
    P = _prior(r, S)
    risk = np.abs(P.mean(0) - (rankdata(r) - .5) / n)
    w = np.full(len(P), 1 / len(P))
    avail = np.ones(n, dtype=bool)
    trace, checks, pos, neg = [], 0, None, None
    for d in range(B):
        lo, hi = g < L, g >= H
        dist = np.where(lo, L - 1 - g, g - H)
        v = np.abs(g - (L + H - 1) * .5)
        py = w @ P
        hit = np.where(lo, py, np.where(hi, 1 - py, 0))
        hit[~avail] = -np.inf
        best = np.argmax(hit + tie)
        if L == H:
            j = np.argmax(np.where(avail, -dist + tie, -np.inf)) if d >= 12 else best
        elif d >= 12:
            j = np.argmax(-v + tie)
        else:
            interior = ~(lo | hi) & avail
            candidates = np.flatnonzero(interior & (v <= max(.5, .22 * (H - L))))
            if len(candidates) > 9:
                shortlist = candidates[np.argsort((risk + tie)[candidates])[-8:]]
                candidates = np.unique(np.r_[np.argmax(-v + tie), shortlist])
            score = _lookahead(P, w, g, L, H, avail, candidates)
            values = score - .11 * v[candidates] / (H - L)
            k = np.argmax(values + tie[candidates])
            j = candidates[k]
            if checks < 3 and hit[best] > .85 * score[k] + 1.e-10:
                j, checks = best, checks + 1

        j = int(j)
        if not avail[j]:
            raise RuntimeError("query would be repeated")
        avail[j] = False
        bit = ask(j)
        if (not isinstance(bit, (int, bool, np.integer, np.bool_))
                or int(bit) not in (0, 1)):
            raise ValueError("the endpoint must return exactly one binary label")
        trace.append([j, int(bit)])
        if bit:
            if pos is None or g[j] < g[pos]:
                pos = j
            H = min(H, g[j])
            updated = w * P[:, j]
        else:
            if neg is None or g[j] > g[neg]:
                neg = j
            L = max(L, g[j] + 1)
            updated = w * (1 - P[:, j])
        if L > H:
            return dict(trace=trace, witness=[pos, neg], count=len(trace))
        if updated.sum() > 0:
            w = updated / updated.sum()
    return dict(trace=trace, witness=None, count=len(trace))


def _ask(i):
    print("Q", i, flush=True)
    reply = sys.stdin.buffer.readline(8)
    if reply not in (b"0\n", b"1\n", b"0\r\n", b"1\r\n"):
        raise ValueError("invalid response frame")
    return int(reply)


def main():
    config = None
    for raw in sys.stdin.buffer:
        line = raw.rstrip(b'\r\n')
        if line.startswith(b"PREPARE "):
            config = json.loads(line[8:])
            if not isinstance(config, dict) or set(config) != {"r", "S", "seed", "B"}:
                raise ValueError("only public inputs are allowed")
            print("READY", flush=True)
        elif line == b"RUN" and config is not None:
            result = audit(**config, ask=_ask)
            print("DONE", json.dumps(result, separators=(',', ':')), flush=True)
            del result
        elif line == b"QUIT":
            print("BYE", flush=True)
            return
        else:
            raise ValueError("invalid auditor command")
    raise EOFError("supervisor disconnected")


if __name__ == "__main__":
    main()
