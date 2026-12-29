# Bounded inversion span

The [deterministic test](../experiments/stress/cert.py) orders inputs by strictly increasing reference score. Zero means pass and one means block. A compatible response is a string of zeros followed by ones, including either constant string. A witness is a queried one followed in score order by a queried zero. The span is the distance from the first one to the last zero if such a pair exists, and zero otherwise.

## Interface

```python
from experiments.stress.cert import query, bound

bits = (0, 0, 1, 0, 1, 1)
seen = []
def ask(i):
    seen.append(i)
    return bits[i]

assert query(len(bits), 1, ask) == (2, 3)
assert len(seen) <= bound(len(bits), 1)
```

Indices are zero based. The result is a witnessed pair or `None`. A pair is valid for any fixed response string. A negative conclusion requires the promise that the span is at most `w`. Ties require special care. A representative for a tied group can conceal unequal replies within that group.

## Worst-case cost

For `n` below two the cost is zero. Otherwise cap the positive integer `w` at `n − 1`. Set `C = 2w + 2` and `G = C + 2`.

| Case | Number of distinct queries in the worst case |
|---|---|
| `w = 1` | `max(2, 1 + ceil(log2(n − 1)))` |
| `w ≥ 2` and `n ≥ C` | `C + floor(log2(n / G))` |
| `w ≥ 2`, `n < C`, even `n` and `w = n − 1` | `n` |
| Remaining short strings | `n − 1` |

For a span of one, the search tracks possible adjacent violations just outside the known pass and block anchors. For larger spans it first brackets the change on a coarse grid, then checks the positions where a violating pair can still occur. The implementation caches replies and treats padding outside the input as free. A separate recursion tries every unqueried position in each compatible partial transcript and minimizes the worst remaining depth. [The exact results](../reference/exact.csv) compare that depth with the construction for all 55 parameter pairs through length 11.

The planner used for the main comparison does not assume a known span. The guaranteed cost above applies to the deterministic schedule under its stated promise.
