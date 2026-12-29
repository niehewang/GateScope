"""Deterministic one-bit inversion certificates. No imports run validation.

query(n, w, ask) calls ask(i) on distinct zero-based positions and returns
two queried zero-based indices (i, j) with i < j and labels 1, 0, or None.
None excludes inversions of positive span at most w under the promise that
the entire string is legal or has span <= w. Outside that promise, None is
inconclusive. The witness is always sound. Labels are fixed during a run.

bound(n, w) and lower(n, w) both give the exact deterministic minimax cost.
validate() returns one CSV-compatible dict per (n,w), without writing files.
"""

from functools import lru_cache
from itertools import product
from operator import index


def _normalize(n, w):
    n, w = index(n), index(w)
    if n < 0:
        raise ValueError("n must be nonnegative")
    if n < 2:
        return n, 0
    if w < 1:
        raise ValueError("w must be positive for n >= 2")
    return n, min(w, n - 1)


def bound(n, w):
    """Exact minimax query count, using integer logarithms only."""
    n, w = _normalize(n, w)
    if n <= 1:
        return 0
    if w == 1:
        return max(2, 1 + (n - 2).bit_length())
    c = 2 * w + 2
    if n < c:
        return n if n % 2 == 0 and w == n - 1 else n - 1
    return c - 1 + (n // (c + 2)).bit_length()


def lower(n, w):
    """The matching lower bound established in theory.md."""
    return bound(n, w)


class _Found(Exception):
    """Internal control flow for early exit on the first actual witness."""


def query(n, w, ask):
    """Find a witnessed inversion. Internal positions in the proof are 1-based."""
    n, w = _normalize(n, w)
    if n <= 1:
        return None
    c = 2 * w + 2
    values = {}
    first_one, last_zero = n + 1, 0

    def read(i):
        nonlocal first_one, last_zero
        if i <= 0:
            return 0
        if i > n:
            return 1
        if i not in values:
            bit = ask(i - 1)
            if bit not in (0, 1):
                raise ValueError("ask must return a binary label")
            values[i] = int(bit)
            if values[i]:
                first_one = min(first_one, i)
            else:
                last_zero = max(last_zero, i)
            if first_one < last_zero:
                raise _Found(first_one - 1, last_zero - 1)
        return values[i]

    try:
        if w == 1:
            # Left and right flags track a still feasible adjacent inversion
            # just outside the corresponding known 0/1 anchor.
            left, right = 0, n + 1
            lf = rf = 0
            budget = bound(n, w)
            while right - left >= 3:
                gap = right - left
                if gap == 3:
                    step = 2 if lf and not rf else 1
                else:
                    step = min(gap - 2, (1 << (budget - 2)) + 1 - lf)
                mid = left + step
                if read(mid):
                    rf = int(right - mid >= 2)
                    right = mid
                else:
                    lf = int(mid - left >= 2)
                    left = mid
                budget -= 1
            if lf:
                read(left - 1)
            if rf:
                read(right + 1)
            return None

        if n < c:
            for i in range(2, n + 1, 2):
                read(i)
            if first_one <= n:
                skip = first_one - 1
            elif n % 2:
                skip = n
            elif n - 1 > w:
                skip = 1
            else:
                skip = None
            for i in range(1, n + 1, 2):
                if i != skip:
                    read(i)
            return None

        # Coarse binary search over spacing G, with free right padding.
        grid = c + 2
        lo, hi = 0, n // grid + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if read(mid * grid):
                hi = mid
            else:
                lo = mid
        left, right = lo * grid, hi * grid
        mid = left + w + 2
        if read(mid):
            right = mid
        else:
            left = mid

        # Anchors left and right are now w+2 apart. A single unknown bit
        # between known nearby labels 0 and 1 can safely remain unread.
        if read(left + 2):
            start, stop, skip = left - w, right, left + 1
        elif not read(right - 2):
            start, stop, skip = left, right + w, right - 1
        else:
            low, high = left + 2, right - 2
            while high - low > 1:
                mid = (low + high) // 2
                if read(mid):
                    high = mid
                else:
                    low = mid
            start, stop, skip = low - w, high + w, None

        for i in range(max(1, start), min(n, stop) + 1):
            if i != skip:
                read(i)
        return None
    except _Found as witness:
        return witness.args


def _optimal(n, bad_rows):
    """Independent exact decision tree over all possible next queries.

    Row masks represent consistent anomalous completions. If the partial
    transcript has no witnessed 10, a legal completion also always exists.
    Hence the two terminal conditions suffice, even for empty branches.
    """
    columns = tuple(
        sum(1 << r for r, row in enumerate(bad_rows) if row[i])
        for i in range(n)
    )
    all_positions = (1 << n) - 1

    @lru_cache(maxsize=None)
    def solve(zeros, ones, remaining):
        if not remaining:
            return 0
        if ones and (ones & -ones).bit_length() < zeros.bit_length():
            return 0
        free = all_positions ^ (zeros | ones)
        if not free:
            raise AssertionError("inversion missing on a fully revealed bad row")
        best = n + 1
        while free:
            position = free & -free
            free ^= position
            column = columns[position.bit_length() - 1]
            cost_zero = solve(zeros | position, ones, remaining & ~column)
            cost_one = solve(zeros, ones | position, remaining & column)
            best = min(best, 1 + max(cost_zero, cost_one))
        return best

    answer = solve(0, 0, (1 << len(bad_rows)) - 1)
    solve.cache_clear()
    return answer


def _span(row):
    # Independent definition by explicit enumeration of all offending pairs.
    return max(
        (j - i for i in range(len(row)) for j in range(i + 1, len(row))
         if row[i] > row[j]),
        default=0,
    )


def validate():
    """Exhaustive checks and independent exact DP through n=11.

    worst, legal_worst and bad_worst count distinct real queries only.
    Outside the promise, check witness soundness but require no detection.
    optimal is the independent DP value. No file I/O or random sampling.
    """
    records = []
    for n in range(2, 12):
        rows = [(row, _span(row)) for row in product((0, 1), repeat=n)]
        for w in range(1, n):
            bad_rows = [row for row, span in rows if 0 < span <= w]
            legal_worst = bad_worst = outside = 0
            lo, hi = lower(n, w), bound(n, w)
            for row, span in rows:
                seen = set()

                def ask(i):
                    if not 0 <= i < n or i in seen:
                        raise AssertionError((n, w, row, "invalid or repeated", i))
                    seen.add(i)
                    return row[i]

                pair = query(n, w, ask)
                if pair is not None:
                    i, j = pair
                    if not (i in seen and j in seen and i < j and row[i] > row[j]):
                        raise AssertionError((n, w, row, "invalid witness", pair))
                if span > w:
                    outside += 1
                    continue
                if (pair is None) != (span == 0):
                    raise AssertionError((n, w, row, "wrong decision", pair))
                if span == 0:
                    legal_worst = max(legal_worst, len(seen))
                else:
                    bad_worst = max(bad_worst, len(seen))
            worst = max(legal_worst, bad_worst)
            optimal = _optimal(n, bad_rows)
            if not (lo == worst == hi <= n):
                raise AssertionError((n, w, "bounds", lo, worst, hi))
            if optimal != worst:
                raise AssertionError((n, w, "DP", lo, optimal, worst))
            records.append(dict(
                n=n, w=w, lower=lo, upper=hi, worst=worst, optimal=optimal,
                legal_worst=legal_worst, bad_worst=bad_worst,
                legal_count=n + 1, bad_count=len(bad_rows),
                outside_count=outside,
            ))
    return records
