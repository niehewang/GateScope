"""Local binary gate. No model-selection logic, precomputed labels or access to files."""
import json
import math
import re
import sys


def check_row(x):
    if not isinstance(x, list) or not x or not all(
            type(v) in (float, int) and math.isfinite(v) for v in x):
        raise ValueError("expected nonempty finite numeric vector")


def main():
    active = loaded = False
    for raw in sys.stdin.buffer:
        msg = raw.rstrip(b"\r\n")
        if msg.startswith(b"LOAD ") and not active:
            data = json.loads(msg[5:])
            if not isinstance(data, dict) or set(data) != {"scores", "th", "B"}:
                raise ValueError("unexpected private input")
            scores, th, budget = data["scores"], data["th"], data["B"]
            if not scores or len(scores) != len(th):
                raise ValueError("model count mismatch")
            for row, cuts in zip(scores, th):
                check_row(row)
                check_row(cuts)
                if len(row) != len(scores[0]) or len(cuts) != len(th[0]):
                    raise ValueError("ragged private input")
            if type(budget) is not int or not 1 <= budget <= min(24, len(scores[0])):
                raise ValueError("invalid query budget")
            loaded = True
            print("READY", flush=True)
        elif loaded and not active and re.fullmatch(rb"ARM (0|[1-9][0-9]*)", msg):
            model, cut = divmod(int(msg[4:]), len(th[0]))
            if model >= len(scores):
                raise IndexError("unknown gate")
            seen = set()
            active = True
            print("ARMED", flush=True)
        elif active and re.fullmatch(rb"Q (0|[1-9][0-9]*)", msg):
            j = int(msg[2:])
            if j >= len(scores[model]) or j in seen or len(seen) >= budget:
                raise ValueError("invalid, duplicate or excess query")
            seen.add(j)
            print(int(scores[model][j] >= th[model][cut]), flush=True)
        elif active and msg == b"END":
            active = False
            print("COUNT", len(seen), flush=True)
        elif not active and msg == b"QUIT":
            print("BYE", flush=True)
            return
        else:
            raise ValueError("invalid service command or state")
    raise EOFError("supervisor disconnected")


if __name__ == "__main__":
    main()
