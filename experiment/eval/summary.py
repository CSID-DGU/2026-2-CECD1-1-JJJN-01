"""rows.jsonl -> the numbers of the report.

D1 and A have a pairing tolerance; it is chosen per exercise on the dev seeds, in the method's favour
(highest mean rep_acc, then highest struct_f1, then fewest false labels; among tolerances that tie on all
three, the middle one), and then used on the test seeds.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .stats import holm, mean_ci, paired_p

METHODS = ("M", "D1", "A")
EXERCISES = ("squat", "deadlift", "bench_press")
GROUPS = ("same", "diff")
COND_ORDER = ("E0", "T", "P", "C3", "C3+T", "C3+P", "C7", "C7+T", "C7+P")


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    bad = [r for r in rows if r["method"] == "ERROR"]
    if bad:
        raise SystemExit(f"{len(bad)} failed samples in {path}")
    for r in rows:      # the share of expected slow phases found (None where nothing is expected)
        r["slow_hit"] = r["exp_hit"] / r["exp_n"] if r.get("exp_n") else None
    return rows


def val(r, key):
    v = r.get(key)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def mean(rows, key):
    v = [x for x in (val(r, key) for r in rows) if x is not None]
    return float(np.mean(v)) if v else None


def choose_tol(rows):
    """{(exercise, method): tol} from the dev seeds."""
    out = {}
    for ex in EXERCISES:
        for m in ("D1", "A"):
            dev = [r for r in rows if r["exercise"] == ex and r["method"] == m and r["split"] == "dev"]
            tols = sorted({r["tol"] for r in dev})
            key = lambda t: (mean([r for r in dev if r["tol"] == t], "rep_acc"),
                             mean([r for r in dev if r["tol"] == t], "struct_f1"),
                             -mean([r for r in dev if r["tol"] == t], "false_per_min"))
            best = [t for t in tols if key(t) == max(map(key, tols))]
            out[(ex, m)] = best[len(best) // 2]
    return out


def select(rows, tol, split="test"):
    """the rows that are reported: M, and D1 / A at their chosen tolerance."""
    return [r for r in rows if r["split"] == split and r["method"] in METHODS
            and (r["method"] == "M" or r["tol"] == tol[(r["exercise"], r["method"])])]


def cell(rows, key, **where):
    """(mean, lo, hi, n) of a metric over the rows that match."""
    rs = [r for r in rows if all(r[k] in v if isinstance(v, (tuple, list, set)) else r[k] == v for k, v in where.items())]
    return mean_ci([val(r, key) for r in rs])


def paired(rows, key, a="M", b="D1", **where):
    """paired values of two methods over the same (exercise, condition, seed) -> (mean a, mean b, p)."""
    pick = defaultdict(dict)
    for r in rows:
        if all(r[k] in v if isinstance(v, (tuple, list, set)) else r[k] == v for k, v in where.items()) and r["method"] in (a, b):
            pick[(r["exercise"], r["cond"], r["k"])][r["method"]] = val(r, key)
    xa = [v[a] for v in pick.values() if v.get(a) is not None and v.get(b) is not None]
    xb = [v[b] for v in pick.values() if v.get(a) is not None and v.get(b) is not None]
    if not xa:
        return None, None, None, 0
    return float(np.mean(xa)), float(np.mean(xb)), paired_p(xa, xb), len(xa)
