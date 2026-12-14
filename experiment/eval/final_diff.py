"""How much the final engine moved each experiment's numbers: results/<exp>/<track> (the run in that experiment's
log) against results/FINAL/<track> (every track again on the final engine, fixes 1-6).

  .venv\\Scripts\\python -m eval.final_diff        markdown table, test seeds, per track x method x exercise

A cell is shown when a mean moved by 0.01 or more (rates) / 0.05 or more (counts per clip), with the paired
Wilcoxon p of rep_acc over the same (exercise, cond, seed).
"""
from __future__ import annotations

from . import summary as S
from .btab import EX, EXL, NAME, RES, f, mean, md, pf, pick
from .stats import paired_p

RUNS = (("B1", "track1.jsonl"), ("B3", "track2.jsonl"), ("B2", "trackb2.jsonl"), ("B3", "trackb3a.jsonl"),
        ("B3", "trackb3b.jsonl"), ("B4", "trackb4.jsonl"), ("B5", "trackb5.jsonl"), ("B7", "trackb7.jsonl"))
KEYS = (("rep_acc", 0.01), ("verdict_ok", 0.01), ("false_struct", 0.05), ("false_timing", 0.05), ("false_pose", 0.05),
        ("det_rate", 0.01))


def diff(exp, name, split="test"):
    old = [r for r in S.load(RES / exp / name) if r["split"] == split]
    new = [r for r in S.load(RES / "FINAL" / name) if r["split"] == split]
    rows = []
    for m in sorted({r["method"] for r in new}, key=lambda m: ("F", "D1", "M0", "M", "A", "O", "Mtau", "Mw1").index(m)
                    if m in ("F", "D1", "M0", "M", "A", "O", "Mtau", "Mw1") else 99):
        for e in EX:
            O, N = pick(old, method=m, exercise=e), pick(new, method=m, exercise=e)
            if not O or not N:
                continue
            moved = []
            for k, tol in KEYS:
                a, b = mean(O, k), mean(N, k)
                if a is not None and b is not None and abs(b - a) >= tol:
                    moved.append(f"{k} {f(a)} → {f(b)}")
            po = {(r["cond"], r["k"]): S.val(r, "rep_acc") for r in O}
            pn = {(r["cond"], r["k"]): S.val(r, "rep_acc") for r in N}
            ks = [k for k in pn if k in po]
            p = paired_p([po[k] for k in ks], [pn[k] for k in ks]) if ks else None
            rows.append([name.replace(".jsonl", ""), NAME.get(m, m), EXL[e], len(ks), "; ".join(moved) or "–", pf(p)])
    return rows


def main():
    body = []
    for exp, name in RUNS:
        if (RES / exp / name).exists() and (RES / "FINAL" / name).exists():
            body += diff(exp, name)
    print(md(["트랙", "방법", "종목", "쌍", "움직인 평균 (일지 실행 → 최종 엔진)", "p (반복 판정)"], body))


if __name__ == "__main__":
    main()
