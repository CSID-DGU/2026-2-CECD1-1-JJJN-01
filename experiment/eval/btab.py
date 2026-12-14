"""Tables of the feedback.md B experiments (results/B*/...jsonl) for the logs and the report.

  .venv\\Scripts\\python -m eval.btab B1                   markdown tables of experiment B1 on stdout

Rows: the test seeds only (dev only where a table says so). D1 / A at the pairing tolerance chosen on the dev
seeds of the same file (eval.summary.choose_tol: in the method's favour).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import summary as S
from .stats import holm, mean_ci, paired_p

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
LADDER = ("F", "D1", "M0", "M")
NAME = {"F": "① 프레임 전체 DTW", "D1": "② 일반 DTW", "M0": "③ CP-DTW − 방문 순번", "M": "④ CP-DTW",
        "A": "Drop-DTW만", "O": "정답 경로"}
EX = S.EXERCISES
EXL = {"squat": "스쿼트", "deadlift": "데드리프트", "bench_press": "벤치프레스"}


def load(*parts):
    p = RES.joinpath(*parts)
    return S.load(p)


def reported(rows, split="test", methods=LADDER + ("A", "O")):
    """rows of these methods; D1 / A at their dev tolerance"""
    tol = S.choose_tol(rows)
    out = [r for r in rows if r["split"] == split and r["method"] in methods
           and (r["method"] not in ("D1", "A") or r["tol"] == tol[(r["exercise"], r["method"])])]
    return out, tol


def pick(rows, **w):
    return [r for r in rows if all(r[k] in v if isinstance(v, (tuple, list, set)) else r[k] == v for k, v in w.items())]


def mean(rows, key, **w):
    v = [S.val(r, key) for r in pick(rows, **w)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def total(rows, key, **w):
    return sum(S.val(r, key) or 0 for r in pick(rows, **w))


def share(rows, pred, **w):
    rs = pick(rows, **w)
    return sum(1 for r in rs if pred(r)), len(rs)


def pooled(rows, o, n, **w):
    """pooled ratio sum(o) / sum(n) over the rows (e.g. inversion pairs over moving pairs)"""
    rs = pick(rows, **w)
    a, b = sum(r.get(o) or 0 for r in rs), sum(r.get(n) or 0 for r in rs)
    return a / b if b else None


def f(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def pf(p):
    return "–" if p is None or (isinstance(p, float) and np.isnan(p)) else "< 0.001" if p < 0.001 else f"{p:.3f}"


def paired(rows, key, a, b, **w):
    """(mean a, mean b, p) over the same (exercise, cond, seed)"""
    pa, pb = {}, {}
    for r in pick(rows, **w):
        k = (r["exercise"], r["cond"], r["k"])
        if r["method"] == a:
            pa[k] = S.val(r, key)
        elif r["method"] == b:
            pb[k] = S.val(r, key)
    keys = [k for k in pa if k in pb and pa[k] is not None and pb[k] is not None]
    if not keys:
        return None, None, None
    xa, xb = [pa[k] for k in keys], [pb[k] for k in keys]
    return float(np.mean(xa)), float(np.mean(xb)), paired_p(xa, xb)


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- B1
B1_KEYS = (("rep_acc", "반복 판정 정확도", 2), ("verdict_ok", "판정 구성 일치율", 2), ("struct_f1", "구조 F1", 2),
           ("false_pose", "허위 자세 판정 (개/클립)", 2), ("false_struct", "허위 누락·추가 (개/클립)", 2),
           ("false_timing", "허위 빠르기 (개/클립)", 2))


def b1_tables(rows):
    T, tol = reported(rows)
    out = []
    head = ["종목", "횟수", "방법"] + [k[1] for k in B1_KEYS]
    body = []
    for e in EX:
        for g in ("same", "diff"):
            for m in LADDER:
                body.append([EXL[e], "같음" if g == "same" else "다름", NAME[m]]
                            + [f(mean(T, k, exercise=e, group=g, method=m), d) for k, _, d in B1_KEYS])
    out.append(("표 B1-1. 방법 사다리 (종목 × 횟수, test 20시드 평균)", md(head, body)))
    body = []
    for c in S.COND_ORDER:
        body.append([c] + [f(mean(T, "rep_acc", cond=c, method=m)) for m in LADDER]
                    + [f(mean(T, "false_pose", cond=c, method=m)) for m in LADDER])
    out.append(("표 B1-2. 조건별 (3종목 평균). 앞 4칸 반복 판정 정확도, 뒤 4칸 허위 자세 판정",
                md(["조건"] + [NAME[m] for m in LADDER] + [NAME[m] for m in LADDER], body)))
    body = []
    steps = list(zip(LADDER, LADDER[1:]))
    for g in ("same", "diff"):
        ps, cells = [], []
        for a, b in steps:
            ma, mb, p = paired(T, "rep_acc", b, a, group=g)
            cells.append((ma, mb)); ps.append(p)
        hp = holm(ps)
        body.append(["같음" if g == "same" else "다름"] + [f"{f(mb)} → {f(ma)} (p {pf(h)})" for (ma, mb), h in zip(cells, hp)])
    out.append(("표 B1-3. 한 단계씩 올라갈 때 반복 판정 정확도 (같은 쌍끼리 Wilcoxon, 단계 3개에 Holm)",
                md(["횟수"] + [f"{NAME[a]} → {NAME[b]}" for a, b in steps], body)))
    body = []
    for g in ("same", "diff"):
        for m in LADDER:
            body.append(["같음" if g == "same" else "다름", NAME[m],
                         f(pooled(T, "o_inv_path", "n_inv_path", group=g, method=m), 3),
                         f(pooled(T, "o_inv_match", "n_inv_match", group=g, method=m), 3),
                         f(pooled(T, "o_inv_judged", "n_inv_judged", group=g, method=m), 3),
                         f(mean(T, "rep_split", group=g, method=m)), f(mean(T, "rep_split_judged", group=g, method=m))])
    out.append(("표 B1-4. 위상 역전률 (하강 · 상승 가운데 80% 프레임끼리, 3종목 쌍을 모아 낸 비율) · 회차 나뉨률",
                md(["횟수", "방법", "역전: 정렬 경로 전체", "역전: '일치' 구간 안의 경로", "역전: 자세 비교에 쓴 쌍",
                    "나뉨: 정렬 경로", "나뉨: 자세 비교에 쓴 쌍"], body)))
    out.append(("D1 허용 오차 (dev 에서 고름)", ", ".join(f"{EXL[e]} {tol[(e, 'D1')]} s" for e in EX)))
    return out


# ---------------------------------------------------------------- B2
B2_COND = ("H30", "H50", "H70", "K15", "K25", "K40", "Z05", "Z10")
B2_NAME = {"H30": "얕은 반복 30%", "H50": "얕은 반복 50%", "H70": "얕은 반복 70%", "K15": "멈칫 0.15 s",
           "K25": "멈칫 0.25 s", "K40": "멈칫 0.4 s", "Z05": "바닥 정지 0.5 s", "Z10": "바닥 정지 1.0 s"}


def b2_tables(rows):
    T, tol = reported(rows)
    out = []
    body = []
    for c in B2_COND:
        body.append([B2_NAME[c]] + [f(pooled(T, "o_inv_path", "n_inv_path", cond=c, method=m), 3) for m in LADDER]
                    + [f(pooled(T, "o_inv_judged", "n_inv_judged", cond=c, method=m), 3) for m in LADDER]
                    + [f(mean(T, "rep_split_judged", cond=c, method=m)) for m in LADDER])
    out.append(("표 B2-1. 한 번 안의 위상 역전 (3종목 쌍을 모아 낸 비율). 앞 4칸 정렬 경로, 가운데 4칸 자세 비교에 쓴 쌍, "
                "뒤 4칸 회차 나뉨률(자세 비교 쌍)",
                md(["조건"] + [NAME[m] for m in LADDER] * 3, body)))
    body = []
    for c in B2_COND:
        for e in EX:
            R = pick(T, cond=c, exercise=e, method="M")
            if not R:
                continue
            n = len(R)
            if c.startswith("H"):
                said = (f"자세 다름 {sum(r.get('skip_pose', 0) for r in R) / n:.2f}, "
                        f"빠름 {sum('fast' in (r.get('skip_timing') or '') for r in R) / n:.2f}, "
                        f"누락·추가 {sum(bool(r.get('skip_struct')) for r in R) / n:.2f}")
            elif not total(R, "xhold_n"):                # shorter than a stop (pause_min_s): a speed matter
                said = (f"(정지 아님) 느림 {sum('slow' in (r.get('skip_timing') or '') for r in R) / n:.2f}, "
                        f"판정 없음 {sum(not r.get('skip_timing') and not r.get('skip_struct') for r in R) / n:.2f}")
            else:
                said = (f"추가 정지 {total(R, 'xhold_extra') / max(total(R, 'xhold_n'), 1):.2f}, "
                        f"느림 {total(R, 'xhold_slow') / max(total(R, 'xhold_n'), 1):.2f}, "
                        f"못 봄 {1 - (total(R, 'xhold_extra') + total(R, 'xhold_slow')) / max(total(R, 'xhold_n'), 1):.2f}")
            body.append([B2_NAME[c], EXL[e], said, f(mean(R, "rep_acc_other")), f(mean(R, "false_other")),
                         f(mean(R, "false_timing")), f(mean(R, "false_pose"))])
    out.append(("표 B2-2. CP-DTW 가 바꾼 반복(2번째)을 뭐라고 했나, 나머지 반복은 맞았나 (test 20시드)",
                md(["조건", "종목", "2번째 반복의 판정 (클립 비율)", "나머지 반복 판정 정확도", "나머지의 허위 판정 (개/클립)",
                    "허위 빠르기 (전체)", "허위 자세 (전체)"], body)))
    return out


# ---------------------------------------------------------------- B3
B3_LEVEL = (("0", "잡음 없음"), ("n05", "독립 0.5 cm"), ("n10", "독립 1.0 cm"), ("lp10", "저역 통과 1.0 cm"))
B3_KEYS = (("rep_acc", "반복 판정 정확도", 2), ("struct_f1", "구조 F1", 2), ("false_struct", "허위 누락·추가", 2),
           ("false_timing", "허위 빠르기", 2), ("false_pose", "허위 자세", 2), ("false_per_min", "허위 판정 (개/분)", 2))


def level(r):
    """B3 noise level of a row: the tag after "~" / "+" in its condition name, "0" without noise"""
    for sep in ("~", "+"):
        tag = r["cond"].rsplit(sep, 1)[-1] if sep in r["cond"] else None
        if tag in dict(B3_LEVEL):
            return tag
    return "0" if not r.get("noise_cm") else None


def base_cond(r):
    c = r["cond"]
    for tag, _ in B3_LEVEL[1:]:
        c = c.replace("~" + tag, "").replace("+" + tag, "")
    return c


def b3_tables(t1, b3a, t2, b3b):
    """t1 / t2: the noise-free runs of the same engine (track 1 / track 2 without "+n")"""
    out = []
    rows, tol = reported(t1 + b3a)
    for r in rows:
        r["_lv"] = level(r)
    body = []
    for g in ("same", "diff"):
        for lv, name in B3_LEVEL:
            for m in LADDER:
                body.append(["같음" if g == "same" else "다름", name, NAME[m]]
                            + [f(mean(rows, k, group=g, method=m, _lv=lv), d) for k, _, d in B3_KEYS])
    out.append(("표 B3-1. 실험 1 의 9조건에 잡음 (3종목, test 20시드 평균). 잡음은 코치 · 학생 모두에",
                md(["횟수", "잡음", "방법"] + [k[1] for k in B3_KEYS], body)))
    body = []
    for e in EX:
        for lv, name in B3_LEVEL:
            R = pick(rows, exercise=e, method="M", _lv=lv)
            body.append([EXL[e], name, f(mean(R, "rep_acc")), f(mean(R, "false_per_min")),
                         f(mean(R, "n_ckpt_coach"), 1), f(mean(R, "n_ckpt_student"), 1),
                         f(mean(R, "tau"), 2), f(mean(R, "kappa"), 2)])
    out.append(("표 B3-2. CP-DTW 종목별: 잡음에 따라 체크포인트 수와 자동 τ 가 어떻게 움직이나",
                md(["종목", "잡음", "반복 판정 정확도", "허위 판정 (개/분)", "코치 체크포인트", "학생 체크포인트", "τ (°)", "κ"], body)))
    # track 2: graded errors with noise
    R2 = [r for r in t2 + b3b if r["split"] == "test" and r["method"] == "M"]
    for r in R2:
        r["_lv"] = level(r); r["_base"] = base_cond(r)
    conds = [c for c in ("V-E0", "V-R90", "V-R80", "V-R70", "V-R60", "V-X10", "V-X20", "V-X30")]
    body = []
    for c in conds:
        cells = []
        for lv, _ in (("0", ""), ("n10", ""), ("lp10", "")):
            R = pick(R2, _base=c, _lv=lv)
            key = "false_pose" if c == "V-E0" else "pose_rep_recall"
            cells += [f(mean(R, key)), f(mean(R, "false_per_min"))]
        body.append([c] + cells)
    out.append(("표 B3-3. 실험 2 (크기 단계)에 잡음 1.0 cm. 앞 칸 자세 검출률 (V-E0 은 허위 자세 개/클립), 뒤 칸 허위 판정 개/분",
                md(["조건", "잡음 없음: 검출", "잡음 없음: 허위/분", "독립 1.0: 검출", "독립 1.0: 허위/분",
                    "저역 1.0: 검출", "저역 1.0: 허위/분"], body)))
    return out


# ---------------------------------------------------------------- engine fixes: before / after
FIX_KEYS = (("rep_acc", "반복 판정 정확도", 2), ("verdict_ok", "판정 구성 일치율", 2),
            ("false_struct", "허위 누락·추가", 2), ("false_timing", "허위 빠르기", 2), ("false_pose", "허위 자세", 2))


def fix_table(before, after, split="test", method="M", keys=FIX_KEYS, by="exercise", **w):
    """before / after of one engine fix: means of `method` per exercise (or per cond), and the paired
    Wilcoxon p of rep_acc over the same (exercise, cond, seed)"""
    B = pick([r for r in before if r["split"] == split and r["method"] == method], **w)
    A = pick([r for r in after if r["split"] == split and r["method"] == method], **w)
    groups = EX if by == "exercise" else sorted({r[by] for r in A}, key=lambda c: str(c))
    body = []
    for g in groups:
        cells = [f"{f(mean(B, k, **{by: g}), d)} → {f(mean(A, k, **{by: g}), d)}" for k, _, d in keys]
        pb = {(r["exercise"], r["cond"], r["k"]): S.val(r, "rep_acc") for r in pick(B, **{by: g})}
        pa = {(r["exercise"], r["cond"], r["k"]): S.val(r, "rep_acc") for r in pick(A, **{by: g})}
        ks = [k for k in pa if k in pb]
        p = paired_p([pb[k] for k in ks], [pa[k] for k in ks]) if ks else None
        body.append([EXL.get(g, g), len(ks)] + cells + [pf(p)])
    return md([("종목" if by == "exercise" else "조건"), "쌍"] + [k[1] for k in keys] + ["p (반복 판정)"], body)


def main(argv):
    exp = argv[0] if argv else "B1"
    if exp == "B1":
        rows = load("B1", "track1.jsonl")
        for title, t in b1_tables(rows):
            print(f"\n### {title}\n\n{t}")
    elif exp == "B2":
        for title, t in b2_tables(load("B2", "trackb2.jsonl")):
            print(f"\n### {title}\n\n{t}")
    elif exp == "B3":
        t2 = [r for r in load("B3", "track2.jsonl") if not r.get("noise_cm")]
        for title, t in b3_tables(load("B3", "track1.jsonl"), load("B3", "trackb3a.jsonl"), t2, load("B3", "trackb3b.jsonl")):
            print(f"\n### {title}\n\n{t}")
    elif exp == "fix":                                   # python -m eval.btab fix before.jsonl after.jsonl [split] [cond,..]
        before, after = S.load(RES / argv[1]), S.load(RES / argv[2])
        split = argv[3] if len(argv) > 3 else "test"
        w = {"cond": tuple(argv[4].split(","))} if len(argv) > 4 else {}
        print(fix_table(before, after, split=split, **w))
        print()
        print(fix_table(before, after, split=split, by="cond", **w))


if __name__ == "__main__":
    main(sys.argv[1:])
