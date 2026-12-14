"""results/{before,after}/track{1,2}.jsonl -> report/report.html + results/summary.csv.

  .venv\\Scripts\\python report.py

Two experiments (track 1: alignment, CP-DTW vs plain DTW; track 2: the pose judgement), each run before and
after the engine changes of 2026-12-13. Every number in the page is computed here from the rows of the test
seeds, except where the text says dev. Typed in (from checks of single clips): the peak speeds 0.49-0.51 / 0.42
and the 0.2-0.3 of the shallow descent in sections 4 and 5.
"""
import csv
import html
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from conditions import (CONDITIONS, COACH_REPS, DEV, ERR_REPS, NOISE_CM, REP, ROM, ROM_STEPS, SLOW, TEST,   # noqa: E402
                        X_LABEL, X_STEPS)
from eval import charts                                                   # noqa: E402
from eval import summary as S                                             # noqa: E402
from eval.stats import holm, paired_p                                     # noqa: E402
from exercises import EXERCISES                                           # noqa: E402

RES = HERE / "results"
OUT = HERE / "report" / "report.html"
CSV = RES / "summary.csv"
LABEL = {e: EXERCISES[e]["label"] for e in S.EXERCISES}
GROUP = {"same": "같음", "diff": "다름"}
RUNS = ("before", "after")

# ---------------------------------------------------------------- data
R1 = {run: S.load(RES / run / "track1.jsonl") for run in RUNS}
TOL = {run: S.choose_tol(R1[run]) for run in RUNS}
T1 = {run: S.select(R1[run], TOL[run]) for run in RUNS}                    # test seeds, M / D1 / A at the dev tolerance
R2 = {run: S.load(RES / run / "track2.jsonl") for run in RUNS}
T2 = {run: [r for r in R2[run] if r["split"] == "test" and r["method"] == "M"] for run in RUNS}
SWEEP = {p: [r for r in S.load(RES / "dev_sweep" / f"t2_pct{p}.jsonl") if r["method"] == "M"] for p in (50, 90, 100)}
A1, A2 = T1["after"], T2["after"]


def pick(rows, **where):
    return [r for r in rows if all(r[k] in v if isinstance(v, (tuple, list, set)) else r[k] == v for k, v in where.items())]


def m(rows, key, **where):
    c = S.cell(rows, key, **where)
    return None if c[3] == 0 else c[0]


def f2(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def ci(rows, key, **where):
    c = S.cell(rows, key, **where)
    return "–" if c[3] == 0 else f"{c[0]:.2f} <span class='ci'>[{c[1]:.2f}, {c[2]:.2f}]</span>"


def ba(T, key, d=2, **where):
    """'0.46 → 0.14' (before → after); bold where it changed by 0.05 or more."""
    b, a = m(T["before"], key, **where), m(T["after"], key, **where)
    s = f"{f2(b, d)} → {f2(a, d)}"
    return f"<b>{s}</b>" if None not in (b, a) and abs(a - b) >= 0.05 else s


def rng(rows, key, method, **where):
    v = [x for x in (m(rows, key, exercise=e, method=method, **where) for e in S.EXERCISES) if x is not None]
    return "–" if not v else f"{v[0]:.2f}" if max(v) - min(v) < 0.005 else f"{min(v):.2f}–{max(v):.2f}"


def count(rows, pred, **where):
    rs = pick(rows, **where)
    return sum(1 for r in rs if pred(r)), len(rs)


def frac(c):
    return f"{c[0]} / {c[1]}"


def before_after_p(T, key, **where):
    """paired over the same (exercise, condition, seed): (mean before, mean after, Wilcoxon p, n)."""
    b = {(r["exercise"], r["cond"], r["k"]): S.val(r, key) for r in pick(T["before"], **where)}
    a = {(r["exercise"], r["cond"], r["k"]): S.val(r, key) for r in pick(T["after"], **where)}
    keys = [k for k in b if k in a and b[k] is not None and a[k] is not None]
    xb, xa = [b[k] for k in keys], [a[k] for k in keys]
    return float(np.mean(xb)), float(np.mean(xa)), paired_p(xa, xb), len(keys)


pf = lambda p: "–" if p is None else "< 0.001" if p < 0.001 else f"{p:.3f}"
tag = lambda meth: "<span class=m>CP-DTW</span>" if meth == "M" else "일반 DTW"
NOISE = {0.0: "없음", NOISE_CM: f"σ {NOISE_CM} cm"}
EXPECT = {5: 11, 3: 7, 7: 15}                         # checkpoints of a clip with n repetitions

# ---------------------------------------------------------------- summary.csv
K1 = ["rep_acc", "struct_f1", "acc100", "false_per_min", "verdict_ok", "count_correct", "acc100_phase", "slow_hit",
      "det_rate", "fa_rate", "diff_rep_extra", "false_struct", "false_timing", "false_pose", "tau"]
K2 = ["pose_rep_recall", "pose_rep_far", "main_hit", "size_mae", "struct_damage", "det_rate", "fa_rate",
      "false_struct", "false_timing", "false_pose", "tau"]
CSV.parent.mkdir(parents=True, exist_ok=True)
with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["track", "run", "exercise", "cond", "method", "tol", "n", "metric", "mean"])
    for run in RUNS:
        for e in S.EXERCISES:
            for c in S.COND_ORDER:
                for meth in S.METHODS:
                    n = S.cell(T1[run], "rep_acc", exercise=e, cond=c, method=meth)[3]
                    for k in K1:
                        v = m(T1[run], k, exercise=e, cond=c, method=meth)
                        w.writerow([1, run, e, c, meth, "" if meth == "M" else TOL[run][(e, meth)], n, k, "" if v is None else round(v, 4)])
            for c in [c for c in CONDITIONS if CONDITIONS[c]["track"] == 2]:
                n = len(pick(T2[run], exercise=e, cond=c))
                for k in K2:
                    v = m(T2[run], k, exercise=e, cond=c)
                    w.writerow([2, run, e, c, "M", "", n, k, "" if v is None else round(v, 4)])

# ---------------------------------------------------------------- numbers used in the text
n1 = len({(r["exercise"], r["cond"], r["k"]) for r in R1["after"]})
n2 = len({(r["exercise"], r["cond"], r["k"]) for r in R2["after"]})
same_equal = all(abs(m(A1, "rep_acc", exercise=e, group="same", method="M") - m(A1, "rep_acc", exercise=e, group="same", method="D1")) < 1e-9
                 for e in S.EXERCISES)
discard = {run: {meth: count(T1[run], lambda r: r["diff_rep_extra"] == 1.0, cond="C7+P", method=meth) for meth in ("M", "D1")} for run in RUNS}
arb = count(A1, lambda r: r["diff_rep_extra"] == 1.0, cond="C7", method="D1")
miss = {run: count(T1[run], lambda r: r["n_ckpt_student"] < EXPECT[r["count"]], exercise="bench_press", cond=("P", "C3+P", "C7+P"), method="M") for run in RUNS}
stop = {run: count(T1[run], lambda r: r["false_struct"] >= 1, exercise="bench_press", cond=("T", "C3+T", "C7+T"), method="M") for run in RUNS}
stop_t = {run: count(T1[run], lambda r: r["false_timing"] >= 1, exercise="bench_press", cond=("T", "C3+T", "C7+T"), method="M") for run in RUNS}
hold2 = {run: count(T2[run], lambda r: r["struct_damage"] >= 1, exercise="deadlift", noise_cm=NOISE_CM) for run in RUNS}
r60n = {run: count(T2[run], lambda r: r["struct_damage"] >= 1, exercise="bench_press", cond="V-R60+n") for run in RUNS}
tau_low = {run: float(np.mean([r["tau"] <= 3.0 + 1e-9 for r in T1[run] + T2[run] if r["method"] == "M"])) for run in RUNS}
tau_rng = {nz: (min(r["tau"] for r in pick(A2, noise_cm=nz)), max(r["tau"] for r in pick(A2, noise_cm=nz))) for nz in NOISE}

p_rep = [S.paired(A1, "rep_acc", exercise=e, group="diff") for e in S.EXERCISES]
p_rep_h = holm([x[2] for x in p_rep])
p_ver = [S.paired(A1, "verdict_ok", exercise=e, cond="C7+P") for e in S.EXERCISES]
p_ver_h = holm([x[2] for x in p_ver])
p_rest = [S.paired(A1, "verdict_ok", exercise=e, cond=("C3", "C3+T", "C3+P", "C7", "C7+T")) for e in S.EXERCISES]
p_rest_h = holm([x[2] for x in p_rest])
p_far = [before_after_p(T2, "pose_rep_far", exercise=e, noise_cm=NOISE_CM) for e in S.EXERCISES]
p_far_h = holm([x[2] for x in p_far])
p_rec = [before_after_p(T2, "pose_rep_recall", exercise=e, factor=("rom", "main")) for e in S.EXERCISES]
p_rec_h = holm([x[2] for x in p_rec])


def sweep_row(p):
    rec = float(np.nanmean([r["pose_rep_recall"] for r in SWEEP[p] if r["factor"] != "none"]))
    far = float(np.nanmean([r["pose_rep_far"] for r in SWEEP[p]]))
    return rec, far, rec - far


# ---------------------------------------------------------------- figures
groups6 = [f"{LABEL[e]} · {GROUP[g]}" for e in S.EXERCISES for g in S.GROUPS]
fig1 = charts.grouped_bars("반복 판정 정확도 (순서 약속 기준, 수정 후)", groups6, ["CP-DTW", "일반 DTW"],
                           [[m(A1, "rep_acc", exercise=e, group=g, method=meth) for e in S.EXERCISES for g in S.GROUPS]
                            for meth in ("M", "D1")], w=860, h=300)
fig2 = charts.grouped_bars("C7+P: 얕은 반복을 '추가'로 돌린 비율 (수정 후)", [LABEL[e] for e in S.EXERCISES], ["CP-DTW", "일반 DTW"],
                           [[m(A1, "diff_rep_extra", exercise=e, cond="C7+P", method=meth) for e in S.EXERCISES]
                            for meth in ("M", "D1")], w=560, h=280)
sizes = {"rom": ROM_STEPS, "main": X_STEPS}
xl = {"rom": [f"{round(a * 100)}%" for a in ROM_STEPS], "main": [f"{d}°" for d in X_STEPS]}
panels = [(f"{LABEL[e]} · {'가동 범위' if fac == 'rom' else X_LABEL[e]}", list(range(len(sizes[fac]))), xl[fac],
           [[m(A2, "pose_rep_recall", exercise=e, factor=fac, size=s, noise_cm=nz) for s in sizes[fac]] for nz in NOISE])
          for fac in ("rom", "main") for e in S.EXERCISES]
fig3 = charts.line_chart("오류 크기별 오류 반복 검출률 (수정 후)", panels, ["잡음 없음", f"잡음 σ {NOISE_CM} cm"], w=1000, cols=3, ph=210,
                         end_labels=False)
fig4 = charts.grouped_bars("정상 반복 오경보율", [f"{LABEL[e]} · 잡음 {NOISE[nz]}" for e in S.EXERCISES for nz in NOISE],
                           ["수정 전", "수정 후"],
                           [[m(T2[run], "pose_rep_far", exercise=e, noise_cm=nz) for e in S.EXERCISES for nz in NOISE] for run in RUNS],
                           w=860, h=300)


# ---------------------------------------------------------------- tables
def t1_main():
    out = ["<table><tr><th rowspan='2'>종목</th><th rowspan='2'>횟수</th><th rowspan='2'>방법</th>"
           "<th colspan='4' class='hd-a'>순서 약속 기준</th><th colspan='3' class='hd-b'>순서 무관</th></tr>"
           "<tr><th class='num'>반복 판정 정확도 ↑ <span class='ci'>[95% CI]</span></th><th class='num'>구조 F1 ↑</th><th class='num'>정렬 정확도 ↑</th>"
           "<th class='num'>허위 판정 / 분 ↓</th><th class='num'>판정 구성 일치율 ↑</th><th class='num'>누락 · 추가 개수 ↑</th><th class='num'>위상 정렬 ↑</th></tr>"]
    for e in S.EXERCISES:
        for g in S.GROUPS:
            for meth in ("M", "D1"):
                w = dict(exercise=e, group=g, method=meth)
                first = (f"<td rowspan='4'>{LABEL[e]}</td>" if (g, meth) == ("same", "M") else "") + \
                        (f"<td rowspan='2'>{'<b>다름</b>' if g == 'diff' else '같음'}</td>" if meth == "M" else "")
                out.append(f"<tr{' class=key' if g == 'diff' else ''}>{first}<td>{tag(meth)}</td>"
                           f"<td class='num'>{ci(A1, 'rep_acc', **w)}</td>"
                           + "".join(f"<td class='num'>{f2(m(A1, k, **w))}</td>" for k in
                                     ("struct_f1", "acc100", "false_per_min", "verdict_ok", "count_correct", "acc100_phase")) + "</tr>")
    return "\n".join(out) + "</table>"


def t1_detect():
    cols = ("T", "C3+T", "C7+T", "P", "C3+P", "C7+P", "P", "C3+P", "C7+P")
    out = ["<table><tr><th rowspan='2'>종목</th><th rowspan='2'>방법</th><th colspan='3' class='num'>느린 반복 검출 ↑</th>"
           "<th colspan='3' class='num'>자세 차이 검출률 ↑</th><th colspan='3' class='num'>얕은 반복을 '추가'로 돌린 비율 ↓</th></tr><tr>"
           + "".join(f"<th class='num'>{c}</th>" for c in cols) + "</tr>"]
    for e in S.EXERCISES:
        for meth in ("M", "D1"):
            keys = ["slow_hit"] * 3 + ["det_rate"] * 3 + ["diff_rep_extra"] * 3
            out.append("<tr>" + (f"<td rowspan='2'>{LABEL[e]}</td>" if meth == "M" else "") + f"<td>{tag(meth)}</td>"
                       + "".join(f"<td class='num'>{f2(m(A1, k, exercise=e, cond=c, method=meth))}</td>" for k, c in zip(keys, cols)) + "</tr>")
    return "\n".join(out) + "</table>"


def t1_before_after():
    out = ["<table><tr><th>종목</th><th>횟수</th><th>방법</th><th class='num'>반복 판정 정확도 ↑</th><th class='num'>구조 F1 ↑</th>"
           "<th class='num'>판정 구성 일치율 ↑</th><th class='num'>허위 판정 / 분 ↓</th></tr>"]
    for e in S.EXERCISES:
        for g in S.GROUPS:
            for meth in ("M", "D1"):
                w = dict(exercise=e, group=g, method=meth)
                first = (f"<td rowspan='4'>{LABEL[e]}</td>" if (g, meth) == ("same", "M") else "") + \
                        (f"<td rowspan='2'>{GROUP[g]}</td>" if meth == "M" else "")
                out.append(f"<tr>{first}<td>{tag(meth)}</td>" + "".join(
                    f"<td class='num'>{ba(T1, k, **w)}</td>" for k in ("rep_acc", "struct_f1", "verdict_ok", "false_per_min")) + "</tr>")
    return "\n".join(out) + "</table>"


def t2_far():
    out = ["<table><tr><th>종목</th><th>잡음</th><th class='num'>정상 반복 오경보율 ↓ (전 조건)</th><th class='num'>그중 차이 없는 클립 (E0)</th>"
           "<th class='num'>구조 훼손율 ↓</th><th class='num'>τ (°)</th></tr>"]
    for e in S.EXERCISES:
        for nz in NOISE:
            w = dict(exercise=e, noise_cm=nz)
            out.append("<tr>" + (f"<td rowspan='2'>{LABEL[e]}</td>" if nz == 0.0 else "") + f"<td>{NOISE[nz]}</td>"
                       f"<td class='num'>{ba(T2, 'pose_rep_far', **w)}</td><td class='num'>{ba(T2, 'pose_rep_far', factor='none', **w)}</td>"
                       f"<td class='num'>{ba(T2, 'struct_damage', **w)}</td><td class='num'>{ba(T2, 'tau', **w)}</td></tr>")
    return "\n".join(out) + "</table>"


def t2_recall():
    out = ["<table><tr><th rowspan='2'>종목</th><th rowspan='2'>잡음</th><th colspan='4' class='num'>가동 범위 부족</th>"
           "<th colspan='3' class='num'>주동 부위 오류 (스쿼트 · 데드리프트: 상체 숙임, 벤치프레스: 팔 치우침)</th></tr><tr>"
           + "".join(f"<th class='num'>{x}</th>" for x in xl["rom"] + xl["main"]) + "</tr>"]
    for e in S.EXERCISES:
        for nz in NOISE:
            out.append("<tr>" + (f"<td rowspan='2'>{LABEL[e]}</td>" if nz == 0.0 else "") + f"<td>{NOISE[nz]}</td>" + "".join(
                f"<td class='num'>{ba(T2, 'pose_rep_recall', exercise=e, noise_cm=nz, factor=fac, size=s)}</td>"
                for fac in ("rom", "main") for s in sizes[fac]) + "</tr>")
    return "\n".join(out) + "</table>"


def t2_bone():
    out = ["<table><tr><th rowspan='2'>종목</th><th rowspan='2'>잡음</th><th colspan='2' class='num'>주동 부위 지목 ↑</th>"
           "<th colspan='2' class='num'>크기 오차 (°) ↓</th></tr><tr>" + "<th class='num'>가동 범위</th><th class='num'>주동 부위 오류</th>" * 2 + "</tr>"]
    for e in S.EXERCISES:
        for nz in NOISE:
            out.append("<tr>" + (f"<td rowspan='2'>{LABEL[e]}</td>" if nz == 0.0 else "") + f"<td>{NOISE[nz]}</td>" + "".join(
                f"<td class='num'>{ba(T2, k, exercise=e, noise_cm=nz, factor=fac)}</td>"
                for k in ("main_hit", "size_mae") for fac in ("rom", "main")) + "</tr>")
    return "\n".join(out) + "</table>"


def tol_table():
    tols = sorted({r["tol"] for r in R1["after"] if r["method"] == "D1"})
    out = ["<table><tr><th>종목</th><th>dev 에서 고른 값</th>" + "".join(f"<th class='num'>{t} s</th>" for t in tols) + "</tr>"]
    for e in S.EXERCISES:
        d = pick(R1["after"], exercise=e, method="D1", split="test", group="diff")
        out.append(f"<tr><td>{LABEL[e]}</td><td>{TOL['after'][(e, 'D1')]} s</td>" + "".join(
            f"<td class='num'>{S.mean(pick(d, tol=t), 'rep_acc'):.2f}</td>" for t in tols) + "</tr>")
    return "\n".join(out) + "</table>"


stat_rows = "".join(
    f"<tr><td>{LABEL[e]}</td><td class='num'>{a[0]:.2f}</td><td class='num'>{a[1]:.2f}</td><td class='num'>{pf(ph)}</td>"
    f"<td class='num'>{b[0]:.2f}</td><td class='num'>{b[1]:.2f}</td><td class='num'>{pf(bh)}</td>"
    f"<td class='num'>{c[0]:.2f}</td><td class='num'>{c[1]:.2f}</td><td class='num'>{pf(ch)}</td></tr>"
    for e, a, ph, b, bh, c, ch in zip(S.EXERCISES, p_rep, p_rep_h, p_ver, p_ver_h, p_rest, p_rest_h))
ba_rows = "".join(
    f"<tr><td>{LABEL[e]}</td><td class='num'>{a[0]:.2f}</td><td class='num'>{a[1]:.2f}</td><td class='num'>{pf(ah)}</td><td class='num'>{a[3]}</td>"
    f"<td class='num'>{b[0]:.2f}</td><td class='num'>{b[1]:.2f}</td><td class='num'>{pf(bh)}</td><td class='num'>{b[3]}</td></tr>"
    for e, a, ah, b, bh in zip(S.EXERCISES, p_far, p_far_h, p_rec, p_rec_h))
sweep_rows = "".join(f"<tr><td>{p} ({'중앙값, 수정 전' if p == 50 else '90번째 백분위' if p == 90 else '최댓값, 채택'})</td>"
                     + "".join(f"<td class='num'>{v:.3f}</td>" for v in sweep_row(p)) + "</tr>" for p in (50, 90, 100))
small = lambda run: f2(m(T2[run], "pose_rep_recall", factor="main", size=10))
small90 = lambda run: f2(m(T2[run], "pose_rep_recall", factor="rom", size=0.9))

CSS = """
:root { --ink:#1c2330; --sub:#5b6676; --line:#dfe4ec; --bg:#f6f7fa; --card:#fff; --accent:#1f6feb; --accent-bg:#eaf2ff;
        --fg:#1c2330; --muted:#5b6676; --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); line-height:1.65; font-size:15px;
       font-family:"Pretendard","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif; }
main { max-width:1060px; margin:0 auto; padding:40px 24px 80px; }
h1 { font-size:28px; margin:0 0 6px; letter-spacing:-0.3px; }
h2 { font-size:20px; margin:44px 0 12px; padding-top:18px; border-top:1px solid var(--line); }
h3 { font-size:16px; margin:22px 0 8px; }
p { margin:8px 0; } ul,ol { margin:6px 0; padding-left:22px; } li { margin:4px 0; }
.meta { color:var(--sub); font-size:13px; }
.lead { font-size:16px; background:var(--card); border:1px solid var(--line); border-left:4px solid var(--accent);
        border-radius:8px; padding:14px 18px; margin:18px 0; }
.lead ol { margin:6px 0 0; }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); margin:10px 0 14px; font-size:13.5px; }
th,td { padding:7px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { background:#eef1f6; font-weight:600; }
td.num,th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
tr.key td { background:#f7faff; }
.hd-a { text-align:center; } .hd-b { text-align:center; background:#f4efe6; }
.ci { color:var(--sub); font-size:12px; font-weight:400; }
.m { color:var(--accent); font-weight:700; }
.fig { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin:12px 0; }
.fig p { color:var(--sub); font-size:13px; margin:6px 2px 0; }
.note { background:#fff6e0; border:1px solid #f0d9a4; color:#5c3a00; border-radius:8px; padding:10px 14px; margin:12px 0; font-size:14px; }
code { background:#eef1f6; padding:1px 5px; border-radius:4px; font-size:13px; font-family:Consolas,"D2Coding",monospace; }
pre { background:#10151f; color:#e6ebf3; padding:14px 16px; border-radius:8px; overflow-x:auto; font-size:13px; }
pre code { background:none; color:inherit; padding:0; }
@media (max-width:760px) { table { display:block; overflow-x:auto; } }
"""

HTML = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CP-DTW 투 트랙 실험 결과</title><style>{CSS}</style></head><body><main>

<h1>CP-DTW 투 트랙 실험 결과 — 수정 전후</h1>
<p class="meta">스쿼트 · 데드리프트 · 벤치프레스 · 실험 1 (정렬) {n1}쌍 + 실험 2 (자세 판정) {n2}쌍 · 엔진 수정 전과 후에 한 번씩 ·
수치는 test 시드 {len(TEST)}개 기준 · 계획: <code>two_track_plan.md</code>, <code>plan.html</code></p>

<div class="lead"><b>결과 네 줄</b>
<ol>
  <li><b>실험 1 (정렬).</b> 횟수가 같으면 CP-DTW 와 일반 DTW 는 같다. 횟수가 다르면 "앞에서부터 순서대로 짝짓는다"는 기준에서 CP-DTW 만 맞는다 (반복 판정 정확도 {rng(A1, 'rep_acc', 'M', group='diff')} 대 {rng(A1, 'rep_acc', 'D1', group='diff')}). 순서와 무관하게 남는 차이는 하나다: 7회 중 하나가 얕을 때 일반 DTW 는 그 반복을 {frac(discard['after']['D1'])}쌍에서 '추가'로 돌린다 (CP-DTW {frac(discard['after']['M'])}).</li>
  <li><b>실험 2 (자세 판정).</b> 잡음이 없으면 정상 반복 오경보율은 {rng(T2['before'], 'pose_rep_far', 'M', noise_cm=0.0)} 로 낮고, 스쿼트 · 데드리프트는 20° 이상 · 가동 범위 80% 이하의 오류를 모두 찾는다. 수정 전 엔진은 벤치프레스의 가동 범위 60% 반복을 {f2(m(T2['before'], 'pose_rep_recall', exercise='bench_press', cond='V-R60'))} 만 찾았다. 관절 좌표에 σ {NOISE_CM} cm 잡음을 넣자 수정 전 엔진은 정상 반복의 {rng(T2['before'], 'pose_rep_far', 'M', noise_cm=NOISE_CM)} 에 자세 판정을 붙였다.</li>
  <li><b>코드 수정 3건.</b> ① 얕은 반복의 방향 전환 검출 ② 정지 판정의 비대칭 ③ 자세 허용 오차 τ 의 추정. 벤치프레스 얕은 반복의 누락은 {frac(miss['before'])} → {frac(miss['after'])}쌍, 잡음 조건의 오경보율은 {rng(T2['before'], 'pose_rep_far', 'M', noise_cm=NOISE_CM)} → {rng(T2['after'], 'pose_rep_far', 'M', noise_cm=NOISE_CM)} 이 됐다.</li>
  <li><b>대가와 남은 것.</b> τ 가 커지면서 가장 작은 오류(10°)의 검출률은 {small('before')} → {small('after')} 로 내려갔다. 벤치프레스의 가동 범위 60% + 잡음 조건은 여전히 구조 판정이 깨진다 ({frac(r60n['after'])}쌍).</li>
</ol></div>

<h2>1. 설정</h2>
<table><tr><th></th><th>실험 1 — 정렬</th><th>실험 2 — 자세 판정</th></tr>
<tr><td>질문</td><td>반복 구조가 다를 때 누가 맞게 짝짓는가</td><td>정렬이 맞았을 때 자세가 다른 곳을 얼마나 작은 크기부터, 어느 부위로, 몇 도로 찾는가. 차이가 없을 때 조용한가</td></tr>
<tr><td>코치 · 학생</td><td>코치 {COACH_REPS}회. 학생 5 / 3 / 7회</td><td>둘 다 {COACH_REPS}회 (정렬 문제를 섞지 않는다)</td></tr>
<tr><td>넣는 차이</td><td>없음 / {REP}번째 반복 ×{SLOW} 느리게 (T) / {REP}번째 반복 가동 범위 {int(ROM * 100)}% (P)</td>
    <td>{' · '.join(map(str, ERR_REPS))}번째 반복에만: 가동 범위 {' / '.join(xl['rom'])}, 주동 부위 오류 {' / '.join(xl['main'])}. 나머지 반복과 락아웃 자세는 정상</td></tr>
<tr><td>조건 수</td><td>9개</td><td>8개 × 잡음 2단계 (없음 / 관절 좌표마다 σ {NOISE_CM} cm, 프레임마다 독립) = 16개</td></tr>
<tr><td>방법</td><td>CP-DTW (서비스 설정) 대 일반 DTW (같은 특징 · 같은 판정, 경로를 따라 체크포인트를 짝지음)</td><td>CP-DTW (서비스 설정) 하나. 비교 대상 없이 판정 단계의 성능을 잰다</td></tr>
<tr><td>쌍 수</td><td>3종목 × 9 × 시드 30 = {n1}</td><td>3종목 × 16 × 시드 30 = {n2}</td></tr></table>
<ul>
  <li><b>시드</b> — dev {len(DEV)}개로 고를 것을 고르고 (일반 DTW 의 허용 오차, 엔진 수정 내용과 설정값), test {len(TEST)}개로 보고한다. test 는 수정 전에 한 번, 수정 후에 한 번 돌렸다.</li>
  <li><b>생성기 검증</b> — 3종목 모두 정답 경로로 채점하면 정렬 정확도가 0.99 이상, 클립을 자기 자신과 비교하면 판정이 0개다 (<code>check_setup.py</code>).</li>
  <li>아래 표에서 "a → b" 는 수정 전 → 수정 후이고, 0.05 이상 바뀐 칸을 굵게 적었다.</li>
</ul>

<h2>2. 실험 1 — 정렬: CP-DTW 대 일반 DTW (수정 후 엔진)</h2>
<div class="note"><b>읽는 법.</b> 반복이 서로 같아서 "처음 두 번이 빠졌다"와 "끝 두 번이 빠졌다"는 자세만으로 구별되지 않는다. 왼쪽 네 지표는 "앞에서부터 순서대로 짝짓고 남는 끝이 누락 · 추가"라는 약속으로 채점하고, 오른쪽 세 지표는 그 약속과 무관하다. 일반 DTW 의 낮은 점수는 대부분 다른 자리에 놓았기 때문이지 깨졌기 때문이 아니다.</div>
<h3>표 1. 종목 × 횟수 × 방법</h3>
{t1_main()}
<div class="fig">{fig1}<p>그림 1. 반복 판정 정확도. 횟수가 같으면 두 막대가 {'같고' if same_equal else '거의 같고'}, 다르면 일반 DTW 만 내려간다 (순서 약속 기준).</p></div>
<h3>표 2. 넣은 차이를 찾았는가</h3>
{t1_detect()}
<div class="fig">{fig2}<p>그림 2. 학생이 7회를 하고 2번째가 얕을 때, 그 반복을 '추가'로 돌린 비율. 일반 DTW 는 가장 안 맞는 반복을 짝 없는 쪽으로 돌리므로 자세 차이를 보고하지 못한다. 차이가 없는 C7 에서도 2번째 반복을 {frac(arb)}쌍에서 '추가'로 골랐다.</p></div>
<h3>표 3. 통계 (CP-DTW 대 일반 DTW, 같은 쌍끼리 Wilcoxon, 종목 3개에 Holm 보정)</h3>
<table><tr><th rowspan="2">종목</th><th colspan="3" class="num">반복 판정 정확도, 횟수 다름 (n = {p_rep[0][3]})</th><th colspan="3" class="num">판정 구성 일치율, C7+P (n = {p_ver[0][3]})</th><th colspan="3" class="num">판정 구성 일치율, 나머지 5조건 (n = {p_rest[0][3]})</th></tr>
<tr>{"<th class='num'>CP-DTW</th><th class='num'>일반 DTW</th><th class='num'>p</th>" * 3}</tr>{stat_rows}</table>
<ul>
  <li>횟수가 같으면 차이가 없다. 횟수가 다르면 순서 약속 기준으로 CP-DTW 가 앞서고, 순서와 무관한 지표는 C7+P 에서만 갈린다.</li>
  <li>느린 반복은 횟수가 달라도 두 방법 모두 찾는다. 빠르기 판정에서는 우위가 없다.</li>
  <li>두 방법은 체크포인트 검출과 판정 규칙을 함께 쓰므로, 4장의 수정은 두 방법에 똑같이 들어갔다. 위 결론은 수정 전후로 같다 (5장 표 8).</li>
</ul>

<h2>3. 실험 2 — 자세 판정 단계</h2>
<h3>표 4. 차이가 없는 반복에서 조용한가</h3>
{t2_far()}
<div class="fig">{fig4}<p>그림 3. 정상 반복 오경보율: 오류를 넣지 않은 반복(1 · 3 · 5번째, E0 는 5개 모두)에 자세 판정이 붙은 비율.</p></div>
<h3>표 5. 오류를 넣은 반복을 찾는가 (오류 반복 검출률, 수정 전 → 수정 후)</h3>
{t2_recall()}
<div class="fig">{fig3}<p>그림 4. 수정 후 엔진의 오류 크기별 검출률. 가로축은 왼쪽이 작은 오류다. 서비스가 화면에 보여 주는 최소 각도는 8° 다.</p></div>
<h3>표 6. 어느 부위를, 몇 도로 보고하는가</h3>
{t2_bone()}
<ul>
  <li><b>주동 부위 지목</b>은 수정 전후 모두 {min(m(T2[run], 'main_hit', exercise=e, noise_cm=nz, factor=fac) for run in RUNS for e in S.EXERCISES for nz in NOISE for fac in ('rom', 'main')):.2f} 이상이다. 자세 판정이 붙었다면 부위는 맞게 짚는다.</li>
  <li><b>크기 오차</b>는 대부분 0.4–2.5° 다. 보고하는 각도는 코치와의 차이이고 정답은 학생 자신의 정상 자세와의 차이라서, 두 사람의 자연 변동만큼은 원래 어긋난다. 벤치프레스 잡음 조건의 가동 범위 오차가 큰 것은 60% 조건 때문이다 (그 조건만 {f2(m(A2, 'size_mae', exercise='bench_press', cond='V-R60+n'), 1)}°, 5장 "고치지 못한 것").</li>
  <li>엔진이 내는 <code>pose.worst</code> 는 주동 뼈를 가리지 않고 가장 큰 두 뼈를 적는다. 상체 숙임에서는 머리 · 팔이 먼저 나온다. 서비스는 뼈 목록에서 주동 뼈를 앞세워 다시 고르므로 화면에는 영향이 없다 (위 지표는 서비스 규칙으로 쟀다).</li>
</ul>
<h3>표 7. 수정 전후 통계 (같은 쌍끼리 Wilcoxon, 종목 3개에 Holm 보정)</h3>
<table><tr><th rowspan="2">종목</th><th colspan="4" class="num">정상 반복 오경보율, 잡음 조건</th><th colspan="4" class="num">오류 반복 검출률, 오류 조건 전체</th></tr>
<tr>{"<th class='num'>수정 전</th><th class='num'>수정 후</th><th class='num'>p</th><th class='num'>n</th>" * 2}</tr>{ba_rows}</table>

<h2>4. 코드에서 찾은 문제와 수정</h2>
<p>모두 <code>engine/pipeline/motion_scoring/motion_scoring/</code> 이다. 엔진 자체 테스트 33개는 수정 후에도 전부 통과한다.</p>
<table><tr><th style="width:22%">문제 (어느 실험에서 드러났나)</th><th style="width:30%">원인</th><th style="width:26%">수정</th><th>효과 (test, 수정 전 → 후)</th></tr>
<tr><td><b>① 얕은 반복이 통째로 '누락'된다</b><br>실험 1 벤치프레스 P, 실험 2 가동 범위 60–70%</td>
    <td>방향 전환은 양쪽 동작의 최고 속도가 둘 다 기준 속도의 0.5배 이상일 때만 인정했다. 벤치프레스는 내리는 속도가 미는 속도의 절반쯤이고, 가동 범위가 줄면 더 느려져 그 문턱에 걸린다 (70%: 0.49–0.51, 60%: 약 0.42)</td>
    <td><code>step2_checkpoints.turns</code>: 빠른 쪽이 0.5배 이상이면 느린 쪽은 0.3배 이상이면 된다 (<code>Config.wall_ratio = 0.6</code>)</td>
    <td>실험 1 벤치프레스 얕은 반복의 최저점 누락 {frac(miss['before'])} → {frac(miss['after'])}쌍, 구조 F1 {ba(T1, 'struct_f1', exercise='bench_press', cond=('P', 'C3+P', 'C7+P'), method='M')}.<br>실험 2 벤치프레스 60% 검출률 {ba(T2, 'pose_rep_recall', exercise='bench_press', cond='V-R60')}</td></tr>
<tr><td><b>② '코치에게 없는 정지'가 잘못 나온다</b><br>실험 1 벤치프레스 T, 실험 2 데드리프트 + 잡음</td>
    <td>정지가 0.35초 이상이면 '정지', 아니면 '방향 전환'으로 클립마다 따로 정한다. 코치 0.3초 · 학생 0.4초면 종류가 갈린다. 코치만 정지인 경우는 길이 비율로 다시 판정했는데, 학생만 정지인 경우는 곧바로 '추가'였다</td>
    <td><code>step5_segments._hold</code>, <code>_timing</code>: 학생만 정지인 경우도 같은 비율 규칙으로 다시 판정한다. 코치의 감속 구간이 학생 정지의 절반 이상이면 같은 정지로 보고 길이만 비교한다</td>
    <td>실험 2 데드리프트 잡음 조건의 구조 훼손 {frac(hold2['before'])} → {frac(hold2['after'])}쌍.<br>실험 1 벤치프레스 느린 반복의 '없는 정지' {frac(stop['before'])} → {frac(stop['after'])}쌍</td></tr>
<tr><td><b>③ 잡음이 있으면 정상 반복에 자세 판정이 붙는다</b><br>실험 2 잡음 조건, 실험 1 의 E0</td>
    <td>τ 는 코치가 같은 자리에 다시 왔을 때의 자세 차이로 정하는데, 그 <b>중앙값</b> × 1.3 을 썼다. 코치 자신의 반복 절반이 τ 근처이거나 넘는다. 수정 전에는 전체의 {tau_low['before'] * 100:.0f}% 에서 τ 가 하한 3.0° 에 붙었다</td>
    <td><code>pipeline.estimate_tau</code>: 중앙값 대신 최댓값을 쓴다 (<code>Config.tau_pct = 100</code>). 코치 자신의 반복끼리 다른 만큼은 차이로 보지 않는다</td>
    <td>잡음 조건 오경보율: 스쿼트 {ba(T2, 'pose_rep_far', exercise='squat', noise_cm=NOISE_CM)}, 벤치프레스 {ba(T2, 'pose_rep_far', exercise='bench_press', noise_cm=NOISE_CM)}, 데드리프트 {ba(T2, 'pose_rep_far', exercise='deadlift', noise_cm=NOISE_CM)} (변화 없음).<br>τ 는 잡음 없음 {tau_rng[0.0][0]:.1f}–{tau_rng[0.0][1]:.1f}°, 잡음 있음 {tau_rng[NOISE_CM][0]:.1f}–{tau_rng[NOISE_CM][1]:.1f}°</td></tr></table>
<p><b>τ 설정값은 dev 시드로 골랐다.</b> 기준은 "오류 반복 검출률 − 정상 반복 오경보율"이 가장 큰 값 (실험 2, dev {len(DEV)}개, ① ② 는 적용한 상태):</p>
<table><tr><th>tau_pct</th><th class="num">오류 반복 검출률</th><th class="num">정상 반복 오경보율</th><th class="num">차이</th></tr>{sweep_rows}</table>
<p>90 과 100 은 사실상 동점이다. 서비스가 8° 미만의 차이는 화면에 내지 않으므로 오경보가 적은 100 을 택했다. <code>wall_ratio</code> 는 여러 값을 비교하지 않고, 위 속도 측정에서 60% 까지 잡히도록 한 번 정했다.</p>

<h2>5. 수정 전후 종합</h2>
<h3>표 8. 실험 1 (수정 전 → 수정 후)</h3>
{t1_before_after()}
<h3>좋아진 것</h3>
<ul>
  <li>벤치프레스에서 얕은 반복이 '누락'으로 나오던 문제가 없어졌다 ({frac(miss['before'])} → {frac(miss['after'])}쌍). 그 결과 C7+P 에서 CP-DTW 가 얕은 반복을 '추가'로 돌린 경우도 {frac(discard['before']['M'])} → {frac(discard['after']['M'])}쌍이 됐다.</li>
  <li>잡음이 있을 때 정상 반복 오경보율이 내려갔다 (표 4, 표 7).</li>
  <li>정지 길이가 0.35초 근처일 때 구조 판정이 흔들리던 문제가 줄었다 (데드리프트 잡음 조건 {frac(hold2['before'])} → {frac(hold2['after'])}쌍).</li>
</ul>
<h3>나빠진 것</h3>
<ul>
  <li><b>작은 오류의 검출률.</b> τ 가 커져서 10° 오류는 {small('before')} → {small('after')}, 가동 범위 90% 는 {small90('before')} → {small90('after')} 이 됐다 (표 5). 20° 이상 · 80% 이하는 내려가지 않았다.</li>
  <li><b>벤치프레스 느린 반복의 정지.</b> '없는 정지'는 줄었지만 ({frac(stop['before'])} → {frac(stop['after'])}쌍), 같은 정지로 인정된 경우에는 "정지가 길다(느림)"는 판정이 붙는다. 반복 전체가 느리므로 틀린 말은 아니지만, 정답은 그 정지를 판정 대상으로 두지 않아서 허위 빠르기 판정으로 집계된다 (허위 빠르기 판정이 있는 클립 {frac(stop_t['before'])} → {frac(stop_t['after'])}쌍).</li>
</ul>
<h3>고치지 못한 것</h3>
<ul>
  <li><b>벤치프레스 가동 범위 60% + 잡음.</b> 얕은 반복의 내리는 속도(기준의 0.2–0.3배)가 "정지" 문턱 근처라서, 잡음이 있으면 내리는 구간 일부가 긴 정지로 잡힌다. 구조 훼손 {frac(r60n['before'])} → {frac(r60n['after'])}쌍.</li>
  <li><b>잡음 조건의 오경보는 0 이 아니다.</b> 벤치프레스는 {f2(m(A2, 'pose_rep_far', exercise='bench_press', noise_cm=NOISE_CM))} 이 남는다. 팔 뼈가 짧아 같은 좌표 잡음이 더 큰 각도 잡음이 된다. 데드리프트는 {ba(T2, 'pose_rep_far', exercise='deadlift', noise_cm=NOISE_CM)} 로 그대로다: 코치의 반복끼리 차이가 작아 τ 가 수정 후에도 하한 근처({f2(m(A2, 'tau', exercise='deadlift', noise_cm=NOISE_CM))}°)에 머문다. 수정 후에도 전체의 {tau_low['after'] * 100:.0f}% 에서 τ 는 하한 3.0° 다.</li>
  <li><b>구간 단위 자세 검출률은 1 이 아니다.</b> 오류가 있는 반복 안에서도 락아웃 근처 구간은 차이가 작아 판정이 붙지 않는다 (표 2 의 자세 차이 검출률). 반복 단위로는 찾는다.</li>
</ul>

<h2>6. 지표 정의</h2>
<table><tr><th style="width:9%">실험</th><th style="width:19%">지표</th><th>정의</th></tr>
<tr><td rowspan="7">1</td><td>반복 판정 정확도</td><td>반복마다 붙은 판정(일치 · 누락 · 추가 · 느림 · 자세 다름)이 정답과 같은 비율. 분모는 학생 반복 수 + 코치 반복 수. 순서 약속 기준</td></tr>
<tr><td>구조 F1</td><td>누락 · 추가된 반복을 맞혔는가 (구간이 겹치면 맞음). 순서 약속 기준</td></tr>
<tr><td>정렬 정확도</td><td>학생 프레임의 대응 코치 프레임이 정답과 0.1초 이내인 비율. 순서 약속 기준</td></tr>
<tr><td>허위 판정 / 분</td><td>정답에 없는 구조 · 빠르기 · 자세 판정의 수를 학생 영상 길이(분)로 나눈 값</td></tr>
<tr><td>판정 구성 일치율</td><td>누락 · 추가 · 느림 · 자세 다름 판정의 <b>개수</b>가 정답과 모두 같은 클립의 비율. 어느 반복인지는 묻지 않는다</td></tr>
<tr><td>위상 정렬</td><td>움직이는 프레임이 코치의 <b>아무 반복이든</b> 같은 동작 지점(0.1초 이내)에 맞춰진 비율</td></tr>
<tr><td>'추가'로 돌린 비율</td><td>차이를 넣은 반복(2번째)이 '추가'로 판정된 클립의 비율</td></tr>
<tr><td rowspan="5">2</td><td>오류 반복 검출률</td><td>오류를 넣은 반복 중, 자세 판정이 붙은 구간이 그 반복과 0.1초 이상 겹치는 비율</td></tr>
<tr><td>정상 반복 오경보율</td><td>오류를 넣지 않은 반복 중, 같은 기준으로 자세 판정이 붙은 비율</td></tr>
<tr><td>주동 부위 지목</td><td>자세 판정이 맞게 붙은 구간에서, 서비스가 첫 번째로 보여 주는 뼈(주동 뼈 우선 · 각도 큰 순서)가 오류가 실제로 바꾼 주동 뼈인 비율 (정답 변화가 가장 큰 주동 뼈의 절반 이상 바뀐 뼈)</td></tr>
<tr><td>크기 오차</td><td>오류가 가장 크게 바꾼 주동 뼈에 대해, 보고한 각도와 정답 각도(구간 안에서 0.1초 이상 유지된 최댓값)의 평균 절대 차이</td></tr>
<tr><td>구조 훼손율</td><td>자세만 바꿨는데 누락 · 추가 판정이 하나라도 나온 클립의 비율</td></tr></table>

<h2>7. 계획 대비 바뀐 것과 해석의 범위</h2>
<ul>
  <li><b>실험 1 의 순서 무관 지표 3개</b>는 처음 test 결과를 본 뒤에 추가했다. 사전에 정한 지표가 아니다.</li>
  <li><b>실험 2 의 주동 부위 지목 · 크기 오차 정의</b>는 시드 2개의 시험 실행을 본 뒤 고쳤다. 처음 정의는 좌우 대칭 오류에서 동점이 나왔고, 최댓값과 평균을 비교하고 있었다. 주동 부위 오류도 처음에는 락아웃 자세까지 바꿔서 옆 반복의 정지를 건드렸기에, 내려가면서 커지고 올라오면서 사라지도록 바꿨다.</li>
  <li><b>일반 DTW 의 허용 오차</b>는 dev 에서 종목별로 고른다 (동점이면 가운데 값). test 결론은 값에 따라 달라지지 않는다:</li>
</ul>
{tol_table()}
<ul>
  <li><b>순서 약속은 서비스 요구이지 물리적 사실이 아니다.</b> 처음 · 중간에서 빠진 반복은 다루지 않았고, 그 경우에는 CP-DTW 도 위치를 맞히지 못한다 (11월 표지 실험, <code>archive/code_v1_2026-11-20.zip</code> 의 <code>feedback.md</code> 1번).</li>
  <li><b>합성 데이터</b> — Remy 한 캐릭터. 잡음은 프레임마다 독립인 가우시안 한 단계뿐이다. 실제 관절 추정 오차(프레임 간 상관, 가림, 좌우 뒤바뀜)는 넣지 않았다.</li>
  <li><b>수정은 dev 시드를 보고 정했고 test 는 전후 한 번씩만 돌렸다.</b> 다만 문제 ① 은 수정 전 실험 1 의 test 결과에서 처음 알았다. 수정 방법과 설정값은 dev 로 정했다.</li>
  <li><b>실제 영상으로는 확인하지 않았다.</b> 세 수정이 실제 영상에서 체크포인트를 더 만들거나 판정을 줄이는지는 엔진 테스트 33개로만 확인했다. 백엔드 테스트는 이 환경에 서버용 가상환경이 없어 돌리지 못했다.</li>
</ul>

<h2>8. 다시 돌리는 법</h2>
<pre><code>cd experiment
.venv\\Scripts\\python check_setup.py                       # 생성기 검증
.venv\\Scripts\\python run.py --track 1 --tag after --jobs 10   # 810쌍, 약 4분
.venv\\Scripts\\python run.py --track 2 --tag after --jobs 10   # 1,440쌍, 약 2분
.venv\\Scripts\\python report.py                            # results/before, results/after → report/report.html</code></pre>
<p class="meta">수정 전 결과(<code>results/before/</code>)는 수정 전 엔진으로 만든 것이라 지금 코드로는 다시 만들 수 없다. 엔진 변경은 커밋하지 않은 작업 트리 상태다.</p>

</main></body></html>
"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(HTML, encoding="utf-8")
print(f"wrote {OUT} ({len(HTML) / 1024:.0f} KB), {CSV}")
print("tolerance before", {k[0]: v for k, v in TOL["before"].items() if k[1] == "D1"}, "after", {k[0]: v for k, v in TOL["after"].items() if k[1] == "D1"})
print("bench shallow rep lost:", miss, "| slow-rep extra stop:", stop, "| its timing label:", stop_t)
print("C7+P difference repetition called extra:", discard)
print("deadlift + noise structure damage:", hold2, "| bench R60 + noise:", r60n, "| tau at lower bound:", tau_low)
print("FAR before/after (noise):", [(round(x[0], 3), round(x[1], 3), pf(p)) for x, p in zip(p_far, p_far_h)])
print("recall before/after:", [(round(x[0], 3), round(x[1], 3), pf(p)) for x, p in zip(p_rec, p_rec_h)])
print("dev sweep:", {p: tuple(round(v, 3) for v in sweep_row(p)) for p in (50, 90, 100)})
print("small errors recall:", small("before"), small("after"), "| ROM 90:", small90("before"), small90("after"))
print("FAR clean / noise before:", rng(T2["before"], "pose_rep_far", "M", noise_cm=0.0), rng(T2["before"], "pose_rep_far", "M", noise_cm=NOISE_CM),
      "after:", rng(T2["after"], "pose_rep_far", "M", noise_cm=0.0), rng(T2["after"], "pose_rep_far", "M", noise_cm=NOISE_CM))
