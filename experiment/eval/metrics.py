"""Scoring of one method output against the ground truth (port of squat_anime/exp1/compare_wham.py, joints input:
no frame offsets). evaluate(...) -> flat dict of metrics for one (condition, seed, method).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

FPS = 30.0
MIN_COACH_S = 0.15
MIN_LABEL_FRAC, MIN_LABEL_S = 0.20, 0.10
SLOW, FAST = 1.25, 0.8                # gen.gt: the rate rule of the ground truth
DROPS = ("drop_c", "drop_s")


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def covered(span, spans):
    if span[1] <= span[0]:
        return 0.0
    pts = sorted((max(a, span[0]), min(b, span[1])) for a, b in spans if min(b, span[1]) > max(a, span[0]))
    tot, cur = 0.0, None
    for a, b in pts:
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        tot += cur[1] - cur[0]
    return tot / (span[1] - span[0])


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0)
    return 2 * p * r / (p + r) if p + r else 0.0


def psi_from_path(path, n_student):
    acc = np.zeros(n_student); cnt = np.zeros(n_student)
    for step, i, j in path:
        if step not in DROPS:
            acc[j] += i; cnt[j] += 1
    with np.errstate(invalid="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def phase_alignment(gt, ga, psi, tol_s=0.1):
    """Acc@100ms without the "which repetition" convention: the share of the student's moving frames (D, B, U)
    that the method matched to a coach frame within tol_s of the same point of the movement (same phase, same
    progress through it) in ANY coach repetition. The repetitions of a clip are alike, so whether the student's
    third repetition belongs to the coach's third or fifth is not a fact; that it is matched bottom to bottom,
    and not bottom to halfway up, is. Frames the method left unmatched (dropped as extra) are not counted."""
    code, prog = np.asarray(ga["phase_s_code"]), np.asarray(ga["phase_s_prog"], float)
    ok = n = 0
    for c, p in ((1, "D"), (2, "B"), (3, "U")):
        m = (code == c) & ~np.isnan(psi)
        if not m.any():
            continue
        t0 = np.array([r["phases"][p]["t0_s"] for r in gt["coach_reps"]])
        t1 = np.array([r["phases"][p]["t1_s"] for r in gt["coach_reps"]])
        same_point = (t0[None] + prog[m][:, None] * (t1 - t0)[None]) * FPS          # [frames, coach reps]
        e = np.abs(psi[m][:, None] - same_point).min(1)
        ok += int((e <= FPS * tol_s + 1e-9).sum()); n += int(m.sum())
    return ok / n if n else np.nan


def count_only(gt, n_student_pred, n_coach_pred):
    d = n_student_pred - n_coach_pred
    pm, pe = max(0, -d), max(0, d)
    return {"count_correct": float(pm == gt["expected"]["n_missing"] and pe == gt["expected"]["n_extra"]),
            "pred_missing": pm, "pred_extra": pe}


def evaluate(gt, ga, units, g_hat, path, main=None, judged=None):
    phi, phase_c_rep, phase_c_code = ga["phi"], ga["phase_c_rep"], ga["phase_c_code"]
    phase_s_rep = ga["phase_s_rep"]
    n_s, n_c = len(phi), len(phase_c_rep)
    out = {}

    # ---- structure: a rep takes a label when that label's units cover >= 50% of it
    miss_spans = [u["coach_t"] for u in units if u["structure"] == "missing" and u["coach_t"]]
    extra_spans = [u["student_t"] for u in units if u["structure"] == "extra" and u["student_t"]]
    crow = [("missing" if r["partner"] == "missing" else "match",
             "missing" if covered((r["t0_s"], r["t1_s"]), miss_spans) >= 0.5 else "match") for r in gt["coach_reps"]]
    srow = [("extra" if r["partner"] == "extra" else "match",
             "extra" if covered((r["t0_s"], r["t1_s"]), extra_spans) >= 0.5 else "match") for r in gt["student_reps"]]
    cnt = lambda rows, lab: (sum(g == lab and p == lab for g, p in rows), sum(g != lab and p == lab for g, p in rows),
                             sum(g == lab and p != lab for g, p in rows))
    mt, et = cnt(crow, "missing"), cnt(srow, "extra")
    pm, pe = sum(p == "missing" for _, p in crow), sum(p == "extra" for _, p in srow)
    out.update(count_correct=float(pm == gt["expected"]["n_missing"] and pe == gt["expected"]["n_extra"]),
               pred_missing=pm, pred_extra=pe,
               struct_f1=f1(mt[0] + et[0], mt[1] + et[1], mt[2] + et[2]),
               struct_exact=float(mt[1] + mt[2] + et[1] + et[2] == 0))

    # ---- frame alignment
    psi = psi_from_path(path, n_s)
    J = ~np.isnan(phi)
    err = np.abs(psi - phi)
    cidx = lambda x: np.clip(np.rint(x).astype(int), 0, n_c - 1)
    out["acc100"] = float((err[J] <= FPS * 0.1 + 1e-9).sum() / J.sum())
    out["acc200"] = float((err[J] <= FPS * 0.2 + 1e-9).sum() / J.sum())
    # the same over the moving frames only (D, B, U). Standing still, every frame looks alike: which standing
    # frame of the coach a standing frame of the student belongs to is the ground truth's choice, not a fact
    mv = J & np.isin(ga["phase_s_code"], (1, 2, 3))
    out["acc100_move"] = float((err[mv] <= FPS * 0.1 + 1e-9).sum() / mv.sum()) if mv.any() else np.nan
    out["acc100_phase"] = phase_alignment(gt, ga, psi)
    whole = []
    for r in gt["student_reps"]:
        if r["partner"] == "extra":
            continue
        m = (phase_s_rep == r["rep"]) & ~np.isnan(psi)
        if not m.any():
            whole.append(0.0); continue
        reps = Counter(phase_c_rep[cidx(psi[m])].tolist())
        whole.append(reps.most_common(1)[0][1] / int((phase_s_rep == r["rep"]).sum()))
    out["whole_rep"] = float(np.mean(whole)) if whole else np.nan

    # ---- which phases the method pairs (feedback.md B2): descent with ascent, one repetition over several
    out.update(phase_shape(ga, path, units, psi, judged, gt))

    # ---- tempo
    g_gt = gt["tempo"]["global_tempo_gt"]
    out.update(g=g_hat, g_gt=g_gt, tempo_err_pct=abs(math.log(g_hat / g_gt)) * 100 if g_hat and g_hat > 0 else np.nan)

    # ---- speed
    sp = speed_metrics(gt, units, psi, n_s)
    out.update({k: v for k, v in sp.items() if k != "rows"})

    # ---- pose
    pose = pose_metrics(gt, ga, units, phi, n_s, main) if gt.get("errors") else None
    if pose:
        out.update(pose)

    # ---- the report a user reads, one repetition at a time
    out.update(rep_verdicts(gt, units, crow, srow, sp["rows"]["phase_rows"]))
    out.update(verdict_counts(gt, units, crow, srow))
    out.update(pose_reps(gt, units))

    # ---- false labels: anything the GT does not expect
    gt_miss = [u["coach_s"] for u in gt["units"] if u["label"] == "missing"] + sp["rows"]["hold_coach_t"]
    gt_extra = [u["student_s"] for u in gt["units"] if u["label"] == "extra"] + sp["rows"]["hold_student_t"]
    gt_sub = [(r["t0_s"], r["t1_s"]) for r in gt["student_reps"] if r["rep"] in (gt.get("subst_reps") or ())]
    fs = 0
    for u in units:
        s = u["structure"]
        if s == "missing" and not any(overlap(u["coach_t"], x) > 0 for x in gt_miss):
            fs += 1
        elif s == "extra" and not any(overlap(u["student_t"], x) > 0 for x in gt_extra):
            fs += 1
        elif s == "substitution" and not any(overlap(u["student_t"], x) > 0 for x in gt_sub):
            fs += 1
    exp_spans = sp["rows"]["expected_spans"]
    ft = sum(1 for u in units if u.get("timing") and u["timing"].get("label")
             and covered(u["student_t"], exp_spans.get(u["timing"]["label"], [])) < 0.5)
    fp = sum(1 for u in units if u.get("pose") and (pose is None or u.get("_pose_gt") == "negative"))
    minutes = n_s / FPS / 60
    out.update(false_struct=fs, false_timing=ft, false_pose=fp, false_per_min=(fs + ft + fp) / minutes,
               false_struct_per_min=fs / minutes)
    skip = [(r["t0_s"], r["t1_s"]) for r in gt["student_reps"] if r["rep"] in (gt.get("skip_reps") or ())]
    if skip:                                           # the same outside the repetitions whose verdict is not scored
        away = lambda u: u.get("student_t") and not any(u["student_t"][0] <= x[1] and u["student_t"][1] >= x[0]
                                                        for x in skip)     # a point (missing) counts as inside
        out["false_other"] = (
            sum(1 for u in units if away(u) and (
                (u["structure"] == "missing" and not any(overlap(u["coach_t"], x) > 0 for x in gt_miss)) or
                (u["structure"] == "extra" and not any(overlap(u["student_t"], x) > 0 for x in gt_extra)) or
                u["structure"] == "substitution"))
            + sum(1 for u in units if away(u) and u.get("timing") and u["timing"].get("label")
                  and covered(u["student_t"], exp_spans.get(u["timing"]["label"], [])) < 0.5)
            + sum(1 for u in units if away(u) and u.get("pose") and (pose is None or u.get("_pose_gt") == "negative")))
        x = skip[0]                                    # what the unscored repetition was called (B2, B5)
        on = [u for u in units if u.get("student_t") and u["student_t"][0] <= x[1] and u["student_t"][1] >= x[0]
              and overlap(u["student_t"], x) >= min(MIN_LABEL_S, 0.5 * (u["student_t"][1] - u["student_t"][0]))]
        out["skip_pose"] = float(any(u.get("pose") for u in on))
        out["skip_timing"] = ",".join(sorted({u["timing"]["label"] for u in on if u.get("timing") and u["timing"].get("label")}))
        out["skip_struct"] = ",".join(sorted({u["structure"] for u in on if u["structure"] != "match"}))
    return out


MOVING = (1, 2, 3)          # D, B, U
MID = (0.1, 0.9)            # "mid-movement": progress through D / U inside this (not at the turns, where the body
                            # stops and the poses before and after the turn are the same)


def _inversion(sc, cc, sp, cp):
    """(opposite pairs, moving pairs): pairs whose two frames are both mid-descent or mid-ascent (D / U with
    progress inside MID), and of them those that pair a descent frame with an ascent frame."""
    sc, cc, sp, cp = map(np.asarray, (sc, cc, sp, cp))
    mid = lambda code, prog: np.isin(code, (1, 3)) & (prog >= MID[0]) & (prog <= MID[1])
    mv = mid(sc, sp) & mid(cc, cp)
    opp = mv & (sc != cc)
    return int(opp.sum()), int(mv.sum())


def phase_shape(ga, path, units, psi, judged, gt, split_share=0.8):
    """feedback.md B2. Phase codes of both clips come from the generator (D 1, B 2, U 3), so these do not use
    the "which repetition" convention.
      inv_path    of the path's frame pairs whose two frames are both mid-movement (MID of a descent or an
                  ascent), the share that pairs a descent frame with an ascent frame (either way round)
      inv_match   the same over the path pairs inside a unit judged a match (coach frame in its coach span and
                  student frame in its student span)
      inv_judged  the same over the pairs the method actually compares to judge the pose (judged)
      rep_split   of the student repetitions that are not extra, the share whose moving frames are spread over
                  coach repetitions along the path: less than split_share of them go to a single coach repetition
      rep_split_judged  the same over the pairs the method compares (judged)
    n_* are the pair counts (to pool over clips)."""
    sc_all, cc_all = np.asarray(ga["phase_s_code"]), np.asarray(ga["phase_c_code"])
    sp_all, cp_all = np.asarray(ga["phase_s_prog"], float), np.asarray(ga["phase_c_prog"], float)
    n_c = len(cc_all)
    pi = np.array([i for k, i, j in path if k not in DROPS], int)
    pj = np.array([j for k, i, j in path if k not in DROPS], int)
    out = {}
    o, n = _inversion(sc_all[pj], cc_all[pi], sp_all[pj], cp_all[pi]) if len(pi) else (0, 0)
    out.update(inv_path=o / n if n else np.nan, n_inv_path=n, o_inv_path=o)
    spans = [(u["coach_t"], u["student_t"]) for u in units
             if u["structure"] == "match" and u.get("student_t") and u.get("coach_t")]
    inside = np.zeros(len(pj), bool)
    for (c0, c1), (s0, s1) in spans:
        h = 0.5 / FPS                                   # unit times are rounded to 1 ms: half a frame of slack
        inside |= (pi / FPS >= c0 - h) & (pi / FPS <= c1 + h) & (pj / FPS >= s0 - h) & (pj / FPS <= s1 + h)
    o, n = (_inversion(sc_all[pj[inside]], cc_all[pi[inside]], sp_all[pj[inside]], cp_all[pi[inside]])
            if inside.any() else (0, 0))
    out.update(inv_match=o / n if n else np.nan, n_inv_match=n, o_inv_match=o)
    if judged is not None and len(judged[0]):
        ji, jj = np.clip(judged[0], 0, n_c - 1), np.clip(judged[1], 0, len(sc_all) - 1)
        o, n = _inversion(sc_all[jj], cc_all[ji], sp_all[jj], cp_all[ji])
    else:
        o, n = 0, 0
    out.update(inv_judged=o / n if n else np.nan, n_inv_judged=n, o_inv_judged=o)
    srep, crep = np.asarray(ga["phase_s_rep"]), np.asarray(ga["phase_c_rep"])
    cidx = lambda x: np.clip(np.rint(x).astype(int), 0, n_c - 1)
    split = []
    for r in gt["student_reps"]:
        if r["partner"] == "extra":
            continue
        m = (srep == r["rep"]) & np.isin(sc_all, MOVING) & ~np.isnan(psi)
        if not m.any():
            continue
        share = Counter(crep[cidx(psi[m])].tolist()).most_common(1)[0][1] / int(m.sum())
        split.append(share < split_share)
    out["rep_split"] = float(np.mean(split)) if split else np.nan
    split = []
    if judged is not None and len(judged[0]):
        for r in gt["student_reps"]:
            if r["partner"] == "extra":
                continue
            m = (srep[jj] == r["rep"]) & np.isin(sc_all[jj], MOVING)
            if m.any():
                split.append(Counter(crep[ji[m]].tolist()).most_common(1)[0][1] / int(m.sum()) < split_share)
    out["rep_split_judged"] = float(np.mean(split)) if split else np.nan
    return out


def speed_metrics(gt, units, psi, n_s):
    rep_s = {r["rep"]: r for r in gt["student_reps"]}
    rep_c = {r["rep"]: r for r in gt["coach_reps"]}
    exp = {(u["student_rep"], u["phase"]): u for u in gt["expected"].get("units", [])}
    rows, hold, xhold = [], [], []
    # a speed label is not false where the phase it covers is slower (faster) than the student's tempo by more
    # than the rate rule, even if by less than MIN_DT seconds (the bottom turn of a slowed repetition): the
    # ground truth does not require it there, and does not forbid it either
    allowed = {"slow": [], "fast": []}
    for x in gt["tempo"]["phases"]:
        ps = rep_s[x["student_rep"]]["phases"][x["phase"]]
        if x["r"] > SLOW or x["r"] < FAST:
            allowed["slow" if x["r"] > SLOW else "fast"].append([ps["t0_s"], ps["t1_s"]])
    for x in gt["tempo"]["phases"]:
        e = exp.get((x["student_rep"], x["phase"]))
        held = e is not None and e["rule"] in ("extra_hold", "short_hold")
        if x["phase"] == "B" and x["coach_s"] < MIN_COACH_S and not held:   # the squat's turn at the bottom: too
            continue                                             # short to time (a deadlift rests on the floor 0.3 s)
        ps = rep_s[x["student_rep"]]["phases"][x["phase"]]
        pc = rep_c[x["coach_rep"]]["phases"][x["phase"]]
        st, ct = [ps["t0_s"], ps["t1_s"]], [pc["t0_s"], pc["t1_s"]]
        if e and e["rule"] == "extra_hold":                      # B2 / B4: the student stops, the coach does not
            hs = tuple(e["hold_s"])
            need = 0.5 * (hs[1] - hs[0])
            ext = sum(overlap(u["student_t"], hs) for u in units if u["structure"] == "extra" and u["student_t"])
            slw = sum(overlap(u["student_t"], hs) for u in units if u["structure"] == "match" and u["student_t"]
                      and (u.get("timing") or {}).get("label") == "slow")
            xhold.append({"student_t": list(hs), "pred": "extra" if ext >= need else "slow" if slw >= need else "none"})
            continue
        if e and e["rule"] == "short_hold":
            hit = any(u["structure"] == "missing" and u["coach_t"] and overlap(u["coach_t"], ct) > 0 for u in units)
            h = next((u.get("hold") for u in units if u.get("hold") and u["coach_t"] and overlap(u["coach_t"], ct) > 0), None)
            hold.append({"coach_t": ct, "gt": e["expected"], "pred": "missing" if hit else "match",
                         "ratio": (h or {}).get("ratio"), "gt_ratio": e["hold_ratio"]})
            continue
        lab_t = Counter()
        for u in units:
            if u["student_t"] is None or u["structure"] != "match":
                continue
            o = overlap(u["student_t"], st)
            if o > 0:
                lab_t[(u.get("timing") or {}).get("label") or "normal"] += o
        pred = lab_t.most_common(1)[0][0] if lab_t else "normal"
        j0, j1 = int(math.ceil(st[0] * FPS)), min(int(math.floor(st[1] * FPS)), n_s - 1)
        r_hat = None
        if j1 - j0 >= 2 and not np.isnan(psi[j0]) and not np.isnan(psi[j1]) and psi[j1] > psi[j0]:
            r_hat = (j1 - j0) / (psi[j1] - psi[j0])
        rows.append({"rep": x["student_rep"], "phase": x["phase"], "student_t": st, "gt": e["expected"] if e else x["label"],
                     "pred": pred, "err": abs(math.log(r_hat / x["ratio"])) * 100 if r_hat and x["coach_s"] > MIN_COACH_S else None})
    labels = [l for l in ("normal", "slow", "fast") if any(r["gt"] == l or r["pred"] == l for r in rows)]
    per = [f1(sum(r["gt"] == l and r["pred"] == l for r in rows), sum(r["gt"] != l and r["pred"] == l for r in rows),
              sum(r["gt"] == l and r["pred"] != l for r in rows)) for l in labels]
    errs = [r["err"] for r in rows if r["err"] is not None]
    expected = [r for r in rows if r["gt"] != "normal"]
    rep3 = [r for r in rows if r["rep"] == 3 and r["phase"] in "DU"]
    return {
        "speed_f1": float(np.mean(per)) if per else np.nan,
        "exp_hit": sum(r["pred"] == r["gt"] for r in expected), "exp_n": len(expected),
        "false_phase_labels": sum(r["gt"] == "normal" and r["pred"] != "normal" for r in rows),
        "interval_err_pct": float(np.median(errs)) if errs else np.nan,
        "hold_hit": sum(r["pred"] == r["gt"] for r in hold), "hold_n": len(hold),
        "hold_ratio_pred": float(np.mean([r["ratio"] for r in hold if r["ratio"] is not None]))
        if any(r["ratio"] is not None for r in hold) else np.nan,
        "xhold_extra": sum(r["pred"] == "extra" for r in xhold), "xhold_slow": sum(r["pred"] == "slow" for r in xhold),
        "xhold_n": len(xhold),
        "rep3_slow": float(np.mean([r["pred"] == "slow" for r in rep3])) if rep3 else np.nan,
        "rep3_fast": float(np.mean([r["pred"] == "fast" for r in rep3])) if rep3 else np.nan,
        "rows": {"phase_rows": rows, "hold_coach_t": [r["coach_t"] for r in hold if r["gt"] == "missing"],
                 "hold_student_t": [r["student_t"] for r in xhold],
                 "expected_spans": {lab: [r["student_t"] for r in rows if r["gt"] == lab] + allowed[lab]
                                    for lab in ("slow", "fast")}},
    }


def rep_verdicts(gt, units, crow, srow, phase_rows):
    """rep_acc: the share of repetitions whose verdict equals the ground truth.

    A student repetition is right when (1) extra / not extra is right and it is not called a different movement
    (substitution), and, unless it is extra, (2) the set of speed labels of its phases (slow / fast; D, U and
    the lockout after it) is right and (3) "pose differs" / "pose the same" is right. A coach repetition is
    right when missing / not missing is right. rep_acc = right ones / (student reps + coach reps).
    Pose: the ground truth is positive where the inserted error covers at least half the repetition; the
    prediction is positive where pose-flagged units overlap the repetition for at least MIN_LABEL_S.
    """
    subs = [u["student_t"] for u in units if u["structure"] == "substitution" and u["student_t"]]
    flagged = [u["student_t"] for u in units if u.get("pose") and u["structure"] == "match" and u["student_t"]]
    windows = [tuple(w) for e in gt.get("errors") or [] for w in e["windows"]]
    sub_reps = set(gt.get("subst_reps") or ())
    ok_s = ok_struct = 0
    ok_reps = set()
    for (g, p), r in zip(srow, gt["student_reps"]):
        span = (r["t0_s"], r["t1_s"])
        if covered(span, subs) >= 0.5:
            p = "substitution"
        if r["rep"] in sub_reps:
            g = "substitution"
        if g == "substitution" and g == p:             # a different movement: nothing else to judge
            ok_struct += 1; ok_s += 1; ok_reps.add(r["rep"])
            continue
        if g != p:
            continue
        ok_struct += 1
        if g == "extra":
            ok_s += 1
            ok_reps.add(r["rep"])
            continue
        rows = [x for x in phase_rows if x["rep"] == r["rep"]]
        speed_ok = {x["gt"] for x in rows} - {"normal"} == {x["pred"] for x in rows} - {"normal"}
        pose_gt = covered(span, windows) >= 0.5
        pose_pred = sum(overlap(span, f) for f in flagged) >= MIN_LABEL_S
        ok_s += speed_ok and pose_gt == pose_pred
        if speed_ok and pose_gt == pose_pred:
            ok_reps.add(r["rep"])
    ok_c = sum(g == p for g, p in crow)
    n = len(srow) + len(crow)
    out = {"rep_acc": (ok_s + ok_c) / n, "rep_struct_acc": (ok_struct + ok_c) / n}
    skip = set(gt.get("skip_reps") or ())
    if skip:                                           # the same without the repetitions that carry the change
        partners = {r["partner"] for r in gt["student_reps"] if r["rep"] in skip}
        ok_o = n_o = 0
        for (g, p), r in zip(srow, gt["student_reps"]):
            if r["rep"] in skip:
                continue
            n_o += 1
            ok_o += r["rep"] in ok_reps
        for (g, p), r in zip(crow, gt["coach_reps"]):
            if r["rep"] in partners:
                continue
            n_o += 1
            ok_o += g == p
        out["rep_acc_other"] = ok_o / n_o if n_o else np.nan
    return out


def pose_reps(gt, units):
    """The pose verdict one repetition at a time (track 2).
    pose_rep_recall  of the repetitions that carry the inserted error (it covers at least half of them), the
                     share with a pose label (pose-flagged units overlap the repetition for MIN_LABEL_S or more)
    pose_rep_far     of the repetitions without it, the share with a pose label (false alarm rate)
    struct_damage    1 if the clip has any unit that is not a match (the track-2 clips differ in pose only)"""
    flagged = [u["student_t"] for u in units if u.get("pose") and u["structure"] == "match" and u["student_t"]]
    windows = [tuple(w) for e in gt.get("errors") or [] for w in e["windows"]]
    pos, neg = [], []
    for r in gt["student_reps"]:
        span = (r["t0_s"], r["t1_s"])
        pred = sum(overlap(span, f) for f in flagged) >= MIN_LABEL_S
        (pos if covered(span, windows) >= 0.5 else neg).append(pred)
    return {"pose_rep_recall": float(np.mean(pos)) if pos else np.nan,
            "pose_rep_far": float(np.mean(neg)) if neg else np.nan,
            "struct_damage": float(any(u["structure"] != "match" for u in units))}


def verdict_counts(gt, units, crow, srow):
    """verdict_ok: the report has the right verdicts, whichever repetitions carry them.

    rep_acc asks for the right verdict on the right repetition, and "right repetition" follows the convention
    that repetitions pair up in order from the start (the repetitions are alike: the poses do not say which
    two of five are missing). verdict_ok drops that: it only asks that the report holds as many missing, extra,
    slow, fast and pose-differs repetitions as the ground truth (and no "different movement").
    diff_rep_extra: 1 if the repetition that carries the inserted difference (repetition 2) is called extra,
    i.e. set aside instead of judged.
    """
    subs = [u["student_t"] for u in units if u["structure"] == "substitution" and u["student_t"]]
    matched = [u for u in units if u["structure"] == "match" and u["student_t"]]
    flagged = [u["student_t"] for u in matched if u.get("pose")]
    windows = [tuple(w) for e in gt.get("errors") or [] for w in e["windows"]]
    n = Counter()
    diff_rep_extra = np.nan
    for (_, p), r in zip(srow, gt["student_reps"]):
        span = (r["t0_s"], r["t1_s"])
        if covered(span, subs) >= 0.5:
            p = "substitution"
        if r["rep"] == 2:
            diff_rep_extra = float(p == "extra")
        if p != "match":
            n[p] += 1
            continue
        labels = set()
        for ph in r["phases"].values():
            t = Counter()
            for u in matched:
                o = overlap(u["student_t"], (ph["t0_s"], ph["t1_s"]))
                if o > 0:
                    t[(u.get("timing") or {}).get("label") or "normal"] += o
            if t:
                labels.add(t.most_common(1)[0][0])
        n["slow"] += "slow" in labels
        n["fast"] += "fast" in labels
        n["pose"] += sum(overlap(span, f) for f in flagged) >= MIN_LABEL_S
    n["missing"] = sum(p == "missing" for _, p in crow)
    exp = gt["expected"]
    want = Counter(missing=exp["n_missing"], extra=exp["n_extra"], substitution=len(gt.get("subst_reps") or ()),
                   slow=len({u["student_rep"] for u in exp["units"] if u["expected"] == "slow"}),
                   fast=len({u["student_rep"] for u in exp["units"] if u["expected"] == "fast"}),
                   pose=sum(r["partner"] != "extra" and covered((r["t0_s"], r["t1_s"]), windows) >= 0.5
                            for r in gt["student_reps"]))
    keys = ("missing", "extra", "substitution", "slow", "fast", "pose")
    out = {"verdict_ok": float(all(n[k] == want[k] for k in keys)), "diff_rep_extra": diff_rep_extra,
           **{f"n_{k}": int(n[k]) for k in keys}}
    if gt.get("subst_reps"):                           # B4: what the substituted repetition was called
        r = next(x for x in gt["student_reps"] if x["rep"] == gt["subst_reps"][0])
        span = (r["t0_s"], r["t1_s"])
        extra = [u["student_t"] for u in units if u["structure"] == "extra" and u["student_t"]]
        miss_near = any(u["structure"] == "missing" and u.get("student_t") and span[0] - 0.05 <= u["student_t"][0] <= span[1] + 0.05
                        for u in units)
        out["sub_called"] = ("substitution" if covered(span, subs) >= 0.5 else
                             "extra" if covered(span, extra) >= 0.5 else
                             "pose" if sum(overlap(span, f) for f in flagged) >= MIN_LABEL_S else
                             "missing" if miss_near else "none")
        out["sub_missing_too"] = float(miss_near)
    return out


def longest_run_coach_s(frames, phi):
    if len(frames) == 0:
        return 0.0
    best, start = 0.0, 0
    for k in range(1, len(frames) + 1):
        if k == len(frames) or frames[k] != frames[k - 1] + 1:
            a, b = phi[frames[start]], phi[frames[k - 1]]
            if not (np.isnan(a) or np.isnan(b)):
                best = max(best, (b - a + 1) / FPS)
            start = k
    return best


def lasting(x, n=3):
    """the largest value x keeps up for n frames in a row (the engine's rule for a bone's deg: 0.1 s at 30 fps)."""
    n = max(1, min(n, len(x)))
    return float(np.stack([x[k:len(x) - n + 1 + k] for k in range(n)], -1).min(-1).max())


def pose_metrics(gt, ga, units, phi, n_s, main=None):
    """main (the exercise's main bones) adds what the service shows: it names at most two bones of a unit,
    main bones before the others, the largest first (backend result_builder.deviations, without its 8 deg cut).
      main_hit   the first bone it names is a main bone the inserted error really changes (its change is at
                 least half of the largest main-bone change; left and right count alike for a symmetric error)
      size_mae   |reported deg - the largest change that lasts 0.1 s in the unit| of the main bone the error
                 changes most (deg)
    hit2 / worst0_mode are the engine's own `pose.worst` (the two largest bones, main or not)."""
    e = gt["errors"][0]
    w = np.asarray(ga["err_w"], float)
    if "err_size_eff" in ga:
        w = w * np.asarray(ga["err_size_eff"], float) / e["size"]
    delta, bones = ga["delta_gt"], [str(b) for b in ga["delta_gt_bones"]]
    on = w >= 0.5
    pred = np.zeros(n_s, bool)
    pos, neg = [], []
    for u in units:
        if u["structure"] != "match" or u["student_t"] is None or u["coach_t"] is None:
            continue
        j0 = max(0, int(math.ceil(u["student_t"][0] * FPS - 1e-6)))
        j1 = min(n_s - 1, int(math.floor(u["student_t"][1] * FPS + 1e-6)))
        if j1 < j0:
            continue
        fr = np.arange(j0, j1 + 1)
        run_s = longest_run_coach_s(fr[on[fr]], phi)
        need = max(MIN_LABEL_FRAC * (u["coach_t"][1] - u["coach_t"][0]), MIN_LABEL_S)
        lab = "positive" if run_s >= need else "negative" if w[fr].max() < 0.01 else "ambiguous"
        u["_pose_gt"] = lab
        flagged = bool(u.get("pose"))
        if flagged:
            pred[fr] = True
        if lab == "positive":
            m = delta[fr[on[fr]]].mean(0)
            row = {"flagged": flagged}
            if flagged:
                worst = u["pose"].get("worst") or []
                names = [x["bone"] for x in worst]
                row["hit2"] = bones[int(np.argmax(m))] in names[:2]
                if worst:
                    row["worst0"] = worst[0]["bone"]
                if main and u.get("bones"):
                    target = max((b for b in bones if b in main), key=lambda b: m[bones.index(b)])
                    named = sorted(u["bones"], key=lambda b: (b["bone"] not in main, -b["deg"]))[:2]
                    rep = {b["bone"]: b["deg"] for b in u["bones"]}
                    top = max(m[bones.index(b)] for b in bones if b in main)
                    row["main_hit"] = named[0]["bone"] in [b for b in bones if b in main and m[bones.index(b)] >= 0.5 * top]
                    row["size_err"] = abs(rep[target] - lasting(delta[fr, bones.index(target)]))
            pos.append(row)
        elif lab == "negative":
            neg.append(flagged)
    inter, union = (pred & on).sum(), (pred | on).sum()
    hits = [r["hit2"] for r in pos if "hit2" in r]
    mhit = [r["main_hit"] for r in pos if "main_hit" in r]
    serr = [r["size_err"] for r in pos if "size_err" in r]
    top = Counter(r["worst0"] for r in pos if "worst0" in r).most_common(1)
    return {"det_rate": float(np.mean([r["flagged"] for r in pos])) if pos else np.nan,
            "fa_rate": float(np.mean(neg)) if neg else np.nan,
            "n_pos": len(pos), "n_neg": len(neg),
            "hit2": float(np.mean(hits)) if hits else np.nan,
            "main_hit": float(np.mean(mhit)) if mhit else np.nan,
            "size_mae": float(np.mean(serr)) if serr else np.nan,
            "time_iou": float(inter / union) if union else np.nan,
            "worst0_mode": top[0][0] if top else None}
