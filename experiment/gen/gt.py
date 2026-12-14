"""Ground truth of a student timeline vs a coach timeline (port of squat_anime/exp1/make_gt.py, generalised to
tagged rep maps: missing / extra anywhere, not only at the end).

make_gt(stu_tl, coach_tl, pose) -> (gt dict, arrays dict)
Frame index j = 0-based frame, time = j / 30 s.
"""
from __future__ import annotations

import math
import statistics

import numpy as np

from . import timeline as TL

FPS = TL.FPS
PHASE_CODE = {"R": 0, "D": 1, "B": 2, "U": 3, "S": 4}
SLOW, FAST, MIN_DT, MIN_COACH_T = 1.25, 0.8, 0.15, 0.15     # step5_segments speed rule
PAUSE_MIN_S, HOLD_MISSING_RATIO = 0.35, 0.5


def rep_maps(stu, coach):
    """student rep -> coach rep (None = extra), coach rep -> student rep (None = missing)."""
    n_c = len(coach["reps"])
    if stu.get("tagged"):
        part = stu["partners"]
    else:                                   # untagged: student rep i <-> coach rep i, the tail is missing / extra
        part = [i if i <= n_c else None for i in range(1, len(stu["reps"]) + 1)]
    s2c = {i + 1: p for i, p in enumerate(part)}
    c2s = {c: next((s for s, p in s2c.items() if p == c), None) for c in range(1, n_c + 1)}
    return s2c, c2s


def seg_key(sg):
    return ("rest_start" if sg.get("start") else "rest_end") if sg["kind"] == "rest" else (sg["rep"], sg["phase"])


def seg_lookup(tl):
    return {seg_key(sg): sg for sg in tl["segments"]}


def corr(src_tl, dst_tl, rep_map):
    dst = seg_lookup(dst_tl)
    n = src_tl["n_frames"]
    phi = np.full(n, np.nan)
    rep = np.zeros(n, np.int16); code = np.zeros(n, np.int8); prog = np.zeros(n)
    for j in range(n):
        sg, p = TL.locate(src_tl, j / FPS)
        rep[j], code[j], prog[j] = sg["rep"], PHASE_CODE[sg["phase"]], p
        key = seg_key(sg)
        if sg["kind"] == "phase":
            m = rep_map[sg["rep"]]
            if m is None:
                continue
            key = (m, sg["phase"])
        d = dst[key]
        phi[j] = (d["t0"] + p * (d["t1"] - d["t0"])) * FPS
    return phi, rep, code, prog


def rep_table(tl, partner_map, word):
    rows = []
    for r in tl["reps"]:
        m = partner_map[r["rep"]]
        rows.append({"rep": r["rep"], "partner": m if m is not None else word,
                     "t0_s": round(r["t0"], 4), "t1_s": round(r["t1"], 4),
                     "depth_alpha": round(r["alpha"], 4), "arm_deg": round(r["arm_deg"], 3), "tag_deg": r["tag_deg"],
                     "phases": {p: {"t0_s": round(a, 4), "t1_s": round(b, 4)} for p, (a, b) in r["phases"].items()}})
    return rows


def structure_units(stu, coach, s2c, c2s):
    """GT units in student-time order: rests, matched reps, extra blocks, missing blocks (where they belong)."""
    S, C = seg_lookup(stu), seg_lookup(coach)
    span = lambda sg: [round(sg["t0"], 4), round(sg["t1"], 4)]
    units = [{"label": "match", "what": "rest_start", "student_s": span(S["rest_start"]), "coach_s": span(C["rest_start"])}]
    c_next = 1                                   # next coach rep not yet placed

    def flush_missing(upto, at_s):
        nonlocal c_next
        miss = [r for r in coach["reps"][c_next - 1:upto - 1] if c2s[r["rep"]] is None]
        if miss:
            units.append({"label": "missing", "coach_reps": [r["rep"] for r in miss],
                          "coach_s": [round(miss[0]["t0"], 4), round(miss[-1]["t1"], 4)], "student_s": None,
                          "student_insert_at_s": round(at_s, 4)})
        c_next = max(c_next, upto)

    for r in stu["reps"]:
        m = s2c[r["rep"]]
        if m is None:
            if units[-1]["label"] == "extra":
                units[-1]["student_reps"].append(r["rep"]); units[-1]["student_s"][1] = round(r["t1"], 4)
            else:
                units.append({"label": "extra", "student_reps": [r["rep"]], "coach_s": None,
                              "student_s": [round(r["t0"], 4), round(r["t1"], 4)]})
            continue
        flush_missing(m, r["t0"])
        cr = coach["reps"][m - 1]
        units.append({"label": "match", "student_rep": r["rep"], "coach_rep": m,
                      "student_s": [round(r["t0"], 4), round(r["t1"], 4)], "coach_s": [round(cr["t0"], 4), round(cr["t1"], 4)]})
        c_next = m + 1
    flush_missing(len(coach["reps"]) + 1, S["rest_end"]["t0"])
    units.append({"label": "match", "what": "rest_end", "student_s": span(S["rest_end"]), "coach_s": span(C["rest_end"])})
    return units


def tempo(stu, coach, s2c):
    S, C = seg_lookup(stu), seg_lookup(coach)
    rows = []
    for r in stu["reps"]:
        m = s2c[r["rep"]]
        if m is None:
            continue
        for p in TL.PHASES:
            s, c = S[(r["rep"], p)], C[(m, p)]
            ts, tc = s["t1"] - s["t0"], c["t1"] - c["t0"]
            rows.append({"student_rep": r["rep"], "coach_rep": m, "phase": p,
                         "student_s": round(ts, 4), "coach_s": round(tc, 4), "ratio": round(ts / tc, 4)})
    g = statistics.median([x["ratio"] for x in rows if x["coach_s"] > MIN_COACH_T])
    for x in rows:
        r = x["ratio"] / g
        big = abs(x["student_s"] - g * x["coach_s"]) >= MIN_DT
        x["r"] = round(r, 4)
        x["label"] = "slow" if (r > SLOW and big) else "fast" if (r < FAST and big) else "normal"
    return {"global_tempo_gt": round(g, 4), "phases": rows}


def holds(tl):
    """{(rep, phase): (t0, t1)} of the stops a timeline puts inside a phase (timeline spec "holds")"""
    out = {}
    for sg in tl["segments"]:
        if sg.get("hold"):
            at, h = sg["hold"]
            t0 = sg["t0"] + at * (sg["t1"] - sg["t0"] - h)
            out[(sg["rep"], sg["phase"])] = (round(t0, 4), round(t0 + h, 4))
    return out


def expected_units(stu, coach, tp):
    """The verdicts the ground truth expects beyond "the same": slow / fast phases, and holds.
      short_hold  the coach stops (between repetitions, or a hold of the coach timeline) and the student does
                  not: missing if the student's time there / (coach's x global tempo) < HOLD_MISSING_RATIO
      extra_hold  the student stops (a hold of at least PAUSE_MIN_S in its timeline) where the coach does not:
                  expected "extra" (the engine may instead time it as a match, slow: scored separately)"""
    g = tp["global_tempo_gt"]
    hs, hc = holds(stu), holds(coach)
    out = []
    for x in tp["phases"]:
        u = {k: x[k] for k in ("student_rep", "coach_rep", "phase", "student_s", "coach_s", "r")}
        between = x["phase"] == "S" and x["student_rep"] < len(stu["reps"])
        key_s, key_c = (x["student_rep"], x["phase"]), (x["coach_rep"], x["phase"])
        coach_hold = key_c in hc and key_s not in hs
        student_hold = key_s in hs and key_c not in hc and hs[key_s][1] - hs[key_s][0] >= PAUSE_MIN_S
        if (between and x["coach_s"] >= PAUSE_MIN_S and x["student_s"] < PAUSE_MIN_S) or coach_hold:
            ratio = x["student_s"] / (x["coach_s"] * g)
            u.update(rule="short_hold", hold_ratio=round(ratio, 3), expected="missing" if ratio < HOLD_MISSING_RATIO else "match")
        elif student_hold:
            u.update(rule="extra_hold", expected="extra", hold_s=list(hs[key_s]))
        else:
            u.update(rule="speed", expected=x["label"])
        if u["expected"] not in ("normal", "match"):
            out.append(u)
    return out


def bone_dirs(joints_cm, names):
    from methods.cpdtw import SMPL_FROM_REMY, track_from_joints
    names = [str(n) for n in names]
    J = np.asarray(joints_cm, float)[:, [names.index(b) for b in SMPL_FROM_REMY.values()]]
    tr = track_from_joints(J, np.arange(len(J)) / FPS, up="z", joint_names=list(SMPL_FROM_REMY))
    return tr.bones, list(tr.bone_names)


def error_gt(stu, pose, joint_names):
    e = stu["error"]
    b1, bones = bone_dirs(pose["joints_cm"], joint_names)
    b0, _ = bone_dirs(pose["joints_clean_cm"], joint_names)
    delta = np.degrees(np.arccos(np.clip((b0 * b1).sum(-1), -1, 1)))
    w = pose["err_w"]
    on = w >= 0.5
    mean = delta[on].mean(0) if on.any() else np.zeros(len(bones))
    size_eff = pose["p3_deg"] if e["type"] == "P3" else None
    summary = {"bones": bones, "mean_deg_w_ge_0.5": [round(float(v), 2) for v in mean],
               "top_bones": [bones[k] for k in np.argsort(-mean)[:3]], "n_bones_over_3deg": int((mean > 3.0).sum())}
    if size_eff is not None:
        deep = on & (size_eff >= 0.9 * e["size"])
        if deep.any():
            md = delta[deep].mean(0)
            summary["mean_deg_at_bottom"] = [round(float(v), 2) for v in md]
            summary["top_bones_at_bottom"] = [bones[k] for k in np.argsort(-md)[:3]]
    err = {k: e[k] for k in ("type", "size", "unit", "scope", "windows", "name")}
    return err, summary, delta, size_eff, bones


def make_gt(stu, coach, pose, joint_names):
    s2c, c2s = rep_maps(stu, coach)
    phi, s_rep, s_code, s_prog = corr(stu, coach, s2c)
    phi_inv, c_rep, c_code, c_prog = corr(coach, stu, c2s)
    tp = tempo(stu, coach, s2c)
    if stu.get("subst"):                       # a different movement has no speed of its own to judge
        sub = stu["subst"]["rep"]
        tp["phases"] = [x for x in tp["phases"] if x["student_rep"] != sub]
    gt = {
        "scenario": stu["name"],
        "expected": {"n_missing": sum(v is None for v in c2s.values()), "n_extra": sum(v is None for v in s2c.values()),
                     "units": expected_units(stu, coach, tp)},
        "rep_map": {"student_to_coach": s2c, "coach_to_student": c2s},
        "units": structure_units(stu, coach, s2c, c2s),
        "student_reps": rep_table(stu, s2c, "extra"),
        "coach_reps": rep_table(coach, c2s, "missing"),
        "tempo": tp, "errors": [],
        # B4: the repetition that is a different movement (timeline spec "subst"): expected "substitution"
        "subst_reps": [stu["subst"]["rep"]] if stu.get("subst") else [],
    }
    arrays = dict(phi=phi, phi_inv=phi_inv, phase_s_rep=s_rep, phase_s_code=s_code, phase_s_prog=s_prog,
                  phase_c_rep=c_rep, phase_c_code=c_code, phase_c_prog=c_prog)
    if stu.get("error"):
        err, summary, delta, size_eff, bones = error_gt(stu, pose, joint_names)
        gt["errors"] = [err]; gt["delta_gt_summary"] = summary
        arrays.update(delta_gt=delta.astype(np.float32), delta_gt_bones=np.array(bones), err_w=pose["err_w"])
        if size_eff is not None:
            arrays["err_size_eff"] = size_eff
    return gt, arrays
