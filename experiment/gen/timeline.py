"""Scenario timelines (pure Python). Port of squat_anime/exp1/timeline.py, extended to experiment-spec.md:
seeds, tagged repetitions (missing / extra at first / mid / end), error scopes (reps / rep3 / bottom), P5.

  [rest 1.0 s] (D B U S) x reps [rest 1.0 s]
  - one reference rep = the source repetition of the exercise (exercises.py: squat / deadlift / bench_press, 60 fps)
  - S (stand between reps) 0.6 s; rep-to-rep variation "mid": phase length x U(0.92, 1.08),
    depth alpha U(0.94, 1.00), arm +-4 deg (raised-sine weight: 0 standing, max mid-rep)
  - every rep draws its variation in the same order -> rep k is identical across scenarios with one seed

A spec is a dict:
  role       "coach" | "student"
  reps       number of reps (untagged)              or
  partners   student reps as coach-rep numbers, None = extra (tagged), e.g. [3, 4, 5] = coach 1, 2 missing
  tagged     True -> arm tag TAG_DEG[coach rep] added to every rep (extra reps: TAG_EXTRA)
  seed, tempo, motion_scale, rep_scale {rep: x}, stand_between_s, error {type, size, scope}
  exercise   "squat" (default) | "deadlift" | "bench_press"
  holds      [{rep, phase, at, sec}]: the body stops for sec seconds at progress `at` of that phase of that rep
             (a hesitation in the descent, a pause at the bottom). The phase lasts sec longer. at = "depth:x":
             where the source depth reaches x (descent only)
  partial    {rep, depth}: that rep goes down only until the source depth reaches `depth` (0 lockout .. 1 bottom)
             and comes back up along the same path (the descent played backwards, at the ascent's pace); no
             bottom turn (B lasts PARTIAL_B_S at the turning pose), and it stands still at the lockout after
"""
import math
import random

from exercises import DEFAULT, profile

SRC_FPS = 60
FPS = 30
PHASES = "DBUS"
REST_S = 1.0
STAND_S = 0.6
VARIATION = {"none": (0.00, 1.00, 1.00, 0.0), "low": (0.04, 0.97, 1.00, 2.0), "mid": (0.08, 0.94, 1.00, 4.0)}
VARIATION_LEVEL = "mid"
ERROR_RAMP_S = 0.2
BOTTOM_HALF_S = 0.3                     # scope "bottom": every rep's bottom +- 0.3 s
TAG_DEG = {1: -30.0, 2: -15.0, 3: 0.0, 4: 15.0, 5: 30.0}   # tagged: coach rep k -> arm offset (15 deg apart)
TAG_EXTRA = (45.0, -45.0)               # tagged extra reps (no coach rep has these)
PARTIAL_B_S = 2 / 30                    # a partial rep's "bottom": two frames at the turning pose

ERROR_TYPES = {
    "P1": {"name": "상체 숙임", "unit": "deg", "edit": "Spine, Spine1, Spine2 each flexed size/3 about the body left-right axis"},
    "P2": {"name": "가동 범위 부족", "unit": "alpha", "edit": "every joint slerped towards the lockout pose (alpha)"},
    "P3": {"name": "무릎 모임", "unit": "deg", "edit": "thighs rotated so the knees move size deg to the midline (x depth), shank re-aimed, foot keeps orientation"},
    "P5": {"name": "팔 앞으로 올림", "unit": "deg", "edit": "both upper arms raised forward by size deg (forearms follow)"},
    # B7: P5 turns the arm about its own source axis, which in the squat source is close to the arm's long axis
    # (40 deg moves the hand 4 cm). "A" turns it about the body's left-right axis (gen.build.arms_forward)
    "A": {"name": "팔 앞으로 올림 (몸 좌우축)", "unit": "deg", "edit": "both upper arms turned forward about the body left-right axis"},
}


def base_duration(phase, exercise=None):
    if phase == "S":
        return STAND_S
    a, b = profile(exercise)["phases"][phase]
    return (b - a) / SRC_FPS


def partners_of(spec):
    if "partners" in spec:
        return list(spec["partners"])
    return list(range(1, spec["reps"] + 1))     # untagged: student rep i <-> coach rep i (tail decided by GT)


def build(spec, name=""):
    pl, dlo, dhi, arm = VARIATION[VARIATION_LEVEL]
    exercise = spec.get("exercise", DEFAULT)
    ex = profile(exercise)
    SRC_PHASES, SRC_FIRST, SRC_LAST = ex["phases"], ex["first"], ex["last"]
    rng = random.Random(spec["seed"])
    partners = partners_of(spec)
    n_reps = len(partners)
    tagged = spec.get("tagged", False)
    segs = [{"kind": "rest", "rep": 0, "phase": "R", "t0": 0.0, "t1": REST_S,
             "s0": SRC_FIRST, "s1": SRC_FIRST, "alpha": 1.0, "arm_deg": 0.0, "start": True}]
    t = REST_S
    reps = []
    tempo, motion = spec.get("tempo", 1.0), spec.get("motion_scale", 1.0)
    rep_scale, stand_between = spec.get("rep_scale", {}), spec.get("stand_between_s")
    n_extra_seen = 0
    for r in range(1, n_reps + 1):
        mult = {p: rng.uniform(1 - pl, 1 + pl) for p in PHASES}
        alpha = rng.uniform(dlo, dhi)
        arm_deg = rng.uniform(-arm, arm)
        tag = 0.0
        if tagged:
            if partners[r - 1] is None:
                tag = TAG_EXTRA[n_extra_seen % len(TAG_EXTRA)]; n_extra_seen += 1
            else:
                tag = TAG_DEG[partners[r - 1]]
        rep = {"rep": r, "t0": t, "alpha": alpha, "arm_deg": arm_deg + tag, "arm_var_deg": arm_deg, "tag_deg": tag,
               "phase_mult": mult, "scenario_scale": {}, "phases": {}}
        part = spec.get("partial") if (spec.get("partial") or {}).get("rep") == r else None
        if part:
            d0, d1 = SRC_PHASES["D"]
            sx = depth_frame(exercise, part["depth"])
            frac = (sx - d0) / (d1 - d0)
        for p in PHASES:
            base = base_duration(p, exercise)
            if p == "S" and stand_between is not None and r < n_reps:
                base = stand_between
            scale = tempo * (1.0 if p == "S" else motion * rep_scale.get(r, 1.0))
            dur = base * mult[p] * scale
            s0, s1 = SRC_PHASES[p]
            if part:                                    # down to sx, back up the same way, then stand still
                s0, s1, dur = {"D": (d0, sx, dur * frac), "B": (sx, sx, PARTIAL_B_S),
                               "U": (sx, d0, dur * frac), "S": (d0, d0, dur)}[p]
            hold = [h for h in spec.get("holds", ()) if h["rep"] == r and h["phase"] == p]
            seg = {"kind": "phase", "rep": r, "phase": p, "t0": t, "t1": t + dur,
                   "s0": s0, "s1": s1, "alpha": alpha, "arm_deg": arm_deg + tag}
            if hold:
                at = hold[0]["at"]
                if isinstance(at, str) and at.startswith("depth:"):     # where the source depth reaches it
                    at = (depth_frame(exercise, float(at[6:])) - s0) / (s1 - s0)
                seg["hold"] = (float(at), float(hold[0]["sec"]))
                dur += hold[0]["sec"]
                seg["t1"] = t + dur
            segs.append(seg)
            rep["phases"][p] = [t, t + dur]
            rep["scenario_scale"][p] = round(scale * base / base_duration(p, exercise), 6)
            t += dur
        rep["t1"] = t
        reps.append(rep)
    segs.append({"kind": "rest", "rep": 0, "phase": "R", "t0": t, "t1": t + REST_S,
                 "s0": SRC_LAST, "s1": SRC_LAST, "alpha": 1.0, "arm_deg": 0.0, "end": True})
    t_end = t + REST_S
    n_frames = int(math.floor(t_end * FPS + 1e-9)) + 1
    err = None
    if spec.get("error"):
        e = spec["error"]
        scope = e.get("scope", "reps")
        ramps = None                                   # per window (in, out) seconds; None = ERROR_RAMP_S both ways
        if scope == "reps":
            windows = [(reps[0]["t0"], reps[-1]["t1"])]
        elif scope.startswith("rep") and scope[3:].replace(",", "").isdigit():   # "rep3", "rep2,4": those repetitions
            windows = [(reps[int(n) - 1]["t0"], reps[int(n) - 1]["t1"]) for n in scope[3:].split(",")]
        elif scope.startswith("move"):                 # "move2,4": the moving part (D .. U) of those repetitions.
            ph = [reps[int(n) - 1]["phases"] for n in scope[4:].split(",")]     # The error comes with the whole descent
            windows = [(p["D"][0], p["U"][1]) for p in ph]                      # and goes with the whole ascent: full at
            ramps = [(p["D"][1] - p["D"][0], p["U"][1] - p["U"][0]) for p in ph]   # the bottom, none at the lockout
        elif scope == "bottom":
            windows = [(c - BOTTOM_HALF_S, c + BOTTOM_HALF_S) for c in (sum(r["phases"]["B"]) / 2 for r in reps)]
        else:
            raise ValueError(scope)
        err = {**e, **ERROR_TYPES[e["type"]], "scope": scope, "windows": windows, "ramp_s": ERROR_RAMP_S, "ramps": ramps}
    if spec.get("subst"):                              # B4: repetition `rep` is a different movement (gen.build.SUBST)
        from .build import SUBST
        r = reps[spec["subst"]["rep"] - 1]
        spec = dict(spec, subst=dict(spec["subst"], kind=SUBST[exercise], window=(r["t0"], r["t1"])))
    return {"name": name, **spec, "exercise": exercise, "src_first": SRC_FIRST, "src_last": SRC_LAST,
            "phases_first": SRC_PHASES["D"][0], "motion_end": SRC_PHASES["U"][1],
            "partners": partners, "error": err, "variation": VARIATION_LEVEL, "fps": FPS,
            "duration_s": t_end, "n_frames": n_frames, "segments": segs, "reps": reps}


def depth_frame(exercise, depth):
    """the first source frame of the descent where the source depth (0 lockout .. 1 bottom) reaches depth"""
    import numpy as np
    from .build import source
    d0, d1 = profile(exercise)["phases"]["D"]
    s = np.arange(d0, d1 + 1e-9, 0.25)
    dep = source(exercise).sample(s)[3]
    return float(s[int(np.argmax(dep >= depth))]) if (dep >= depth).any() else float(d1)


def held(sg, p):
    """progress through the source frames of a segment with a hold: time progress p -> source progress"""
    at, h = sg["hold"]
    T = sg["t1"] - sg["t0"]
    M = T - h
    tm = p * T
    if M <= 0:
        return at
    if tm < at * M:
        return tm / M
    if tm < at * M + h:
        return at
    return (tm - h) / M


def locate(tl, t):
    segs = tl["segments"]
    for sg in segs:
        if t < sg["t1"] - 1e-12:
            break
    else:
        sg = segs[-1]
    span = sg["t1"] - sg["t0"]
    p = 0.0 if span <= 0 else min(max((t - sg["t0"]) / span, 0.0), 1.0)
    return sg, p


def error_weight(tl, t):
    e = tl.get("error")
    if not e:
        return 0.0
    best = 0.0
    for n, (t0, t1) in enumerate(e["windows"]):
        if t0 < t < t1:
            if e.get("ramps"):
                x = min((t - t0) / e["ramps"][n][0], (t1 - t) / e["ramps"][n][1])
            else:
                x = min(t - t0, t1 - t) / min(e["ramp_s"], (t1 - t0) / 2)
            best = max(best, 1.0 if x >= 1 else 0.5 - 0.5 * math.cos(math.pi * x))
    return best


def frame_state(tl, j):
    sg, p = locate(tl, j / tl["fps"])
    q = held(sg, p) if sg.get("hold") else p
    s = sg["s0"] + q * (sg["s1"] - sg["s0"])
    first, end = tl["phases_first"], tl["motion_end"]      # arm variation: 0 at the lockout, largest mid-rep
    w = math.sin(math.pi * (s - first) / (end - first)) ** 2 if first <= s <= end else 0.0
    if sg["kind"] == "rest":
        w = 0.0
    return {"seg": sg, "p": p, "s": s, "alpha": sg["alpha"], "arm_deg": sg["arm_deg"] * w,
            "err_w": error_weight(tl, j / tl["fps"])}
