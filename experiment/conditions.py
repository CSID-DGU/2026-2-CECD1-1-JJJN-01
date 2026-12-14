"""The conditions of the two experiments. Every condition runs for every exercise (exercises.py) and N_SEEDS
seeds: seeds DEV are for choosing (D1's pairing tolerance, code changes), seeds TEST are reported.

Track 1, alignment (CP-DTW vs plain DTW): (same count / 3 reps / 7 reps) x (no difference / one slow rep /
one short-range rep). The coach always does COACH_REPS repetitions. The student:
  count    5 (same) | 3 (two missing) | 7 (two extra)
  factor   none | speed: repetition REP takes SLOW times as long (D, B, U; the lockout between reps is not stretched)
                | pose:  repetition REP reaches only ROM of the range (every joint blended towards the lockout pose)

Track 2, the pose judgement: always 5 repetitions (no alignment problem). The error is in repetitions
ERR_REPS only, the others are clean, so one clip gives detections and false alarms.
  V-E0            no difference
  V-R90 .. V-R60  range of motion 90 .. 60 %
  V-X10 .. V-X30  the exercise's own main-bone error, 10 .. 30 deg (X_ERROR: squat, deadlift = trunk leaning
                  forward; bench press = both arms, i.e. the bar, shifted towards the feet)
  ...+n           the same with noise on the joint coordinates of both clips (NOISE_CM, independent per frame)
"""
N_SEEDS = 30
DEV = range(0, 10)
TEST = range(10, 30)
COACH_SEED = 1000
STUDENT_SEED = 2000

COACH_REPS = 5
REP = 2            # the repetition that carries the difference
SLOW = 1.6         # > the 1.25 rule with margin (11-20: 90 % of slow reps found from x1.47)
ROM = 0.7          # 70 % of the range of motion


# feedback.md B1, the method ladder: every alignment condition also runs these variants of M, and F (the prior-art
# whole-clip DTW comparing every frame pair) next to D1 / A / O (run.py)
#   M0  CP-DTW without the position term of the checkpoint pairing (how many visits apart two checkpoints are)
LADDER = (("M0", {"w_pos": 0.0}, "main"),)


def build_conditions():
    out = {}
    for count, cname in ((5, None), (3, "C3"), (7, "C7")):
        for factor, tag in (("none", None), ("speed", "T"), ("pose", "P")):
            name = "+".join(x for x in (cname, tag) if x) or "E0"
            c = dict(reps=count, count=count, group="same" if count == COACH_REPS else "diff", factor=factor,
                     ladder=True, variants=LADDER)
            if factor == "speed":
                c["rep_scale"] = {REP: SLOW}
            if factor == "pose":
                c["error"] = dict(type="P2", size=ROM, scope=f"rep{REP}")
            out[name] = c
    return out


ERR_REPS = (2, 4)
NOISE_CM = 0.5
ROM_STEPS = (0.9, 0.8, 0.7, 0.6)
X_STEPS = (10, 20, 30)
X_ERROR = {"squat": "P1", "deadlift": "P1", "bench_press": "P5"}
X_LABEL = {"squat": "상체 숙임", "deadlift": "상체 숙임", "bench_press": "팔(바) 치우침"}


def build_track2():
    out = {}
    reps = ",".join(map(str, ERR_REPS))
    for noise in (0.0, NOISE_CM):
        sfx = "+n" if noise else ""
        base = dict(reps=COACH_REPS, count=COACH_REPS, group="same", noise_cm=noise)
        out["V-E0" + sfx] = dict(base, factor="none", size=None)
        for a in ROM_STEPS:
            out[f"V-R{round(a * 100)}{sfx}"] = dict(base, factor="rom", size=a, error=dict(type="P2", size=a, scope="rep" + reps))
        for d in X_STEPS:      # type "X": the exercise decides (student_spec). Only while the body moves ("move"):
            # the lean comes with the descent and goes with the ascent, the lockout between repetitions is clean
            out[f"V-X{d}{sfx}"] = dict(base, factor="main", size=d, error=dict(type="X", size=d, scope="move" + reps))
    return out


# ---------------------------------------------------------------- feedback.md B experiments
# B2: can a single repetition make the alignment pair a descent with an ascent? Repetition REP of five changes:
#   H30 .. H70  it goes down only to 30 / 50 / 70 % of the depth and comes back up the same way
#   K15 .. K40  it stops for 0.15 / 0.25 / 0.4 s halfway down (where the depth is 50 %) and goes on down
#   Z05, Z10    it stops at the bottom for 0.5 / 1.0 s
HALF_DEPTHS = (0.3, 0.5, 0.7)
HESITATIONS = (0.15, 0.25, 0.4)
BOTTOM_HOLDS = (0.5, 1.0)


def build_b2():
    out = {}
    base = dict(reps=COACH_REPS, count=COACH_REPS, group="same", ladder=True, variants=LADDER, skip_reps=(REP,))
    for x in HALF_DEPTHS:
        out[f"H{round(x * 100)}"] = dict(base, factor="partial", size=x, partial=dict(rep=REP, depth=x))
    for h in HESITATIONS:
        out[f"K{round(h * 100)}"] = dict(base, factor="hesitate", size=h,
                                         holds=[dict(rep=REP, phase="D", at="depth:0.5", sec=h)])
    for h in BOTTOM_HOLDS:
        out[f"Z{round(h * 10):02d}"] = dict(base, factor="bottom_hold", size=h,
                                            holds=[dict(rep=REP, phase="B", at=0.5, sec=h)])
    return out


# B3: noise. Track 1's nine conditions with noise (both clips, the ground truth stays clean), and track 2's with
# the larger noise. iid = independent from frame to frame (as track 2's 0.5 cm), lp = smoothed over time
NOISE_LEVELS = (("n05", 0.5, "iid"), ("n10", 1.0, "iid"), ("lp10", 1.0, "lp"))
NOISE_LEVELS_T2 = (("n10", 1.0, "iid"), ("lp10", 1.0, "lp"))


def build_b3(track1, track2):
    a = {f"{name}~{tag}": dict(c, noise_cm=cm, noise_kind=kind)
         for tag, cm, kind in NOISE_LEVELS for name, c in track1.items()}
    b = {}
    for name, c in track2.items():
        if c["noise_cm"]:
            continue
        for tag, cm, kind in NOISE_LEVELS_T2:
            b[f"{name}+{tag}"] = dict(c, noise_cm=cm, noise_kind=kind)
    return a, b


# B4: verdict kinds not tried yet. SUB40 / SUB70: repetition REP is a different movement, 40 / 70 deg at its bottom (gen.build.SUBST: squat -> good
# morning, deadlift -> knee-dominant squat, bench press -> fly). HC05 / HC10: the coach stops at the bottom of its
# repetition REP for 0.5 / 1.0 s, the student does not (a missing hold). The student-only stop is B2's Z05 / Z10,
# the fast repetition B5's F06
SUBST_STEPS = (40, 70)     # the substitute's amplitude (deg) at the bottom


def build_b4():
    base = dict(reps=COACH_REPS, count=COACH_REPS, group="same", ladder=True, variants=LADDER)
    out = {f"SUB{d}": dict(base, factor="subst", size=d, subst=dict(rep=REP, deg=d), skip_reps=(REP,)) for d in SUBST_STEPS}
    for h in BOTTOM_HOLDS:
        out[f"HC{round(h * 10):02d}"] = dict(base, factor="coach_hold", size=h,
                                             coach=dict(holds=[dict(rep=REP, phase="B", at=0.5, sec=h)]))
    return out


# B5: sizes and places. Repetition REP slower (x1.2 / 1.4 / 2.0; track 1 has 1.6) or faster (x0.8 / 0.6); the
# whole student 1.3 x slower (G13: no repetition is slow against the student's own tempo); REP both slow (x1.6) and
# short-range (70 %) (TP); the short-range repetition first or last (P1, P5)
SPEEDS = (1.2, 1.4, 1.6, 2.0, 0.8, 0.6)   # 1.6 = track 1 "T", again here so the curve is one run


def build_b5():
    base = dict(reps=COACH_REPS, count=COACH_REPS, group="same", ladder=True, variants=LADDER)
    out = {}
    for x in SPEEDS:
        out[f"{'T' if x > 1 else 'F'}{round(x * 10):02d}"] = dict(base, factor="speed", size=x, rep_scale={REP: x})
    out["G13"] = dict(base, factor="tempo", size=1.3, tempo=1.3)
    out["TP"] = dict(base, factor="speed+pose", size=None, rep_scale={REP: SLOW},
                     error=dict(type="P2", size=ROM, scope=f"rep{REP}"))
    for r in (1, COACH_REPS):
        out[f"P{r}"] = dict(base, factor="pose", size=r, error=dict(type="P2", size=ROM, scope=f"rep{r}"))
    return out


# B7: the November numbers of the result report again, with today's engine. Track 2's sixteen conditions plus
# knee-in (squat, 5-20 deg), trunk lean 45 deg (squat, deadlift) and arms raised forward (squat, 20 / 40 deg: not a
# main bone of the squat: November's "arm raise", not to be flagged), each scored by M, by two ablations of it and by
# F (frame-wide DTW: B1 found it flags nothing in the same-count clips; here, does it still find small errors):
#   Mtau  tau, kappa fixed (Config defaults 4.05 deg, 5.8) instead of estimated from the coach
#   Mw1   every bone weighs 1 (no main bones)
ABLATIONS = (("Mtau", {"auto_tau": False}, "main"), ("Mw1", {}, "ones"))
KNEE_STEPS = (5, 10, 15, 20)
ARM_STEPS = (20, 40)


def build_b7(track2):
    out = {f"B7:{n}": dict(c, variants=ABLATIONS, with_f=True) for n, c in track2.items()}
    base = dict(reps=COACH_REPS, count=COACH_REPS, group="same", noise_cm=0.0, variants=ABLATIONS, with_f=True)
    reps = ",".join(map(str, ERR_REPS))
    for d in KNEE_STEPS:
        out[f"B7:V-K{d}"] = dict(base, factor="knee", size=d, exercises=("squat",),
                                 error=dict(type="P3", size=d, scope="move" + reps))
    out["B7:V-X45"] = dict(base, factor="main", size=45, exercises=("squat", "deadlift"),
                           error=dict(type="X", size=45, scope="move" + reps))
    for d in ARM_STEPS:
        out[f"B7:V-A{d}"] = dict(base, factor="arm", size=d, exercises=("squat",),
                                 error=dict(type="A", size=d, scope="move" + reps))
    return out


_T1, _T2 = build_conditions(), build_track2()
_B3A, _B3B = build_b3(_T1, _T2)
TRACKS = {1: _T1, 2: _T2, "b2": build_b2(), "b3a": _B3A, "b3b": _B3B, "b4": build_b4(), "b5": build_b5(),
          "b7": build_b7(_T2)}
CONDITIONS = {name: dict(c, track=t) for t, cs in TRACKS.items() for name, c in cs.items()}
# B6: the thresholds +-30 %, on the dev seeds of every condition with a verdict to get right (no noise), CP-DTW only
# (run.py --only-m). The rows keep the track of their condition.
B6_TRACKS = (1, "b2", "b4", "b5")
B6 = [n for t in B6_TRACKS for n in TRACKS[t]] + [n for n, c in TRACKS[2].items() if not c["noise_cm"]]
TRACKS["b6"] = {n: CONDITIONS[n] for n in B6}


def student_spec(cond, k, exercise):
    c = CONDITIONS[cond]
    spec = {"role": "student", "seed": STUDENT_SEED + k, "exercise": exercise, "reps": c["reps"]}
    for key in ("rep_scale", "holds", "partial", "tempo", "subst"):
        if key in c:
            spec[key] = c[key]
    if "error" in c:
        e = dict(c["error"])
        if e["type"] == "X":
            e["type"] = X_ERROR[exercise]
        spec["error"] = e
    return spec


def coach_spec(k, exercise, cond=None):
    spec = {"role": "coach", "seed": COACH_SEED + k, "exercise": exercise, "reps": COACH_REPS}
    spec.update((CONDITIONS[cond].get("coach") or {}) if cond else {})      # B4: a coach that pauses at the bottom
    return spec
