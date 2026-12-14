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


def build_conditions():
    out = {}
    for count, cname in ((5, None), (3, "C3"), (7, "C7")):
        for factor, tag in (("none", None), ("speed", "T"), ("pose", "P")):
            name = "+".join(x for x in (cname, tag) if x) or "E0"
            c = dict(reps=count, count=count, group="same" if count == COACH_REPS else "diff", factor=factor)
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


TRACKS = {1: build_conditions(), 2: build_track2()}
CONDITIONS = {name: dict(c, track=t) for t, cs in TRACKS.items() for name, c in cs.items()}


def student_spec(cond, k, exercise):
    c = CONDITIONS[cond]
    spec = {"role": "student", "seed": STUDENT_SEED + k, "exercise": exercise, "reps": c["reps"]}
    if "rep_scale" in c:
        spec["rep_scale"] = c["rep_scale"]
    if "error" in c:
        e = dict(c["error"])
        if e["type"] == "X":
            e["type"] = X_ERROR[exercise]
        spec["error"] = e
    return spec


def coach_spec(k, exercise):
    return {"role": "coach", "seed": COACH_SEED + k, "exercise": exercise, "reps": COACH_REPS}
