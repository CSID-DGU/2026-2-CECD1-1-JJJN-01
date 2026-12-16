"""The three exercises: where one source repetition is, how it splits into phases, which bones carry it.

One repetition = D (down) B (bottom) U (up) S (lockout, standing between reps), in source frames (60 fps).
`first` is the lockout pose the clip rests in before and after; the repetition ends in the same pose (`last`).
`main` = the exercise's main bones, the same lists as backend/app/result/exercises/<name>.py MAIN_BONES.
"""
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent / "data" / "source"
LEGS = ("trunk", "l_thigh", "r_thigh", "l_shank", "r_shank")
ARMS = ("l_upper_arm", "r_upper_arm", "l_forearm", "r_forearm")

EXERCISES = {
    "squat": dict(
        label="스쿼트", fbx="Air Squat.fbx", src="air_squat_src.npz", first=1.0, last=112.0,
        phases={"D": (1.0, 46.0), "B": (46.0, 53.0), "U": (53.0, 88.0), "S": (88.0, 112.0)}, main=LEGS),
    "deadlift": dict(
        label="데드리프트", fbx="Deadlift.fbx", src="deadlift_src.npz", first=1.0, last=192.0,
        phases={"D": (12.0, 84.0), "B": (84.0, 102.0), "U": (102.0, 162.0), "S": (162.0, 192.0)}, main=LEGS),
    "bench_press": dict(
        label="벤치프레스", fbx="Bench Press.fbx", src="bench_press_src.npz", first=1.0, last=180.0,
        phases={"D": (12.0, 90.0), "B": (90.0, 100.0), "U": (100.0, 150.0), "S": (150.0, 180.0)}, main=ARMS),
}
NAMES = list(EXERCISES)
DEFAULT = "squat"


def profile(name=None):
    return EXERCISES[name or DEFAULT]


def source_path(name=None):
    return SOURCE_DIR / profile(name)["src"]
