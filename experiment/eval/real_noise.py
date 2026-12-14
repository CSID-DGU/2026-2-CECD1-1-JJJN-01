"""How shaky is a real skeleton, on the experiment's noise scale?  (python -m eval.real_noise)

Real input: the squat in frontend/src/mocks/posture_squat/result.json (WHAM -> IK -> user.bvh, the scorer's input).
Its frames are in playback order: the user's own frames, some repeated, none interpolated (backend
result/frame_map.py), so dropping the repeats gives back the clip.

Measure: per bone (trunk, thighs, shanks, upper arms, forearms) the RMS angle between the bone direction and its
0.15 s Gaussian-smoothed direction, i.e. everything faster than 0.15 s. Movement counts too, so on a real clip the
value is an upper bound on the noise. The same measure on generator clips (clean and with the B3 noise) tells
how much each noise level adds: sqrt(noisy^2 - clean^2).  Slower errors (depth drift, a bias) are not seen."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import run
from gen.skeleton import JOINTS

MOCK = Path(__file__).resolve().parents[2] / "frontend/src/mocks/posture_squat/result.json"
SMOOTH_S = 0.15
GEN = dict(pelvis="Hips", neck="Neck", ls="LeftArm", le="LeftForeArm", lw="LeftHand", rs="RightArm",
           re="RightForeArm", rw="RightHand", lh="LeftUpLeg", lk="LeftLeg", la="LeftFoot", rh="RightUpLeg",
           rk="RightLeg", ra="RightFoot")
REAL = dict(pelvis="pelvis", neck="neck", ls="left_shoulder", le="left_elbow", lw="left_wrist", rs="right_shoulder",
            re="right_elbow", rw="right_wrist", lh="left_hip", lk="left_knee", la="left_ankle", rh="right_hip",
            rk="right_knee", ra="right_ankle")
BONES = [("pelvis", "neck"), ("lh", "lk"), ("lk", "la"), ("rh", "rk"), ("rk", "ra"),
         ("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw")]
LEVELS = [("iid", 0.5), ("iid", 1.0), ("lp", 0.5), ("lp", 1.0)]


def jitter(joints, names, m, fps):
    """mean over the bones of the RMS angle (deg) to the smoothed direction"""
    idx = {k: list(names).index(v) for k, v in m.items()}
    out = []
    for p, c in BONES:
        v = joints[:, idx[c]] - joints[:, idx[p]]
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        sm = gaussian_filter1d(u, SMOOTH_S * fps, axis=0, mode="nearest")
        sm /= np.linalg.norm(sm, axis=1, keepdims=True)
        out.append(np.sqrt(np.mean(np.degrees(np.arccos(np.clip((u * sm).sum(1), -1, 1))) ** 2)))
    return float(np.mean(out))


def main():
    print(f"bone-direction jitter faster than {SMOOTH_S} s (deg, RMS, mean of {len(BONES)} bones)")
    for ex in ["squat", "deadlift", "bench_press"]:
        clean = np.mean([jitter(run.coach(ex, k)[1]["joints_cm"], JOINTS, GEN, run.FPS) for k in range(3)])
        row = [f"{ex:12s} clean {clean:4.2f}"]
        for kind, sig in LEVELS:
            v = np.mean([jitter(run.noisy(run.coach(ex, k)[1]["joints_cm"], sig, 999, k, kind=kind), JOINTS, GEN,
                                run.FPS) for k in range(3)])
            row.append(f"{kind} {sig}: {v:4.2f} (adds {np.sqrt(max(v * v - clean * clean, 0)):4.2f})")
        print("  ".join(row))
    d = json.load(open(MOCK, encoding="utf-8"))
    for who in ["student", "coachRetargeted"]:
        f = np.array(d[who]["frames"]) * 100
        keep = [0] + [i for i in range(1, len(f)) if not np.array_equal(f[i], f[i - 1])]
        print(f"real {who:16s} {len(keep)} frames: {jitter(f[keep], d[who]['jointNames'], REAL, d[who]['fps']):4.2f}"
              "  (movement included: an upper bound)")


if __name__ == "__main__":
    main()
