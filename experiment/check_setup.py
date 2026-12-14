"""Generator check, per exercise (no experiment yet).

  1) numpy FK reproduces Blender's world joint positions for every source frame
  2) the repetition is a loop: the lockout pose the clip rests in (first frame) = the pose a repetition starts
     from (first frame of D) = the pose it ends in (last frame)
  3) a clip against itself: the ground-truth correspondence is the identity and CP-DTW reports nothing
  4) with the ground-truth frame path (method O) the alignment metric is perfect in every condition

Usage: .venv\\Scripts\\python check_setup.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from conditions import CONDITIONS, coach_spec, student_spec   # noqa: E402
from eval.metrics import evaluate                             # noqa: E402
from exercises import EXERCISES, source_path                  # noqa: E402
from gen import timeline as TL                                # noqa: E402
from gen.build import build_pose                              # noqa: E402
from gen.gt import make_gt                                    # noqa: E402
from gen.skeleton import JOINTS, Skeleton                     # noqa: E402
from methods import cpdtw                                     # noqa: E402
from methods.variants import oracle                           # noqa: E402
from run import json_units                                    # noqa: E402

ok = True
for name, ex in EXERCISES.items():
    z = np.load(source_path(name))
    sk = Skeleton.load(source_path(name))
    M = sk.fk(z["rot_quat"], z["loc"], z["scale"])
    e_fk = 100 * np.abs(sk.heads_world(M) - z["head_world"]).max()
    J = 100 * sk.joints(M)
    f = lambda frame: J[int(frame) - int(z["frames"][0])]
    e_loop = max(np.abs(f(ex["first"]) - f(ex["phases"]["D"][0])).max(), np.abs(f(ex["first"]) - f(ex["last"])).max())
    height = J[:, :, 2].max() - J[:, :, 2].min()
    print(f"[{name}] frames {int(z['frames'][0])}-{int(z['frames'][-1])}, FK vs Blender max {e_fk:.1e} cm, "
          f"lockout first / D start / last differ by max {e_loop:.2f} cm, joint height span {height:.0f} cm")
    ok &= e_fk < 1e-3 and e_loop < 1.0

    tl = TL.build(coach_spec(0, name), "coach")
    pose = build_pose(tl)
    gt, ga = make_gt(tl, tl, pose, JOINTS)
    tr = cpdtw.to_track(pose["joints_cm"], JOINTS, TL.FPS)
    r = cpdtw.run(tr, tr, name)
    units, g = r.units()
    flags = [u for u in units if u["structure"] != "match" or (u.get("timing") or {}).get("label") or u.get("pose")]
    ident = np.abs(ga["phi"] - np.arange(len(ga["phi"]))).max()
    print(f"    clip vs itself: phi - identity max {ident:.1e} frames, global tempo {g:.3f}, flagged units {len(flags)}, "
          f"checkpoints {len(r.events['coach'])}, foot error {pose['foot_err_cm']:.2f} cm")
    ok &= ident < 1e-6 and abs(g - 1) < 1e-3 and not flags

    worst = 1.0
    for cond in CONDITIONS:
        ctl = TL.build(coach_spec(1, name), "coach"); cp = build_pose(ctl)
        stl = TL.build(student_spec(cond, 1, name), cond); sp = build_pose(stl)
        gt, ga = make_gt(stl, ctl, sp, JOINTS)
        rM = cpdtw.run(cpdtw.to_track(cp["joints_cm"], JOINTS, TL.FPS), cpdtw.to_track(sp["joints_cm"], JOINTS, TL.FPS), name)
        rO = oracle(rM, ga["phi"], ga["phi_inv"])
        units, g = rO.units()
        worst = min(worst, evaluate(gt, ga, json_units(units), g, rO.debug["path"])["acc100"])
    print(f"    ground-truth path (O): lowest Acc@100ms over the {len(CONDITIONS)} conditions {worst:.3f}")
    ok &= worst > 0.99

print("OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
