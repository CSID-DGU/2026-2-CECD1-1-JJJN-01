"""Run every exercise x condition x seed x method in parallel -> results/rows.jsonl (one line per exercise,
condition, seed, method).

  .venv\\Scripts\\python run.py --track 1 --tag before          3 exercises, 9 conditions, 30 seeds -> results/before/track1.jsonl
  .venv\\Scripts\\python run.py --track 2 --tag before          the 16 pose-judgement conditions     -> results/before/track2.jsonl
  .venv\\Scripts\\python run.py --exercise squat --cond E0 C3 --seeds 3 --jobs 2 --out x.jsonl      subset (quick check)
  Track 1 runs M, O, D1, A; track 2 runs M only (the pose judgement does not use the frame path).
  --save-samples   also keep every generated clip (joints + local rotations + GT) under data/samples/, data/coach/
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import traceback
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from conditions import COACH_SEED, CONDITIONS, DEV, N_SEEDS, STUDENT_SEED, TRACKS, coach_spec, student_spec   # noqa: E402
from eval.metrics import evaluate                                         # noqa: E402
from exercises import NAMES, profile                                            # noqa: E402
from gen import timeline as TL                                            # noqa: E402
from gen.build import build_pose                                          # noqa: E402
from gen.gt import make_gt                                                # noqa: E402
from gen.skeleton import JOINTS                                           # noqa: E402
from methods import cpdtw                                                 # noqa: E402
from methods.fullframe import FullFrame                                   # noqa: E402
from methods.variants import TOLS, PathMethod, judged_pairs, oracle       # noqa: E402

DATA = HERE / "data"
FPS = TL.FPS
SAVE = False


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


LP_SIGMA_S = 0.05      # "lp" noise: Gaussian smoothing over time, sigma 0.05 s (about 0.12 s wide at half height)


def noisy(joints_cm, sigma_cm, *seed, kind="iid"):
    """Gaussian noise (cm) on every joint coordinate; the ground truth stays clean.
      iid  independent from frame to frame
      lp   the same white noise smoothed over time (LP_SIGMA_S), rescaled to sigma_cm: an error that drifts
           over a few frames, as a pose estimator's does, and that the engine's own smoothing does not remove"""
    if not sigma_cm:
        return joints_cm
    e = np.random.default_rng(list(seed)).normal(0.0, 1.0, joints_cm.shape)
    if kind == "lp":
        from scipy.ndimage import gaussian_filter1d
        e = gaussian_filter1d(e, LP_SIGMA_S * FPS, axis=0, mode="reflect")
        e = e / e.std()
    return joints_cm + sigma_cm * e


@lru_cache(maxsize=8)
def coach(exercise, k, noise_cm=0.0, kind="iid", cond=None):
    """cond: only for a condition that changes the coach (CONDITIONS[cond]["coach"]); None = the usual coach"""
    tl = TL.build(coach_spec(k, exercise, cond), "coach")
    pose = build_pose(tl)
    if SAVE:
        _save(DATA / "coach" / exercise / f"k{k:02d}.npz", joints_cm=pose["joints_cm"], quat=pose["quat"],
              joint_names=np.array(JOINTS), fps=FPS, timeline=json.dumps(tl, default=float))
    return tl, pose, cpdtw.to_track(noisy(pose["joints_cm"], noise_cm, COACH_SEED + k, 1, kind=kind), JOINTS, FPS)


def json_units(units):
    return json.loads(json.dumps(units, default=float))


def one(task):
    exercise, cond, k, save, only_m = task
    global SAVE
    SAVE = save
    try:
        c = CONDITIONS[cond]
        t0 = time.time()
        noise, kind = c.get("noise_cm", 0.0), c.get("noise_kind", "iid")
        ctl, cpose, ct = coach(exercise, k, noise, kind, cond if c.get("coach") else None)
        stl = TL.build(student_spec(cond, k, exercise), cond)
        spose = build_pose(stl)
        gt, ga = make_gt(stl, ctl, spose, JOINTS)
        gt["skip_reps"] = list(c.get("skip_reps", ()))     # student reps whose verdict is not scored (rep_acc_other)
        if SAVE:
            _save(DATA / "samples" / exercise / cond / f"k{k:02d}.npz", joints_cm=spose["joints_cm"], quat=spose["quat"],
                  joint_names=np.array(JOINTS), fps=FPS, gt=json.dumps(gt, default=float),
                  **{f"gt_{n}": v for n, v in ga.items()},
                  **({"joints_clean_cm": spose["joints_clean_cm"]} if "joints_clean_cm" in spose else {}))
        st = cpdtw.to_track(noisy(spose["joints_cm"], noise, STUDENT_SEED + k, 2, kind=kind), JOINTS, FPS)
        base = dict(exercise=exercise, cond=cond, k=k, split="dev" if k in DEV else "test", track=c["track"],
                    group=c["group"], factor=c["factor"], count=c["count"], size=c.get("size"), noise_cm=noise,
                    noise_kind=kind if noise else None)
        rows = []

        def add(method, res, **extra):
            units, g = res.units()
            m = evaluate(gt, ga, json_units(units), g, res.debug["path"], main=profile(exercise)["main"],
                         judged=judged_pairs(res))
            m.update(tau=res.params["tau_deg"], kappa=res.params["kappa"], mirrored=bool(res.mirrored),
                     n_ckpt_coach=len(res.events["coach"]), n_ckpt_student=len(res.events["student"]))
            rows.append({**base, "method": method, **m, **extra})

        rM = cpdtw.run(ct, st, exercise)
        add("M", rM)
        for name, over, weights in () if only_m else c.get("variants", ()):   # M with one setting changed (B1 M0, B7)
            add(name, cpdtw.run(ct, st, exercise, over, weights))
        if c.get("ladder", c["track"] == 1) and not only_m:
            add("O", oracle(rM, ga["phi"], ga["phi_inv"]))
            for name, drops in (("D1", False), ("A", True)):
                pm = PathMethod(ct, st, drops, exercise)
                for tol in TOLS:
                    add(name, pm.result(tol), tol=tol)
                if not drops:
                    add("F", FullFrame(ct, st, exercise, plain=pm).result())
        elif c.get("with_f") and not only_m:                  # B7: the frame-wide DTW alone, next to M
            add("F", FullFrame(ct, st, exercise, plain=PathMethod(ct, st, False, exercise)).result())
        for r in rows:
            r["sec"] = round(time.time() - t0, 2)
        return rows
    except Exception:
        return [{"exercise": exercise, "cond": cond, "k": k, "method": "ERROR", "trace": traceback.format_exc()}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", nargs="*", default=None, choices=NAMES)
    ap.add_argument("--cond", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--save-samples", action="store_true")
    ap.add_argument("--track", default="1", choices=[str(t) for t in TRACKS])
    ap.add_argument("--tag", default="before", help="results/<tag>/track<N>.jsonl (before / after the engine changes)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-m", action="store_true", help="CP-DTW only: no variants, no other methods (B6)")
    opt = ap.parse_args()
    opt.track = int(opt.track) if opt.track.isdigit() else opt.track
    opt.out = opt.out or str(HERE / "results" / opt.tag / f"track{opt.track}.jsonl")
    conds = opt.cond or list(TRACKS[opt.track])
    # longest first (the 7-rep clips) -> better load balance
    tasks = [(e, c, k, opt.save_samples, opt.only_m) for k in range(opt.seeds) for e in (opt.exercise or NAMES) for c in conds
             if e in CONDITIONS[c].get("exercises", NAMES)]
    tasks.sort(key=lambda t: -TL.build(student_spec(t[1], t[2], t[0]), t[1])["n_frames"])
    out = Path(opt.out); out.parent.mkdir(parents=True, exist_ok=True)
    t0, n_err = time.time(), 0
    with open(out, "w", encoding="utf-8") as f, Pool(opt.jobs) as pool:
        for n, rows in enumerate(pool.imap_unordered(one, tasks, chunksize=1), 1):
            for r in rows:
                if r["method"] == "ERROR":
                    n_err += 1
                    print(f"!! {r['exercise']} {r['cond']} k{r['k']}\n{r['trace']}", flush=True)
                f.write(json.dumps(r, default=float) + "\n")
            if n % 50 == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"{n}/{len(tasks)} samples, {el / 60:.1f} min, eta {el / n * (len(tasks) - n) / 60:.1f} min, errors {n_err}", flush=True)
    print(f"done: {out} ({time.time() - t0:.0f} s, errors {n_err})")


if __name__ == "__main__":
    main()
