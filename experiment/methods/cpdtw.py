"""M: CP-DTW (engine/pipeline/motion_scoring) with the service setting, on joint coordinates.

The engine is imported as-is (not copied, not modified). The setting is the one the backend uses
(backend/app/result/result_builder.py): auto_tau=True and the exercise's main-bone weights
(main bones 1, the others Config.other_bones), try_mirror=True.
"""
from __future__ import annotations

import json
import os

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCORING_DIR = REPO / "engine" / "pipeline" / "motion_scoring"
if str(SCORING_DIR) not in sys.path:
    sys.path.insert(0, str(SCORING_DIR))

from motion_scoring import Config, main_weights, score             # noqa: E402
from motion_scoring.step1_preprocess import track_from_joints      # noqa: E402

from exercises import profile                                      # noqa: E402

# Remy (Mixamo) joint -> SMPL-22 name (same as squat_anime/exp1/compare_wham.py SMPL_FROM_REMY)
SMPL_FROM_REMY = {
    'pelvis': 'Hips', 'left_hip': 'LeftUpLeg', 'right_hip': 'RightUpLeg', 'spine1': 'Spine',
    'left_knee': 'LeftLeg', 'right_knee': 'RightLeg', 'spine2': 'Spine1',
    'left_ankle': 'LeftFoot', 'right_ankle': 'RightFoot', 'spine3': 'Spine2',
    'left_foot': 'LeftToeBase', 'right_foot': 'RightToeBase', 'neck': 'Neck',
    'left_collar': 'LeftShoulder', 'right_collar': 'RightShoulder', 'head': 'Head',
    'left_shoulder': 'LeftArm', 'right_shoulder': 'RightArm', 'left_elbow': 'LeftForeArm',
    'right_elbow': 'RightForeArm', 'left_wrist': 'LeftHand', 'right_wrist': 'RightHand',
}


def service(exercise, over=None, weights="main"):
    """(Config, bone weights) of the service for this exercise.
    over     Config fields to change (a method variant, e.g. w_pos=0); EXP_CFG (dev sweeps) applies on top
    weights  "main" = the service's main-bone weights, "ones" = every bone 1 (no main bones)"""
    kw = dict(auto_tau=True)
    kw.update(over or {})
    kw.update(json.loads(os.environ.get("EXP_CFG", "{}")))
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}    # JSON lists -> Config tuples
    cfg = replace(Config(), **kw)
    w = main_weights(profile(exercise)["main"], cfg) if weights == "main" else None
    return cfg, w


def to_track(joints_cm, joint_names, fps):
    """Mixamo joints [N,J,3] (cm, Z up) -> motion_scoring Track (SMPL-22 order, Y up, no mirroring)."""
    names = [str(n) for n in joint_names]
    J = np.asarray(joints_cm, float)[:, [names.index(b) for b in SMPL_FROM_REMY.values()]]
    J = np.stack([J[..., 0], J[..., 2], -J[..., 1]], axis=-1)       # Z-up -> Y-up
    t = np.arange(len(J)) / float(fps)
    return track_from_joints(J, t, up="y", joint_names=list(SMPL_FROM_REMY))


def run(coach, student, exercise, over=None, weights="main"):
    """coach / student: motion_scoring Tracks -> Result (CP-DTW, service setting, or a variant of it)."""
    cfg, w = service(exercise, over, weights)
    return score(coach, student, cfg, bone_weights=w, try_mirror=True)
