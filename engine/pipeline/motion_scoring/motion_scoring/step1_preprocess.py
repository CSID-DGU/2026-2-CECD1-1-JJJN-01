"""[1] Preprocess: joints -> body-frame bone directions -> SG smoothing, speed, acceleration, arc length."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config

# Bones as (name, parent joint, child joint) in SMPL indices.
SMPL_BONES = (
    ("l_thigh", 1, 4), ("r_thigh", 2, 5), ("l_shank", 4, 7), ("r_shank", 5, 8),
    ("trunk", 0, 12), ("head", 12, 15),
    ("l_upper_arm", 16, 18), ("r_upper_arm", 17, 19), ("l_forearm", 18, 20), ("r_forearm", 19, 21),
)
SMPL_NAMES = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
              "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
              "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hand", "right_hand")
UP_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class Track:
    """Raw input: timestamps [N] (s), bone unit vectors [N, K, 3] in a body-centred frame
    (x = lateral, y = up, z = forward), optional confidence [N, K] in 0..1."""
    t: np.ndarray
    bones: np.ndarray
    bone_names: tuple
    conf: np.ndarray | None = None

    def mirrored(self) -> "Track":
        """Left/right swap (student imitating the coach like a mirror)."""
        idx = list(range(len(self.bone_names)))
        for k, n in enumerate(self.bone_names):
            for a, b in (("l_", "r_"), ("r_", "l_")):
                if n.startswith(a) and b + n[2:] in self.bone_names:
                    idx[k] = self.bone_names.index(b + n[2:])
        b = self.bones[:, idx].copy()
        b[..., 0] *= -1
        conf = None if self.conf is None else self.conf[:, idx]
        return Track(self.t, b, self.bone_names, conf)


def _unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def main_weights(main, cfg: Config = Config(), bones=SMPL_BONES):
    """Bone weights (score(bone_weights=...)) for an exercise whose main bones are `main`, by name: 1 for
    those, cfg.other_bones for the others. None (every bone counts alike) if `main` is None or empty.

    The scorer itself knows no exercise: it compares all the bones it is given. Which of them carry the
    exercise is the caller's knowledge (legs and trunk in a squat, the arms in a bench press), and this is how
    it is passed on. The weights count in the speed (checkpoints) and in the pose distance (alignment, tau);
    the bones of a unit (step5_segments) are reported for every bone whatever its weight."""
    if not main:
        return None
    names = [n for n, _, _ in bones]
    unknown = sorted(set(main) - set(names))
    if unknown:
        raise ValueError(f"unknown bones {unknown}: the bones are {names}")
    return np.array([1.0 if n in main else cfg.other_bones for n in names])


def track_from_joints(joints, t, up="y", conf=None, joint_names=None, bones=SMPL_BONES) -> Track:
    """joints [N, J, 3] (SMPL order, or any order with joint_names) -> heading-normalised bone track."""
    joints = np.asarray(joints, float)
    if joint_names is not None:
        order = [list(joint_names).index(n) for n in SMPL_NAMES[:22]]
        joints = joints[:, order]
        if conf is not None:
            conf = np.asarray(conf)[:, order]
    sign = -1.0 if up.startswith("-") else 1.0
    u = np.zeros(3); u[UP_AXES[up[-1]]] = sign
    # per-frame body frame: x = hip axis projected on the ground plane, y = up, z = forward
    hip = joints[:, 2] - joints[:, 1]
    hip = _unit(hip - (hip @ u)[:, None] * u)
    # up x hip (not hip x up): hip points to the person's right, so this is the way the toes point.
    # Angles do not depend on the sign; only the forward / backward labels of motion_summary do.
    fwd = _unit(np.cross(u, hip))
    R = np.stack([hip, np.broadcast_to(u, hip.shape), fwd], axis=1)       # [N, 3, 3] rows = new axes
    vec = np.stack([joints[:, c] - joints[:, p] for _, p, c in bones], axis=1)
    local = np.einsum("nij,nkj->nki", R, vec)
    bconf = None
    if conf is not None:
        conf = np.asarray(conf, float)
        bconf = np.stack([np.minimum(conf[:, p], conf[:, c]) for _, p, c in bones], axis=1)
    return Track(np.asarray(t, float), _unit(local), tuple(n for n, _, _ in bones), bconf)


def load_npz(path: str | Path, up="y") -> Track:
    """NPZ with joints [T, J, 3] and times [T] (or fps); optional joint_names, confidence [T, J]."""
    z = np.load(path, allow_pickle=False)
    joints = z["joints"]
    if "times" in z:
        t = z["times"]
    elif "timestamps" in z:
        t = z["timestamps"]
    else:
        t = np.arange(len(joints)) / float(z["fps"])
    names = tuple(str(n) for n in z["joint_names"]) if "joint_names" in z else None
    conf = z["confidence"] if "confidence" in z else None
    return track_from_joints(joints, t, up, conf, names)


# ---------------------------------------------------------------- Savitzky-Golay with derivatives
def sg_coeffs(t, window_s, order):
    """Savitzky-Golay fit: P [order + 1, window] (row d = coefficients of the d-th polynomial term at the
    window centre) and the half width in frames (window in seconds; uses the median dt)."""
    dt = float(np.median(np.diff(t)))
    half = max(order, int(round(window_s / dt / 2)))
    xs = np.arange(-half, half + 1) * dt
    return np.linalg.pinv(np.vander(xs, order + 1, increasing=True)), half


def savgol(t, x, window_s, order):
    """Smoothing + 1st + 2nd derivative along axis 0 (window in seconds; uses the median dt)."""
    P, half = sg_coeffs(t, window_s, order)
    flat = x.reshape(len(x), -1)
    pad = np.pad(flat, ((half, half), (0, 0)), mode="edge")
    out = []
    for deriv, fact in ((0, 1.0), (1, 1.0), (2, 2.0)):
        k = P[deriv] * fact
        res = np.stack([np.convolve(pad[:, j], k[::-1], mode="valid") for j in range(flat.shape[1])], 1)
        out.append(res.reshape(x.shape))
    return out


def noise_speed(t, raw, smooth, w, cfg: Config):
    """Speed (deg/s) that measurement noise alone gives a motionless body.

    White-noise model: the smoothing residual (raw - smooth) of a least-squares fit has variance
    s^2 (1 - h0), h0 = centre coefficient of the smoothing kernel, which gives the noise variance s^2 per
    bone coordinate (median absolute deviation, so movement does not inflate it); the derivative estimate
    then has variance s^2 * sum(k^2), k = derivative kernel. Slow jitter is not white and is only partly
    covered: on the example clips this explains 55-65 % of the speed seen while standing still, and all
    of it for noise added per frame."""
    P, half = sg_coeffs(t, cfg.sg_window_s, cfg.sg_order)
    resid = raw - smooth                                                   # [N, K, 3]
    mad = np.median(np.abs(resid - np.median(resid, axis=0)), axis=0) * 1.4826
    var = mad ** 2 / max(1.0 - float(P[0][half]), 1e-9)                    # per bone coordinate
    per_bone = var.sum(1) * float((P[1] ** 2).sum())                       # E |d bone / dt|^2, (rad/s)^2
    return float(np.degrees(np.sqrt((per_bone * w).sum() / w.sum())))


def still_speed(t, b, speed, w, cfg: Config):
    """Speed (deg/s) seen where the body is still: windows of still_window_s whose pose stays within
    still_spread_deg of the window's mean pose (weighted mean angle over bones, every frame) -> the lower
    quartile of their median speeds; 0 if there are none. The white-noise model (noise_speed) misses most of
    a slow, correlated jitter, which then keeps a resting body above v_low: no rest, no pause, every stop a
    turn (B3, noise smoothed over 0.05 s: 30-40 % of it explained)."""
    n = len(t)
    k = max(3, int(round(cfg.still_window_s / float(np.median(np.diff(t))))))
    if n < k:
        return 0.0
    win = np.lib.stride_tricks.sliding_window_view(b, k, axis=0)        # [n-k+1, K, 3, k]
    mean = _unit(win.mean(-1))                                          # [n-k+1, K, 3]
    cos = np.clip((win * mean[..., None]).sum(2), -1.0, 1.0)            # [n-k+1, K, k]
    ang = np.degrees(np.arccos(cos))
    spread = ((ang * w[None, :, None]).sum(1) / w.sum()).max(-1)         # [n-k+1]
    ok = spread < cfg.still_spread_deg
    if not ok.any():
        return 0.0
    med = np.median(np.lib.stride_tricks.sliding_window_view(speed, k), axis=-1)[ok]
    return float(np.percentile(med, 25))


class Clip:
    """Preprocessed motion. Attributes are per frame unless noted.
    noise_floor: set the speed levels as if the noise speed (deg/s) were at least this. score() passes the
    higher of the two clips' noise speeds, so that "still" means the same in both."""

    def __init__(self, track: Track, cfg: Config, bone_weights=None, noise_floor=None):
        self.track = track
        self.t = track.t
        self.names = track.bone_names
        K = len(self.names)
        self.w = np.ones(K) if bone_weights is None else np.asarray(bone_weights, float)
        conf = np.ones((len(self.t), K)) if track.conf is None else np.asarray(track.conf, float)
        self.conf = conf
        self.conf_ok = conf.mean(1) >= cfg.low_conf
        raw = track.bones.copy()
        if not self.conf_ok.all() and self.conf_ok.sum() >= 2:
            # bridge low-confidence frames by interpolation so they do not create fake events / drops;
            # the pipeline withholds judgement on them
            good = np.where(self.conf_ok)[0]
            for k in range(K):
                for c in range(3):
                    raw[:, k, c] = np.interp(self.t, self.t[good], raw[good, k, c])
            raw = _unit(raw)
        b, db, ddb = savgol(self.t, raw, cfg.sg_window_s, cfg.sg_order)
        self.b = _unit(b)                                              # [N, K, 3]
        self.db, self.ddb = db, ddb
        wsum = self.w.sum()
        sq = (np.linalg.norm(db, axis=2) ** 2 * self.w).sum(1) / wsum
        self.speed = np.degrees(np.sqrt(sq))                           # deg/s (RMS over bones)
        # measurement noise and motion add in quadrature: remove the noise part, so that "still" means the
        # same thing for a clean and a jittery skeleton
        self.noise = noise_speed(self.t, raw, b, self.w, cfg) if cfg.noise_gain > 0 else 0.0
        if cfg.noise_gain > 0 and cfg.still_noise:
            self.noise = max(self.noise, still_speed(self.t, _unit(b), self.speed, self.w, cfg))
        moving = np.sqrt(np.clip(self.speed ** 2 - self.noise ** 2, 0.0, None))
        # tempo-invariant normalisation by a near-peak speed (p97 is insensitive to how long the clip stands still)
        self.vref = float(np.percentile(moving, cfg.v_ref_pct))
        self.v = moving / max(self.vref, 1e-9)
        # speed levels of this clip (still / moving / a movement's peak): what is left of the noise after
        # the subtraction still fluctuates, so "still" never goes below noise_gain x the noise speed and the
        # other two keep their distance from it (cfg.v_low / v_exit / v_peak for clean input)
        noise = max(self.noise, noise_floor or 0.0)
        self.v_low = max(cfg.v_low, cfg.noise_gain * noise / max(self.vref, 1e-9))
        self.v_exit = self.v_low * cfg.v_exit / cfg.v_low
        self.v_peak = max(cfg.v_peak, self.v_exit)
        # tangential acceleration d|v|/dt = (v . a) / |v|
        acc =np.degrees(((db * ddb).sum(2) * self.w).sum(1) / wsum / np.maximum(np.radians(self.speed), 1e-9))
        self.acc = acc                                                 # deg/s^2
        self.a = acc / max(float(np.percentile(np.abs(acc), 90)), 1e-9)
        flat = (db * np.sqrt(self.w)[None, :, None]).reshape(len(self.t), -1)
        self.dir = _unit(flat)
        self.dt = np.r_[np.diff(self.t)[0], np.diff(self.t)]
        d = np.diff(self.b, axis=0)
        if cfg.arc_weighted:
            # weighted like the speed: the light bones (hands, feet) are the shortest and the noisiest, and
            # unweighted they decide where 10 / 90 % of a movement lies (B3: timing and same-progress pairs)
            step = np.degrees(np.sqrt((np.linalg.norm(d, axis=2) ** 2 * self.w).sum(1) / wsum))
        else:
            step = np.degrees(np.linalg.norm(d.reshape(len(self.t) - 1, -1), axis=1))
        # remove the jitter floor (high percentile of the per-frame step while nearly still), so that still
        # periods and small / slow movements are not stretched by accumulated noise
        still = (self.v[1:] < self.v_low) & (self.v[:-1] < self.v_low)
        floor = float(np.percentile(step[still], cfg.arc_floor_pct)) if still.any() else 0.0
        step = np.clip(step - floor, 0, None)
        self._step = step
        self.arc = np.r_[0.0, np.cumsum(step)]                         # cumulative pose-path length (deg)
        self.s = self.arc / max(self.arc[-1], 1e-9)                    # progress 0..1

    def arc_excluding(self, still):
        """pose-path length that does not grow inside the given still frames (pause / rest runs)."""
        m = ~(still[1:] & still[:-1])
        return np.r_[0.0, np.cumsum(self._step * m)]

    def __len__(self):
        return len(self.t)


def pose_dist(ba, bb, w, ca=None, cb=None, trim=0.0):
    """Weighted mean angle (deg) between corresponding bones. ba [..., K, 3], bb [..., K, 3].
    trim: fraction of the most different bones left out (robust "does most of the body do the same?")."""
    cos = np.clip((ba * bb).sum(-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    ww = np.broadcast_to(w if ca is None else w * ca * cb, ang.shape).copy()
    k = int(round(trim * ang.shape[-1]))
    if k > 0:
        idx = np.argsort(ang, axis=-1)[..., ang.shape[-1] - k:]
        np.put_along_axis(ww, idx, 0.0, axis=-1)
    return (ang * ww).sum(-1) / np.maximum(ww.sum(-1), 1e-9)
