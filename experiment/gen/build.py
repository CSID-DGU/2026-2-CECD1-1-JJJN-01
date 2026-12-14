"""Poses for one timeline, in numpy (port of squat_anime/exp1/build_exp1.py without Blender / rendering).

build_pose(tl) -> dict(joints_cm [N,25,3] (world, Z up), quat [N,25,4] (local pose rotations of those joints, w x y z),
                       joints_clean_cm (same without the error, only if the timeline has one), err_w, depth, p3_deg, src_frame)
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from exercises import DEFAULT, profile, source_path

from . import timeline as TL
from .skeleton import JOINTS, P, Skeleton, quat_to_mat

FOOT = ["LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"]


# ---------------------------------------------------------------- quaternion helpers (w, x, y, z)
def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def qaxis(axis, ang):
    """axis [...,3] (unit), angle [...] rad -> quaternion."""
    axis = np.asarray(axis, float); ang = np.asarray(ang, float)
    h = ang / 2
    return np.concatenate([np.cos(h)[..., None], np.sin(h)[..., None] * axis], -1)


def slerp(a, b, t):
    """shortest-path slerp like mathutils.Quaternion.slerp; a, b [...,4], t [...] or scalar."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    t = np.asarray(t, float)[..., None] * np.ones(a.shape[:-1] + (1,))
    dot = (a * b).sum(-1, keepdims=True)
    b = np.where(dot < 0, -b, b); dot = np.abs(dot)
    lin = dot > 0.9995
    th = np.arccos(np.clip(dot, -1, 1)); s = np.sin(th)
    s = np.where(lin, 1.0, s)
    wa = np.where(lin, 1 - t, np.sin((1 - t) * th) / s)
    wb = np.where(lin, t, np.sin(t * th) / s)
    q = wa * a + wb * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def mat_to_quat(R):
    """[...,3,3] rotation -> quaternion (w, x, y, z), w >= 0 branch-stable."""
    R = np.asarray(R, float)
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    q = np.zeros(R.shape[:-2] + (4,))
    c0 = tr > 0
    s = np.sqrt(np.maximum(tr + 1, 1e-12)) * 2
    q0 = np.stack([0.25 * s, (R[..., 2, 1] - R[..., 1, 2]) / s, (R[..., 0, 2] - R[..., 2, 0]) / s, (R[..., 1, 0] - R[..., 0, 1]) / s], -1)
    cands = [q0]
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        s = np.sqrt(np.maximum(1 + R[..., i, i] - R[..., j, j] - R[..., k, k], 1e-12)) * 2
        v = np.zeros(R.shape[:-2] + (4,))
        v[..., 0] = (R[..., k, j] - R[..., j, k]) / s
        v[..., 1 + i] = 0.25 * s
        v[..., 1 + j] = (R[..., j, i] + R[..., i, j]) / s
        v[..., 1 + k] = (R[..., k, i] + R[..., i, k]) / s
        cands.append(v)
    diag = np.stack([R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], -1)
    pick = np.where(c0, 0, 1 + np.argmax(diag, -1))
    for n, v in enumerate(cands):
        q = np.where((pick == n)[..., None], v, q)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rot_between(u, v):
    """minimal rotation matrix taking unit u to unit v ([...,3])."""
    u = u / np.linalg.norm(u, axis=-1, keepdims=True); v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    ax = np.cross(u, v); s = np.linalg.norm(ax, axis=-1); c = (u * v).sum(-1)
    ax = ax / np.maximum(s, 1e-12)[..., None]
    return quat_to_mat(qaxis(ax, np.arctan2(s, c)))


def rot_axis_mat(axis, ang):
    return quat_to_mat(qaxis(axis / np.linalg.norm(axis, axis=-1, keepdims=True), ang))


def continuous(Q):
    """keep the quaternion hemisphere continuous over frames ([N,B,4])."""
    Q = Q.copy()
    for j in range(1, len(Q)):
        flip = (Q[j] * Q[j - 1]).sum(-1) < 0
        Q[j, flip] *= -1
    return Q


# ---------------------------------------------------------------- source
class Source:
    def __init__(self, exercise=DEFAULT):
        path = source_path(exercise)
        ex = profile(exercise)
        self.exercise, self.first, self.last = exercise, ex["first"], ex["last"]
        z = np.load(path)
        self.sk = Skeleton.load(path)
        self.q = z["rot_quat"]; self.l = z["loc"]; self.scale = z["scale"]
        self.frames = z["frames"]                       # squat 1..112, deadlift 1..192, bench press 1..180
        names = self.sk.names
        hw = z["head_world"]
        foot_idx = [self.sk.index(n) for n in FOOT]
        self.src_foot = hw[:, foot_idx, 2].min(1)
        self.src_hip = hw[:, self.sk.index("Hips"), 2]
        self.hip_top, self.hip_bottom = self.src_hip[0], self.src_hip.min()
        # how far into the repetition a source frame is, 0 (lockout) .. 1 (bottom). The pelvis height where the
        # pelvis moves (squat, deadlift); where it does not (bench press: only the arms move), the mean distance
        # of the joints from their lockout position
        if self.hip_top - self.hip_bottom > 0.01:
            self.src_depth = (self.hip_top - self.src_hip) / (self.hip_top - self.hip_bottom)
        else:
            moved = np.linalg.norm(hw - hw[:1], axis=-1).mean(1)
            self.src_depth = moved / moved.max()
        rest = self.sk.rest
        lat = rest[self.sk.index("LeftUpLeg"), :3, 3] - rest[self.sk.index("RightUpLeg"), :3, 3]
        lat = lat / np.linalg.norm(lat)
        local_axis = lambda b: (lambda v: v / np.linalg.norm(v))(np.linalg.inv(rest[b, :3, :3]) @ lat)
        self.arm_bones = [self.sk.index(n) for n in ("LeftArm", "RightArm")]
        self.spine = [self.sk.index(n) for n in ("Spine", "Spine1", "Spine2")]
        self.axis = {b: local_axis(b) for b in self.arm_bones + self.spine}
        self.joint_idx = [self.sk.index(n) for n in JOINTS]
        self.foot_idx = foot_idx
        self.hips = self.sk.index("Hips")
        self.n_bones = len(names)
        # signs: positive flexion moves the head forward (P1); positive raise moves the hand forward (P5)
        q1, l1 = self.sample(np.array([self.first]))[:2]
        fwd = self._forward_world(q1, l1)
        self.p1_sign = self._sign(q1, l1, [self.spine[0]], "Head", fwd)
        self.p5_sign = {b: self._sign(q1, l1, [b], hand, fwd)
                        for b, hand in zip(self.arm_bones, ("LeftHand", "RightHand"))}

    def _forward_world(self, q, l):
        J = self.sk.heads_world(self.sk.fk(q, l))[0]
        lat = J[self.sk.index("LeftUpLeg")] - J[self.sk.index("RightUpLeg")]
        fwd = np.cross(np.array([0, 0, 1.0]), lat)          # toes direction (up x hip-right ... sign checked below)
        toe = J[self.sk.index("LeftToeBase")] - J[self.sk.index("LeftFoot")]
        fwd = fwd if fwd @ toe > 0 else -fwd
        return fwd / np.linalg.norm(fwd)

    def _sign(self, q, l, bones, probe, fwd):
        J0 = self.sk.heads_world(self.sk.fk(q, l))[0, self.sk.index(probe)]
        q2 = q.copy()
        for b in bones:
            q2[0, b] = qmul(q2[0, b], qaxis(self.axis[b], math.radians(10)))
        J1 = self.sk.heads_world(self.sk.fk(q2, l))[0, self.sk.index(probe)]
        return 1.0 if (J1 - J0) @ fwd > 0 else -1.0

    def sample(self, s):
        """fractional source frames s [N] -> q [N,B,4], l [N,B,3], foot [N], depth [N]."""
        s = np.clip(np.asarray(s, float), self.first, self.last)
        i = np.minimum(np.floor(s).astype(int), int(self.last) - 1)
        a = s - i
        k = i - int(self.frames[0])
        q = slerp(self.q[k], self.q[k + 1], np.repeat(a[:, None], self.n_bones, 1))
        l = (1 - a)[:, None, None] * self.l[k] + a[:, None, None] * self.l[k + 1]
        foot = (1 - a) * self.src_foot[k] + a * self.src_foot[k + 1]
        depth = np.clip((1 - a) * self.src_depth[k] + a * self.src_depth[k + 1], 0, 1)
        return q, l, foot, depth


@lru_cache(maxsize=4)
def source(exercise=DEFAULT):
    return Source(exercise)


# ---------------------------------------------------------------- build
def build_pose(tl, src: Source | None = None):
    src = src or source(tl.get("exercise", DEFAULT))
    sk = src.sk
    N = tl["n_frames"]
    st = [TL.frame_state(tl, j) for j in range(N)]
    s = np.array([x["s"] for x in st]); a0 = np.array([x["alpha"] for x in st])
    arm_deg = np.array([x["arm_deg"] for x in st]); w = np.array([x["err_w"] for x in st])
    err = tl.get("error") or {}
    et = err.get("type")
    q, l, foot, depth = src.sample(s)
    qs, ls, stand_foot, _ = src.sample(np.array([src.first]))
    a = a0 * (1 - w * (1 - err["size"])) if et == "P2" else a0

    def pose(alpha, with_err):
        Q = np.where((alpha == 1.0)[:, None, None], q, slerp(np.broadcast_to(qs, q.shape), q, np.repeat(alpha[:, None], sk.parent.size, 1)))
        L = ls + alpha[:, None, None] * (l - ls)
        for b in src.arm_bones:
            Q[:, b] = qmul(Q[:, b], qaxis(src.axis[b], np.radians(arm_deg)))
        if with_err and et == "P1":
            for b in src.spine:
                Q[:, b] = qmul(Q[:, b], qaxis(src.axis[b], src.p1_sign * np.radians(err["size"] / 3 * w)))
        if with_err and et == "P5":
            for b in src.arm_bones:
                Q[:, b] = qmul(Q[:, b], qaxis(src.axis[b], src.p5_sign[b] * np.radians(err["size"] * w)))
        if with_err and et == "A":                     # B7: both upper arms raised forward by size deg
            for b, ax in arms_forward(src).items():
                Q[:, b] = qmul(qaxis(np.broadcast_to(ax, (N, 3)), np.radians(err["size"] * w)), Q[:, b])
        return continuous(Q), L

    out = {}
    if et:
        Q0, L0 = pose(a0, False)
        out["joints_clean_cm"] = (100 * sk.joints(sk.fk(Q0, L0))).astype(np.float32)
    Q, L = pose(a, True)

    p3 = np.zeros(N)
    if et == "P3":
        p3 = err["size"] * w * depth
        Q = knees_in(sk, Q, L, p3)

    sub = tl.get("subst")
    if sub:                                            # B4: one repetition is a different movement
        t = np.arange(N) / tl["fps"]
        on = (t >= sub["window"][0]) & (t < sub["window"][1])
        if on.any():
            Qs, Ls = substitute(src, sub["kind"], depth[on] * a0[on], sub.get("deg", SUBST_DEG))
            Q, L = Q.copy(), L.copy()
            Q[on], L[on] = Qs, Ls
            Q = continuous(Q)

    # foot contact: lowest foot joint back to the source height (scaled with the depth alpha)
    ref = stand_foot[0] + a * (foot - stand_foot[0])
    M = sk.fk(Q, L)
    cur = sk.heads_world(M)[:, src.foot_idx, 2].min(1)
    to_hips_local = np.linalg.inv(sk.arm_world[:3, :3] @ sk.rest[src.hips, :3, :3])
    L = L.copy()
    L[:, src.hips] += (to_hips_local @ np.array([0, 0, 1.0]))[None] * (ref - cur)[:, None]
    M = sk.fk(Q, L)
    J = sk.heads_world(M)
    foot_err = J[:, src.foot_idx, 2].min(1) - ref
    out.update(joints_cm=(100 * J[:, src.joint_idx]).astype(np.float32),
               quat=Q[:, src.joint_idx].astype(np.float32),
               err_w=w, depth=depth, p3_deg=p3, src_frame=s, foot_err_cm=float(np.abs(foot_err).max() * 100))
    return out


SUBST = {"squat": "goodmorning", "deadlift": "kneesquat", "bench_press": "fly"}
SUBST_DEG = 70.0          # the substitute's own amplitude at the bottom of the repetition it replaces


def _frames(src, q, l):
    """(G [B,3,3], world head positions [B,3]) of one pose: G[b] = the world rotation of bone b's basis before its
    own pose rotation, so that turning bone b by angle about the world axis a is Q[b] <- R(G[b]^-1 a, angle) Q[b]"""
    sk = src.sk
    M = sk.fk(q, l)[0]
    inv_rest = np.linalg.inv(sk.rest)
    Aw = sk.arm_world[:3, :3]
    G = np.zeros((len(sk.parent), 3, 3))
    for b in range(len(sk.parent)):
        p = sk.parent[b]
        G[b] = Aw @ (sk.rest[b, :3, :3] if p < 0 else M[p, :3, :3] @ inv_rest[p, :3, :3] @ sk.rest[b, :3, :3])
    return G, sk.heads_world(M[None])[0]


@lru_cache(maxsize=4)
def _arms_forward(exercise):
    src = source(exercise)
    sk = src.sk
    q0, l0 = src.sample(np.array([src.first]))[:2]
    G, H = _frames(src, q0, l0)
    lat = H[sk.index("LeftUpLeg")] - H[sk.index("RightUpLeg")]; lat /= np.linalg.norm(lat)
    fwd = src._forward_world(q0, l0)
    out = {}
    for side in ("Left", "Right"):
        b, hand = sk.index(side + "Arm"), sk.index(side + "Hand")
        ax = np.linalg.inv(G[b]) @ lat; ax /= np.linalg.norm(ax)
        Q = q0.copy()
        Q[:, b] = qmul(qaxis(ax[None], np.radians([10.0])), Q[:, b])
        moved = sk.heads_world(sk.fk(Q, l0))[0, hand] - H[hand]
        out[b] = ax if moved @ fwd > 0 else -ax
    return out


def arms_forward(src):
    """{upper arm bone: axis in its pre-rotation frame} turning it about the body's left-right axis so that the
    hand goes forward (shoulder flexion), found at the lockout pose; it then moves with the trunk"""
    return _arms_forward(next(e for e in ("squat", "deadlift", "bench_press") if source(e) is src))


def substitute(src, kind, drive, deg=SUBST_DEG):
    """A different movement that keeps the timing of the repetition it replaces: it starts and ends in the
    lockout pose and goes as far as `drive` (the source depth of the replaced frames, 0 .. 1) times deg.
      goodmorning  (squat) legs straight, the body hinges forward at the hips
      kneesquat    (deadlift) the trunk stays upright, the knees bend: thighs forward, shanks back, feet flat
      fly          (bench press) straight arms swing out sideways about the body's long axis
    -> Q [n,B,4], L [n,B,3]"""
    sk = src.sk
    q0, l0 = src.sample(np.array([src.first]))[:2]
    G, H = _frames(src, q0, l0)
    idx = sk.index
    lat = H[idx("LeftUpLeg")] - H[idx("RightUpLeg")]; lat /= np.linalg.norm(lat)          # towards the left
    fwd = src._forward_world(q0, l0)
    up = H[idx("Neck")] - H[idx("Hips")]; up /= np.linalg.norm(up)                       # the body's long axis
    ang = np.radians(deg) * np.asarray(drive, float)

    def turn(Q, b, axis, a):
        loc = np.linalg.inv(G[b]) @ axis               # G carries the armature's scale: keep only the direction
        return qmul(qaxis(np.broadcast_to(loc / np.linalg.norm(loc), a.shape + (3,)), a), Q[:, b])

    def moves(bones_signs, probe, want):
        """+1 if turning these bones (each by sign x 10 deg about its axis) moves `probe` along `want`, else -1"""
        Q = np.repeat(q0, 1, 0).copy()
        for b, axis, sg in bones_signs:
            Q[:, b] = turn(Q, b, axis, np.array([sg * np.radians(10.0)]))
        J = sk.heads_world(sk.fk(Q, l0))[0, idx(probe)]
        return 1.0 if (J - H[idx(probe)]) @ want > 0 else -1.0

    n = len(ang)
    Q = np.repeat(q0, n, 0).copy()
    L = np.repeat(l0, n, 0).copy()
    if kind == "goodmorning":
        hips, legs = idx("Hips"), [idx("LeftUpLeg"), idx("RightUpLeg")]
        sg = moves([(hips, lat, 1.0)] + [(b, lat, -1.0) for b in legs], "Head", fwd)
        Q[:, hips] = turn(Q, hips, lat, sg * ang)
        for b in legs:                                  # the legs stay where they were
            Q[:, b] = turn(Q, b, lat, -sg * ang)
    elif kind == "kneesquat":
        for side in ("Left", "Right"):
            th, sh, ft = idx(side + "UpLeg"), idx(side + "Leg"), idx(side + "Foot")
            sg = moves([(th, lat, 1.0)], side + "Leg", fwd)
            Q[:, th] = turn(Q, th, lat, sg * ang)       # knee forward
            Q[:, sh] = turn(Q, sh, lat, -2 * sg * ang)  # shank leans back as far as the thigh leans forward
            Q[:, ft] = turn(Q, ft, lat, sg * ang)       # foot flat again
    elif kind == "fly":
        for side, out in (("Left", lat), ("Right", -lat)):
            arm = idx(side + "Arm")
            sg = moves([(arm, up, 1.0)], side + "Hand", out)
            Q[:, arm] = turn(Q, arm, up, sg * ang)
    else:
        raise ValueError(kind)
    return continuous(Q), L


def knees_in(sk, Q, L, th_deg):
    """P3 (pose-space edit, as exp1): per side, rotate the thigh about the hip so the knee moves th towards the
    midline, re-aim the shank at the original ankle, keep the foot's armature-space orientation."""
    Q = Q.copy()
    M = sk.fk(Q, L)
    up = np.linalg.inv(sk.arm_world[:3, :3]) @ np.array([0, 0, 1.0]); up /= np.linalg.norm(up)
    idx = lambda n: sk.index(n)
    lat_p = M[:, idx("LeftUpLeg"), :3, 3] - M[:, idx("RightUpLeg"), :3, 3]
    lat_h = lat_p - (lat_p @ up)[:, None] * up
    lat_h /= np.linalg.norm(lat_h, axis=-1, keepdims=True)
    on = th_deg > 1e-6
    inv_rest = np.linalg.inv(sk.rest)

    def basis_quat(Mp, p, b, Mb):
        rel = Mp @ (inv_rest[p] @ sk.rest[b])
        return mat_to_quat((np.linalg.inv(rel) @ Mb)[:, :3, :3])

    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        u, k, f = idx(side + "UpLeg"), idx(side + "Leg"), idx(side + "Foot")
        H, K, A = M[:, u, :3, 3], M[:, k, :3, 3], M[:, f, :3, 3]
        medial = sgn * lat_h
        thigh = (K - H) / np.linalg.norm(K - H, axis=-1, keepdims=True)
        axis = np.cross(thigh, medial)
        ok = on & (np.linalg.norm(axis, axis=-1) > 1e-6)
        R = rot_axis_mat(np.where(ok[:, None], axis, [1.0, 0, 0]), np.radians(np.where(ok, th_deg, 0.0)))
        Mu = M[:, u].copy(); Mu[:, :3, :3] = R @ M[:, u, :3, :3]
        K2 = H + np.einsum("nij,nj->ni", R, K - H)
        A2 = H + np.einsum("nij,nj->ni", R, A - H)
        R2 = rot_between(A2 - K2, A - K2)
        Mk = M[:, k].copy()
        Mk[:, :3, :3] = R2 @ R @ M[:, k, :3, :3]
        Mk[:, :3, 3] = K2
        A3 = K2 + np.einsum("nij,nj->ni", R2, A2 - K2)
        Mf = M[:, f].copy(); Mf[:, :3, 3] = A3          # foot keeps its armature-space orientation
        Mp = M[:, sk.parent[u]]
        qu = basis_quat(Mp, sk.parent[u], u, Mu)
        qk = basis_quat(Mu, u, k, Mk)
        qf = basis_quat(Mk, k, f, Mf)
        for b, qq in ((u, qu), (k, qk), (f, qf)):
            Q[ok, b] = qq[ok]
    return continuous(Q)
