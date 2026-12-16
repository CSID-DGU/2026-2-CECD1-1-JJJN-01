"""The methods CP-DTW is compared with (all on joint coordinates, engine code imported unchanged, the same
service setting as M: methods.cpdtw.service).

  M     CP-DTW (methods.cpdtw.run)
  D1    plain DTW over the whole clip (same features / frame cost, no drops, no anchors); checkpoints are
        paired through the path (a coach checkpoint pairs with a student checkpoint of a compatible type
        within tol seconds of where the path sends it; the rest are missing / extra), then the same
        step5 judgement rules. tol = D1's "conversion threshold", chosen on dev seeds in D1's favour.
  A     no checkpoint alignment / anchors: one Drop-DTW over the whole clip, checkpoints paired through
        the path as in D1 (dropped coach checkpoints are missing)
  O     M's checkpoints + the ground-truth frame path phi (generator check only), then the same step5 rules
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from .cpdtw import service  # noqa: F401  (sys.path set up there)
from motion_scoring.pipeline import Result, estimate_tau
from motion_scoring.step1_preprocess import Clip
from motion_scoring.step2_checkpoints import detect_events
from motion_scoring.step4_frame_align import DROPS, drop_dtw, frame_cost
from motion_scoring.step5_segments import _partners, build_units

TOLS = (0.1, 0.2, 0.3, 0.5, 0.8)      # D1 / A pairing tolerance grid (s)


def prepare(coach, student, cfg, weights):
    """the first half of motion_scoring.score(): clips with a shared noise level, tau / kappa from the coach."""
    C, S = Clip(coach, cfg, weights), Clip(student, cfg, weights)
    noise = max(C.noise, S.noise)
    if C.noise < noise:
        C = Clip(coach, cfg, weights, noise_floor=noise)
    if S.noise < noise:
        S = Clip(student, cfg, weights, noise_floor=noise)
    tau_from = "config"
    if cfg.auto_tau:
        tau, kappa = estimate_tau(C, cfg)
        if tau is not None:
            cfg, tau_from = replace(cfg, tau_deg=tau, kappa=kappa), "coach"
    return C, S, cfg, tau_from


def _compatible(a, b):
    if a.type == "rest" or b.type == "rest":
        return a.type == b.type
    return True                     # pause / reversal in any combination (event_cost type term < 1)


def pair_through_path(eC, eS, path, tol_f):
    """ops (match / missing / extra, in order) from a frame path: coach checkpoint i pairs with a compatible
    student checkpoint within tol_f frames of the student frame the path sends it to; order-preserving, as many
    pairs as possible, then the closest."""
    img = {}
    for k, i, j in path:
        if k not in DROPS:
            img.setdefault(i, []).append(j)
    pos = [float(np.median(img[e.i])) if e.i in img else None for e in eC]
    n, m = len(eC), len(eS)
    NEG = -1e9
    D = np.zeros((n + 1, m + 1)); bp = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, op = NEG, None
            if i and D[i - 1, j] > best:
                best, op = D[i - 1, j], "missing"
            if j and D[i, j - 1] > best:
                best, op = D[i, j - 1], "extra"
            if i and j and pos[i - 1] is not None and _compatible(eC[i - 1], eS[j - 1]):
                dist = abs(pos[i - 1] - eS[j - 1].i)
                if dist <= tol_f:
                    v = D[i - 1, j - 1] + 1.0 - 0.5 * dist / (tol_f + 1)
                    if v > best:
                        best, op = v, "match"
            D[i, j], bp[(i, j)] = best, op
    ops, i, j = [], n, m
    while (i, j) != (0, 0):
        op = bp[(i, j)]
        if op == "match":
            ops.append(dict(kind="match", i=i - 1, j=j - 1, cost=0.0, margin=None)); i, j = i - 1, j - 1
        elif op == "missing":
            ops.append(dict(kind="missing", i=i - 1, j=None, cost=0.0, margin=None)); i -= 1
        else:
            ops.append(dict(kind="extra", i=None, j=j - 1, cost=0.0, margin=None)); j -= 1
    return ops[::-1]


class PathMethod:
    """D1 (drops=False) / A (drops=True): one DTW over the whole clip; units for any pairing tolerance."""

    def __init__(self, coach, student, drops, exercise, over=None, weights="main"):
        cfg, weights = service(exercise, over, weights)
        C, S, cfg, tau_from = prepare(coach, student, cfg, weights)
        tau, kappa = cfg.tau_deg, cfg.kappa
        cost, d = frame_cost(C, S, cfg, tau)
        lam = kappa * tau if drops else np.inf
        self.path = drop_dtw(cost, C.dt, S.dt, lam)
        self.C, self.S, self.cfg, self.d = C, S, cfg, d
        self.eC, self.eS = detect_events(C, cfg), detect_events(S, cfg)
        self.tau_from = tau_from

    def result(self, tol_s):
        ops = pair_through_path(self.eC, self.eS, self.path, tol_s / float(np.median(self.S.dt)))
        cfg = self.cfg
        return Result(events=dict(coach=[e.as_dict() for e in self.eC], student=[e.as_dict() for e in self.eS]),
                      checkpoints=[dict(kind=o["kind"], coach=o["i"], student=o["j"], cost=0.0, margin=None) for o in ops],
                      coverage=1.0, mirrored=False,
                      params=dict(tau_deg=cfg.tau_deg, kappa=cfg.kappa, sigma=cfg.sigma, gap=cfg.gap, tau_from=self.tau_from),
                      C=self.C, S=self.S, cfg=cfg,
                      debug=dict(eC=self.eC, eS=self.eS, ops=ops, anchors=[], path=self.path, d=self.d, path_cost=0.0))


def oracle_path(phi, phi_inv, nC, nS):
    """monotone frame path from the GT correspondence: extra student frames -> drop_s, missing coach -> drop_c."""
    miss = np.isnan(phi_inv)
    steps, i = [("match", 0, 0)], 0
    for j in range(1, nS):
        if np.isnan(phi[j]):
            steps.append(("drop_s", i, j)); continue
        ti = min(max(int(round(phi[j])), i), nC - 1)
        while i < ti - 1:
            i += 1; steps.append(("drop_c" if miss[i] else "warp_c", i, j - 1))
        if ti > i:
            i += 1; steps.append(("match", i, j))
        else:
            steps.append(("warp_s", i, j))
    while i < nC - 1:
        i += 1; steps.append(("drop_c" if miss[i] else "warp_c", i, nS - 1))
    return steps


def oracle(res, phi, phi_inv):
    """O: same checkpoints / ops as res, frame path = ground truth."""
    r = copy.copy(res)
    r.debug = dict(res.debug)
    r.debug["path"] = oracle_path(phi, phi_inv, len(res.C), len(res.S))
    return r


def judged_pairs(res):
    """(coach frames, student frames) of the pairs a method compares to judge the pose: the engine compares
    each coach frame of a match unit with the student frame at the same point of the unit (step5_segments
    ._partners); F compares the path pairs themselves (its debug carries them)."""
    if "pairs" in res.debug:
        i, j, _ = res.debug["pairs"]()
        return i, j
    units, _ = build_units(res, res.cfg, private=True)
    aligned = {}
    for k, i, j in res.debug["path"]:
        if k not in DROPS:
            aligned.setdefault(i, j)
    I, J = [], []
    for u in units:
        if u["structure"] != "match" or u.get("_c") is None or u.get("_s") is None:
            continue
        i, j = _partners(res, u, aligned)
        I.append(np.asarray(i, int)); J.append(np.asarray(j, int))
    if not I:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(I), np.concatenate(J)
