"""F: the prior-art way of comparing two movements (feedback.md B1, step 1 of the method ladder).

One DTW over the whole clip (no drops: every frame has a partner, as plain DTW gives), and every frame pair on
that path is compared as it is. There are no student checkpoints and no missing / extra: whatever the student
does more often is absorbed by some coach frames and compared with them.

Units: the coach clip is cut at its own checkpoints (the coach clip is prepared in advance in the service, so
using its checkpoints costs nothing and gives the same unit boundaries as the other methods). A unit is a coach
movement (from one checkpoint to the next) or a coach pause, plus the two stillness stretches at the clip edges;
its student side is every student frame the path pairs with its coach frames.

  timing  the engine's own rule (step5_segments._timing) on those units: duration ratio / global tempo
  pose    the engine's rule, but over the path pairs instead of "the same point of the unit": the pose distance
          of consecutive path pairs stays above tau for min_label_frac of the unit's coach time (at least
          min_label_floor_s); how long a run of pairs lasts is the longer of its coach and student time
  bones   per bone, the largest angle that lasts min_label_floor_s along the path pairs
The engine settings (features, frame cost, auto tau from the coach) are the service's (methods.cpdtw.service).
"""
from __future__ import annotations

import numpy as np

from .cpdtw import service
from .variants import prepare
from motion_scoring.pipeline import Result
from motion_scoring.step2_checkpoints import detect_events
from motion_scoring.step4_frame_align import drop_dtw, frame_cost
from motion_scoring.step5_segments import PRIVATE, _span, _timing


class FullFrame:
    def __init__(self, coach, student, exercise, over=None, weights="main", plain=None):
        """plain: a methods.variants.PathMethod without drops (D1) of the same pair, whose path is this one"""
        if plain is not None:
            C, S, cfg, d, path, tau_from = plain.C, plain.S, plain.cfg, plain.d, plain.path, plain.tau_from
        else:
            cfg, w = service(exercise, over, weights)
            C, S, cfg, tau_from = prepare(coach, student, cfg, w)
            cost, d = frame_cost(C, S, cfg, cfg.tau_deg)
            path = drop_dtw(cost, C.dt, S.dt, np.inf)                # plain DTW: no drops
        self.path = path
        self.C, self.S, self.cfg, self.d, self.tau_from = C, S, cfg, d, tau_from
        self.eC, self.eS = detect_events(C, cfg), detect_events(S, cfg)
        self.ii = np.array([i for _, i, _ in self.path])
        self.jj = np.array([j for _, _, j in self.path])

    # ------------------------------------------------------------ units
    def _student_span(self, c0, c1):
        m = (self.ii >= c0) & (self.ii <= c1)
        return int(self.jj[m].min()), int(self.jj[m].max())

    def _units(self):
        C, S, ev = self.C, self.S, self.eC
        n = len(C)
        out = []

        def add(c0, c1, kind):
            if c1 < c0:
                return
            s0, s1 = self._student_span(c0, c1)
            u = dict(structure="match", coach_t=_span(C, c0, c1), student_t=_span(S, s0, s1), _c=(c0, c1), _s=(s0, s1))
            if kind == "move":
                u.update(_wc=(c0, c1), _ws=(s0, s1))
            elif kind == "edge":
                u["_untimed"] = True                    # the stillness before / after the clip's movement
            out.append(u)
        if not ev:
            add(0, n - 1, "move")
            return out
        first, last = ev[0], ev[-1]
        add(0, first.i1 if first.type == "rest" else first.i0, "edge")
        for k, e in enumerate(ev):
            if e.type == "pause":
                add(e.i0, e.i1, "hold")
            if k + 1 < len(ev):
                a, b = e, ev[k + 1]
                add(a.i1, b.i0, "move")
        add(last.i0 if last.type == "rest" else last.i1, n - 1, "edge")
        return out

    def _pose(self, units):
        C, S, cfg, d = self.C, self.S, self.cfg, self.d
        tau, dt = cfg.tau_deg, float(np.median(C.dt))
        n_floor = int(np.ceil(cfg.min_label_floor_s / dt - 1e-9))
        for u in units:
            u["pose"] = None
            (c0, c1) = u["_c"]
            m = (self.ii >= c0) & (self.ii <= c1)
            i, j = self.ii[m], self.jj[m]
            if len(i) == 0:
                continue
            ang = np.degrees(np.arccos(np.clip((C.b[i] * S.b[j]).sum(-1), -1, 1)))     # [pairs, bones]
            k = max(1, min(n_floor, len(i)))
            deg = np.stack([ang[q:len(ang) - k + 1 + q] for q in range(k)], -1).min(-1).max(0)
            u["bones"] = [dict(bone=name, student_bone=name, deg=round(float(deg[b]), 1)) for b, name in enumerate(C.names)]
            unit_s = float(C.t[c1] - C.t[c0])
            need = max(cfg.min_label_frac * unit_s, cfg.min_label_floor_s)
            dm = d[i, j]
            over = dm > tau
            best, start = 0.0, None
            for q in range(len(over) + 1):
                if q < len(over) and over[q]:
                    start = q if start is None else start
                    continue
                if start is not None:
                    a, b = start, q - 1
                    run = max(C.t[i[b]] - C.t[i[a]], S.t[j[b]] - S.t[j[a]]) + dt
                    best = max(best, float(run))
                    start = None
            if best >= need - 1e-9:
                u["pose"] = dict(worst=[dict(bone=C.names[b], diff_deg=round(float(deg[b]), 1)) for b in np.argsort(-deg)[:2]],
                                 mean_diff_deg=round(float(dm[over].mean()), 1))

    def result(self):
        cfg = self.cfg
        ff = self

        class R(Result):
            def units(self, cfg=None, private=False):
                us = ff._units()
                tempo = _timing(us, self, ff.cfg)
                ff._pose(us)
                if not private:
                    for u in us:
                        for k in PRIVATE:
                            u.pop(k, None)
                return us, tempo

        return R(events=dict(coach=[e.as_dict() for e in self.eC], student=[e.as_dict() for e in self.eS]),
                 checkpoints=[], coverage=1.0, mirrored=False,
                 params=dict(tau_deg=cfg.tau_deg, kappa=cfg.kappa, sigma=cfg.sigma, gap=cfg.gap, tau_from=self.tau_from),
                 C=self.C, S=self.S, cfg=cfg,
                 debug=dict(eC=self.eC, eS=[], ops=[], anchors=[], path=self.path, d=self.d, path_cost=0.0,
                            pairs=lambda: (self.ii.copy(), self.jj.copy(), self._match_mask())))

    def _match_mask(self):
        return np.ones(len(self.ii), bool)               # every pair is compared
