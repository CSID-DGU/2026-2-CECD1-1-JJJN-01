"""[5] Segments + labels. Non-overlapping segments on the student timeline (the scoring output handed to the LLM).

The matched checkpoints, between the two clip edges, cut both clips into units:
  hold units   the stillness at a matched checkpoint (coach pause <-> student pause)
  move units   the movement from one matched checkpoint (or the clip start) to the next (or the clip end)
Each unit carries exactly one structure label
  match         both sides do it                    -> timing (slow / fast, ratio), pose and bones attached
  substitution  same place, different action
  missing       coach only (incl. a coach hold the student does not make) -> student_t is where it belongs
  extra         student only
and its times on both videos. Nothing else (no phase, no sentences): the LLM gets the video and these facts.

Where one clip alone goes on having checkpoints (it repeats the movement more often), what it adds is cut
out as whole repetitions: loops from the pose the clip rests in back to it (_shared_before).

A unit that reaches a clip edge which is not a matched rest carries edge = "start" | "end" | "both", and
cut = the clips that are already / still moving there: its movement is not complete in the video, so it
gets a pose label but no timing.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .step1_preprocess import pose_dist
from .step4_frame_align import DROPS

PRIVATE = ("_c", "_s", "_wc", "_ws", "_tc", "_ts", "_short", "_untimed", "_mid", "_both")   # working keys, not in the output


def motion_summary(clip, t0, t1, ref_t=None, top=4):
    """Bones that move most between t0 and t1 (from the pose at ref_t): [{bone, deg, dir}],
    dir = up | down | forward | backward (largest change of the bone direction)."""
    m = (clip.t >= t0) & (clip.t <= t1)
    if m.sum() < 2:
        return []
    b = clip.b[m]
    start = clip.b[int(np.argmin(np.abs(clip.t - (t0 if ref_t is None else ref_t))))]
    ang = np.degrees(np.arccos(np.clip((b * start).sum(-1), -1, 1)))
    peak = ang.max(0)
    out = []
    for k in np.argsort(-peak)[:top]:
        i = int(np.argmax(ang[:, k]))
        dy, dz = b[i, k, 1] - start[k, 1], b[i, k, 2] - start[k, 2]
        d = ("up" if dy > 0 else "down") if abs(dy) >= abs(dz) else ("forward" if dz > 0 else "backward")
        out.append(dict(bone=clip.names[k], deg=round(float(peak[k]), 1), dir=d))
    return out


def _span(X, a, b):
    return [round(float(X.t[a]), 3), round(float(X.t[b]), 3)]


def build_units(res, cfg, private=False):
    """-> (units, global tempo). private: keep the working keys (the frame ranges _c / _s, ...), for playback."""
    units = _merge(_structure(res, cfg), res)
    tempo = _timing(units, res, cfg)
    _pose(units, res, cfg)
    for u in units:                                    # what moves in structural units (data, not sentences)
        if u["structure"] in ("substitution", "missing") and u["_c"]:
            u["coach_motion"] = motion_summary(res.C, *u["coach_t"], ref_t=u["coach_t"][0])
        if u["structure"] in ("substitution", "extra") and u["_s"]:
            u["student_motion"] = motion_summary(res.S, *u["student_t"], ref_t=u["student_t"][0])
    if not private:
        for u in units:
            for k in PRIVATE:
                u.pop(k, None)
    return units, tempo


# ---------------------------------------------------------------- structure
def _at(events, k):
    """Checkpoint k of one clip as a node side. w = the frame that bounds a timing window there: the
    checkpoint itself, or the clip edge for a rest at it (a slow onset hidden below the speed threshold
    is then still inside the window)."""
    e = events[k]
    w = e.i0 if e.type == "rest" and k == 0 else e.i1 if e.type == "rest" and k == len(events) - 1 else e.i
    return SimpleNamespace(k=k, type=e.type, i0=e.i0, i=e.i, i1=e.i1, t=e.t, w=w, pose=e.pose)


def _clip_edge(X, events, start, taken):
    """Where the movement of clip X begins (start) / ends, as a node side, and whether the clip rests there.
    It is the end of the rest at that edge, or the first / last frame if the clip is already / still moving
    (cut). taken: that rest is itself the first / last matched checkpoint, so nothing lies beyond it."""
    n = len(X)
    k = 0 if start else len(events) - 1
    rests = bool(events) and events[k].type == "rest" and (events[k].i0 == 0 if start else events[k].i1 == n - 1)
    f = 0 if start else n - 1
    if rests and not taken:
        f = events[k].i1 if start else events[k].i0
    return SimpleNamespace(k=None, type="edge", i0=f, i=f, i1=f, t=float(X.t[f]), w=0 if start else n - 1,
                           pose=X.b[f]), rests


def _nodes(res):
    """The matched checkpoints in order, between the clip start and the clip end (always there)."""
    C, S, D = res.C, res.S, res.debug
    eC, eS, ops = D["eC"], D["eS"], D["ops"]
    real = [SimpleNamespace(n=n, c=_at(eC, o["i"]), s=_at(eS, o["j"]), edge=None, cut=[])
            for n, o in enumerate(ops) if o["kind"] == "match"]

    def edge(start):
        m = real[0 if start else -1] if real else None
        last = lambda ev: 0 if start else len(ev) - 1
        c, c_rests = _clip_edge(C, eC, start, m is not None and m.c.k == last(eC))
        s, s_rests = _clip_edge(S, eS, start, m is not None and m.s.k == last(eS))
        cut = [name for name, rests in (("coach", c_rests), ("student", s_rests)) if not rests]
        return SimpleNamespace(n=-1 if start else len(ops), c=c, s=s, edge="start" if start else "end", cut=cut)
    return [edge(True)] + real + [edge(False)]


def _gap_ops(D, a, b):
    """The unmatched checkpoints between nodes a and b, without the rests: stillness at a clip edge is
    not an action (a rest that is not matched leaves its side of the op empty)."""
    eC, eS = D["eC"], D["eS"]
    out = []
    for o in D["ops"][a.n + 1:b.n]:
        i = o["i"] if o["i"] is not None and eC[o["i"]].type != "rest" else None
        j = o["j"] if o["j"] is not None and eS[o["j"]].type != "rest" else None
        if i is not None or j is not None:
            out.append(dict(kind="substitution" if None not in (i, j) else "missing" if j is None else "extra",
                            i=i, j=j))
    return out


def _moves(X, f0, f1):
    """A real movement happens in frames f0 .. f1."""
    return f1 > f0 and float(X.v[f0:f1 + 1].max()) >= X.v_peak


def _hold(C, S, a):
    """The stillness at a matched checkpoint (clip-boundary rests are not judged)."""
    ec, es = a.c, a.s
    if "rest" in (ec.type, es.type):
        return []
    if ec.type == "pause" and es.type == "pause":
        # both stop: timed in _timing, unless one stop is much shorter than the other (then missing / extra)
        return [dict(structure="match", coach_t=_span(C, ec.i0, ec.i1), student_t=_span(S, es.i0, es.i1),
                     _c=(ec.i0, ec.i1), _s=(es.i0, es.i1), _both=round(float(es.t), 3))]
    if ec.type == "pause":
        # the student only slows down here (shorter than pause_min_s): re-judged by the duration ratio
        # once the global tempo is known (short holds in _timing)
        return [dict(structure="missing", coach_t=_span(C, ec.i0, ec.i1), student_t=[round(es.t, 3)] * 2,
                     _c=(ec.i0, ec.i1), _s=None, _short=dict(c=(ec.i0, ec.i1), s=(es.i0, es.i1)))]
    if es.type == "pause":
        # the coach only slows down here: the mirror case, re-judged in _timing the same way
        return [dict(structure="extra", coach_t=None, student_t=_span(S, es.i0, es.i1),
                     _c=None, _s=(es.i0, es.i1), _short=dict(c=(ec.i0, ec.i1), s=(es.i0, es.i1)))]
    return []


def _shared(C, S, c, s, wc, ws, at_edge):
    """The unit of a stretch without unmatched checkpoints (coach frames c, student frames s; wc / ws the
    timing windows): a movement both sides make. Next to a clip edge only what really moves counts, and
    one side may have nothing there (its clip starts later / ends earlier)."""
    if at_edge:
        moves_c, moves_s = _moves(C, *c), _moves(S, *s)
        if not moves_c and not moves_s:
            return []
        if not moves_s:
            return [dict(structure="missing", coach_t=_span(C, *c), student_t=_span(S, s[0], s[0]), _c=c, _s=None)]
        if not moves_c:
            return [dict(structure="extra", coach_t=None, student_t=_span(S, *s), _c=None, _s=s)]
    return [dict(structure="match", coach_t=_span(C, *c), student_t=_span(S, *s), _c=c, _s=s, _wc=wc, _ws=ws)]


def _home(events):
    """The pose a clip rests in: that of its rest at the start, else at the end (None: it never rests)."""
    for e in events[:1] + events[-1:]:
        if e.type == "rest":
            return e.pose
    return None


def _extend(u, C, S, to_c, to_s):
    """Unit u also owns the way on to frame to_c of the coach / to_s of the student (the sides it has)."""
    if u["_c"] is not None:
        u["_c"] = (u["_c"][0], to_c); u["coach_t"] = _span(C, *u["_c"])
    if u["_s"] is not None:
        u["_s"] = (u["_s"][0], to_s); u["student_t"] = _span(S, *u["_s"])


def _shared_before(D, cfg, a, b, gap, w):
    """Where one clip alone has unmatched checkpoints from the last place both clips are at (the start of the
    stretch, or its last substitution) to the end of the stretch, they cut its part into movements, and the
    other clip's single movement there is the same as one of them. -> the index in `gap` of the checkpoint
    that movement ends at (None: it is the last movement, the one after all of them).

    The movements before and after the shared one are added blocks, and an added block is a loop from the
    pose the clip rests in back to it (a whole repetition): it cannot start at a turning point. Repetitions
    look alike, so the choice is made by where a block starts and ends, with poses of the one clip only, and
    not by how well a movement fits the other clip's. Nothing fits that reading -> the last movement."""
    k0 = max((k + 1 for k, o in enumerate(gap) if o["kind"] == "substitution"), default=0)   # behind the last one
    sides = {(o["i"] is None, o["j"] is None) for o in gap[k0:]}
    if sides == {(True, False)}:
        ev, key, x0, x1 = D["eS"], "j", a.s, b.s
    elif sides == {(False, True)}:
        ev, key, x0, x1 = D["eC"], "i", a.c, b.c
    else:
        return None
    home = _home(ev)
    if home is None:
        return None
    poses = [ev[gap[k0 - 1][key]].pose if k0 else x0.pose] + [ev[o[key]].pose for o in gap[k0:]] + [x1.pose]
    n = len(poses) - 1
    size = max(pose_dist(poses[k], poses[k + 1], w) for k in range(n))             # one movement of this clip
    at_home = [pose_dist(p, home, w) < cfg.same_place * size for p in poses]
    fits = [p for p in range(1, n + 1) if (p == 1 or (at_home[0] and at_home[p - 1]))
            and (p == n or (at_home[p] and at_home[n]))]
    return k0 + fits[-1] - 1 if fits and fits[-1] < n else None


def _inner_stops(D, cfg, gap):
    """The unmatched checkpoints of a stretch are all stops of one clip in the middle of a movement that goes
    on the same way after them (a hesitation: the directions in and out agree, cos >= carry_cos)
    -> ("j" for the student's / "i" for the coach's, their events); else None."""
    if not gap or not cfg.inner_stops:
        return None
    sides = {(o["i"] is None, o["j"] is None) for o in gap}
    key = "j" if sides == {(True, False)} else "i" if sides == {(False, True)} else None
    if key is None:
        return None
    ev = [(D["eS"] if key == "j" else D["eC"])[o[key]] for o in gap]
    if all(e.type == "pause" and float(e.vin @ e.vout) >= cfg.carry_cos for e in ev):
        return key, ev
    return None


def _hesitations(res, key, ev, c, s, wc, ws):
    """The units of a movement both clips make while one of them stops in the middle of it (frames c / s,
    timing windows wc / ws). The stops alone are extra (the student's) / missing (the coach's); the movement
    is cut at each stop, and the other clip's at the same share of its pose path (the path stands still in
    a stop, so where a stop is on it is well defined). Without this the whole way from the last shared
    checkpoint to the stop became the extra unit, and the rest of the movement was compared with the other
    clip's whole one (too fast, and in other poses)."""
    C, S = res.C, res.S
    stu = key == "j"
    X, Y = (S, C) if stu else (C, S)                    # X stops, Y does not
    (x0, x1), (y0, y1) = (s, c) if stu else (c, s)
    (wx0, wx1), (wy0, wy1) = (ws, wc) if stu else (wc, ws)
    ax = max(float(X.arc[x1] - X.arc[x0]), 1e-9)
    arc_y = Y.arc[y0:y1 + 1] - Y.arc[y0] + np.arange(y1 - y0 + 1) * 1e-9

    def match(fx, fy, wfx, wfy):
        cc, ss, wcc, wss = (fy, fx, wfy, wfx) if stu else (fx, fy, wfx, wfy)
        return dict(structure="match", coach_t=_span(C, *cc), student_t=_span(S, *ss), _c=cc, _s=ss, _wc=wcc, _ws=wss)
    units, px, py, pwx, pwy = [], x0, y0, wx0, wy0
    for e in ev:
        q = float(X.arc[e.i0] - X.arc[x0]) / ax
        ym = y0 + int(np.clip(np.searchsorted(arc_y, q * arc_y[-1]), 0, y1 - y0))
        units.append(match((px, e.i0), (py, ym), (pwx, e.i0), (pwy, ym)))
        if stu:
            units.append(dict(structure="extra", coach_t=None, student_t=_span(S, e.i0, e.i1), _c=None, _s=(e.i0, e.i1)))
        else:
            units.append(dict(structure="missing", coach_t=_span(C, e.i0, e.i1), student_t=_span(S, ym, ym),
                              _c=(e.i0, e.i1), _s=None))
        px, py, pwx, pwy = e.i1, ym, e.i1, ym
    units.append(match((px, x1), (py, y1), (pwx, wx1), (pwy, wy1)))
    return units


def _stretch(res, cfg, a, b):
    """The units between two consecutive nodes: one shared movement, or cut at every unmatched checkpoint
    in between (substitution / missing / extra)."""
    C, S, D = res.C, res.S, res.debug
    eC, eS = D["eC"], D["eS"]
    w = np.ones(len(C.names))
    c0, c1, s0, s1 = a.c.i1, b.c.i0, a.s.i1, b.s.i0
    gap = _gap_ops(D, a, b)
    at_edge = a.edge or b.edge
    inner = None if at_edge else _inner_stops(D, cfg, gap)
    if inner is not None:
        return _hesitations(res, *inner, (c0, c1), (s0, s1), (a.c.w, b.c.w), (a.s.w, b.s.w))
    if not gap:
        units = _shared(C, S, (c0, c1), (s0, s1), (a.c.w, b.c.w), (a.s.w, b.s.w), at_edge)
    else:
        units = []
        cur_c, cur_s = c0, s0

        def last(ops):
            """the last unmatched checkpoint of each side among these"""
            return tuple(max((o[key] for o in ops if o[key] is not None), default=None) for key in "ij")
        last_c, last_s = last(gap)

        def end_of(events, k, last, cap):
            """a unit ends with the stillness / dip of its checkpoint. A reversal followed by another
            unmatched checkpoint also owns the way to it (the bottom of an extra repetition: down and up
            again); what follows the last unmatched checkpoint is decided below."""
            if events[k].type == "reversal" and k != last:
                return min(events[k + 1].i0, cap)
            return min(events[k].i1, cap)
        first = _shared_before(D, cfg, a, b, gap, w)   # the movement both make comes before gap[first]
        head = last(gap[:first or 0])                  # what is before it ends with its own last checkpoints
        for n, o in enumerate(gap):
            lc, ls = head if n < (first or 0) else (last_c, last_s)
            if n == first:                             # the shared movement: up to this checkpoint
                to_c = c1 if o["i"] is None else eC[o["i"]].i0
                to_s = s1 if o["j"] is None else eS[o["j"]].i0
                if n and gap[n - 1]["kind"] == "substitution":
                    _extend(units[-1], C, S, to_c, to_s)                  # the way out of a substitution is part of it
                else:
                    units += _shared(C, S, (cur_c, to_c), (cur_s, to_s),
                                     (a.c.w if cur_c == c0 else cur_c, b.c.w if to_c == c1 else to_c),
                                     (a.s.w if cur_s == s0 else cur_s, b.s.w if to_s == s1 else to_s), at_edge)
                cur_c, cur_s = to_c, to_s
            end_c = end_of(eC, o["i"], lc, c1) if o["i"] is not None else cur_c
            end_s = end_of(eS, o["j"], ls, s1) if o["j"] is not None else cur_s
            units.append(dict(structure=o["kind"],
                              coach_t=_span(C, cur_c, end_c) if o["i"] is not None else None,
                              student_t=_span(S, cur_s, end_s) if o["j"] is not None else _span(S, cur_s, cur_s),
                              _c=(cur_c, end_c) if o["i"] is not None else None,
                              _s=(cur_s, end_s) if o["j"] is not None else None,
                              _mid=(eC[o["i"]].i, eS[o["j"]].i) if o["kind"] == "substitution" else None))
            cur_c, cur_s = end_c, end_s

        def returns(last, base, nxt):
            """what follows the last unmatched checkpoint ends back at the place of node a -> it belongs
            to the unmatched action (e.g. lowering the arms after a missing raise). Not if that checkpoint
            is itself back at node a (a whole extra repetition): then a new, shared movement follows."""
            return pose_dist(nxt, base, w) < cfg.same_place * pose_dist(nxt, last, w)
        u = units[-1]
        back_c = last_c is not None and returns(eC[last_c].pose, a.c.pose, b.c.pose)
        back_s = last_s is not None and returns(eS[last_s].pose, a.s.pose, b.s.pose)
        if first is not None or back_c or back_s or u["structure"] == "substitution":
            _extend(u, C, S, c1, s1)
        else:                                          # what is left is a shared movement
            units += _shared(C, S, (cur_c, c1), (cur_s, s1), (cur_c, b.c.w), (cur_s, b.s.w), at_edge)
    if at_edge:
        cut = sorted(set(a.cut) | set(b.cut))
        for u in units:
            u["edge"] = "both" if a.edge and b.edge else at_edge
            if cut:
                u["cut"], u["_untimed"] = cut, True    # the movement is not complete in the video
    return units


def _structure(res, cfg):
    nodes = _nodes(res)
    units = []
    for m, a in enumerate(nodes):
        if a.edge is None:
            units += _hold(res.C, res.S, a)
        if m + 1 < len(nodes):
            units += _stretch(res, cfg, a, nodes[m + 1])
    return units


def _merge(units, res):
    """Consecutive structural units of the same kind are one (e.g. two missing checkpoints in a row)."""
    merged = []
    for u in units:
        p = merged[-1] if merged else None
        if p is not None and u["structure"] == p["structure"] and u["structure"] in ("missing", "extra"):
            for key, kk, X in (("_c", "coach_t", res.C), ("_s", "student_t", res.S)):
                if p[key] is not None and u[key] is not None:
                    p[key] = (p[key][0], u[key][1]); p[kk] = _span(X, *p[key])
            continue
        merged.append(u)
    return merged


# ---------------------------------------------------------------- labels
def _timing(units, res, cfg):
    """timing on match units: duration ratio relative to the global tempo (median over the match units,
    1.0 if there are fewer than tempo_min_units of them) -> the global tempo."""
    C, S = res.C, res.S

    def dur(X, ab, win=None):
        """hold: run length. movement: time between 10 % and 90 % of its own pose-path length (robust to
        noise and to where the speed threshold cuts a slow onset)."""
        if win is None:
            return float(X.t[ab[1]] - X.t[ab[0]])
        f0, f1 = win
        arc = X.arc[f0:f1 + 1] - X.arc[f0]
        if f1 - f0 < 3 or arc[-1] <= 1e-6:
            return float(X.t[ab[1]] - X.t[ab[0]])
        arc = arc + np.arange(len(arc)) * 1e-9
        t10, t90 = (float(np.interp(q * arc[-1], arc, X.t[f0:f1 + 1])) for q in (0.1, 0.9))
        return (t90 - t10) / 0.8
    for u in units:
        if u["structure"] == "match" and u["_c"] is not None and not u.get("_untimed"):
            u["_tc"] = dur(C, u["_c"], u.get("_wc"))
            u["_ts"] = dur(S, u["_s"], u.get("_ws"))
    ratios = [u["_ts"] / u["_tc"] for u in units if "_tc" in u and u["_tc"] > 0.15]
    # a few units do not define a tempo (the median of two or three ratios is one of the units itself,
    # and the others would carry the labels): their durations are then compared with the coach's as they are
    r_global = float(np.median(ratios)) if len(ratios) >= cfg.tempo_min_units else 1.0
    if not r_global > 0:                               # the student side of most units has no length (no tempo)
        r_global = 1.0
    # short holds: a coach pause the student does only briefly is judged by the duration ratio
    #   student slow-down / (coach pause x global tempo), not present / absent at pause_min_s:
    #   >= hold_missing_ratio -> a held pause (timed below like any match: ok, or fast = shorter);
    #   below -> stays missing. Both keep hold = {coach_s, student_s, ratio}.
    # The same the other way round: a student pause where the coach only slows down briefly is an extra hold
    # only if the coach's slow-down x global tempo is below hold_missing_ratio x the student's pause; otherwise
    # both stop there and the student's stop is timed like any match (ok, or slow = longer). Whether a stop
    # of about pause_min_s counts as a pause in one clip and not in the other is then no longer a verdict.
    # For the extra hold the coach's slow-down is stretched by the slower of the global tempo and the local one
    # (the movements just before and after the stop): a repetition done slowly as a whole turns slowly at its
    # bottom too, and the speed threshold makes that turn a pause sooner than the slow-down alone would.
    moves = sorted((u["_s"], u["_ts"] / u["_tc"]) for u in units if "_tc" in u and u["_tc"] > 0.15 and "_wc" in u)

    def local(s):
        before = [r for (a, b), r in moves if b <= s[0]]
        after = [r for (a, b), r in moves if a >= s[1]]
        near = before[-1:] + after[:1]
        return float(np.median(near)) if near else r_global
    for u in units:
        sh = u.get("_short")
        if sh is None or u["structure"] not in ("missing", "extra"):
            continue
        tc = float(C.t[sh["c"][1]] - C.t[sh["c"][0]])
        ts = float(S.t[sh["s"][1]] - S.t[sh["s"][0]])
        if u["structure"] == "missing":
            if u["_c"] != sh["c"]:
                continue                                # merged into a larger missing stretch: leave it
            rel = ts / (tc * r_global) if tc > 0 else 0.0
            u["hold"] = dict(coach_s=round(tc, 2), student_s=round(ts, 2), ratio=round(rel, 2))
            if rel >= cfg.hold_missing_ratio:
                u.update(structure="match", student_t=_span(S, *sh["s"]), _s=sh["s"], _tc=tc, _ts=ts)
        else:
            if u["_s"] != sh["s"]:
                continue                                # merged into a larger extra stretch: leave it
            r_hold = max(r_global, local(sh["s"])) if cfg.hold_local_tempo else r_global
            rel = ts / (tc * r_hold) if tc > 0 else float("inf")
            u["hold"] = dict(coach_s=round(tc, 2), student_s=round(ts, 2), ratio=round(min(rel, 99.0), 2))
            if tc > 0 and tc * r_hold >= cfg.hold_missing_ratio * ts:
                u.update(structure="match", coach_t=_span(C, *sh["c"]), _c=sh["c"], _tc=tc, _ts=ts)
    # Both stop, but one far more briefly: the same ratios as above, so that a stop of about pause_min_s is
    # judged the same whether it counted as a pause or not (a deadlift's rest on the floor of 0.3 s against
    # 0.4 s: missing / match before, fast after). Missing if student stop < hold_missing_ratio x coach stop x
    # global tempo; extra if coach stop x (the slower of global and local tempo) < hold_missing_ratio x
    # student stop.
    for u in units:
        if u.get("_both") is None or u["structure"] != "match" or not cfg.hold_pause_ratio:
            continue
        tc, ts = u["_tc"], u["_ts"]
        r_hold = max(r_global, local(u["_s"])) if cfg.hold_local_tempo else r_global
        if ts < cfg.hold_missing_ratio * tc * r_global:
            u.update(structure="missing", student_t=[u["_both"]] * 2, _s=None,
                     hold=dict(coach_s=round(tc, 2), student_s=round(ts, 2), ratio=round(ts / (tc * r_global), 2)))
        elif tc * r_hold < cfg.hold_missing_ratio * ts:
            u.update(structure="extra", coach_t=None, _c=None,
                     hold=dict(coach_s=round(tc, 2), student_s=round(ts, 2), ratio=round(ts / (tc * r_hold), 2)))
        else:
            continue
        del u["_tc"], u["_ts"]
    lo, hi = cfg.rate_ok
    for u in units:
        u["timing"] = None
        if u["structure"] != "match" or "_tc" not in u:
            continue
        tc, ts = u["_tc"], u["_ts"]
        if min(tc, ts) <= 0.05:
            continue                                    # nothing to time on one side
        rel = ts / tc / r_global
        if abs(ts - tc * r_global) >= cfg.dwell_tol_s and (rel > hi or rel < lo):
            u["timing"] = dict(label="slow" if rel > hi else "fast", ratio=round(rel, 2),
                               coach_s=round(tc, 2), student_s=round(ts, 2))
    return r_global


def _same_progress(C, S, c, s):
    """Frame pairs of one unit (coach frames c0 .. c1, student frames s0 .. s1) -> (coach frames, student
    frames): each coach frame with the student frame that is as far through the unit, as a share of the
    unit's own pose-path length (of its frames where nothing moves: the tiny ramp)."""
    def progress(X, a, b):
        arc = X.arc[a:b + 1] - X.arc[a] + np.arange(b - a + 1) * 1e-9
        return arc / arc[-1] if b > a else np.zeros(1)
    j = np.interp(progress(C, *c), progress(S, *s), np.arange(s[0], s[1] + 1))
    return np.arange(c[0], c[1] + 1), np.rint(j).astype(int)


def _partners(res, u, aligned):
    """The student frame each coach frame of a match unit is compared with -> (coach frames, student frames).
      a movement  the frame that is as far through the unit (_same_progress)
      a hold      nothing has a place in a hold (what little moves does not move alike in the two clips):
                  the frame of the student's hold that looks most like the coach frame (pose distance)
      a cut unit  its movement is not complete in one of the videos, so there is no share to go by: the
                  partner in the frame alignment (`aligned`; coach frames without one are left out)"""
    (c0, c1), (s0, s1) = u["_c"], u["_s"]
    if u.get("cut"):
        i = np.array([f for f in range(c0, c1 + 1) if f in aligned], int)
        return i, np.array([aligned[f] for f in i], int)
    if "_wc" not in u:                                 # a hold: _hold units, and the short holds of _timing
        return np.arange(c0, c1 + 1), s0 + res.debug["d"][c0:c1 + 1, s0:s1 + 1].argmin(1)
    return _same_progress(res.C, res.S, (c0, c1), (s0, s1))


def _lasting(x, n):
    """The largest value x [frames] or every column of x [frames, ...] keeps up for n frames in a row (for all
    of them if there are fewer)."""
    n = max(1, min(n, len(x)))
    return np.stack([x[k:len(x) - n + 1 + k] for k in range(n)], -1).min(-1).max(0)


def _pose(units, res, cfg):
    """bones and pose on match units, from the unit's own frames: each coach frame against the student frame
    at the same place in the unit (_partners). The frame alignment is not used for this: Drop-DTW pairs the
    frames that look most alike, so along its path a difference shows up late and too large, and where the
    two movements differ a lot it pairs the frames of one unit with frames of the next (over half of them in
    the cross-person example clips).

      bones  one entry per bone, with or without a pose label, whatever tau, the bone weights and the trim
             are, so that whoever knows the exercise can pick the bones that matter for it
               bone, student_bone  the coach's bone and the student's bone compared with it: the same name,
                                   or the other side if the result is mirrored
               deg                 the largest angle between the two that lasts min_label_floor_s (where a
                                   unit starts and ends is only known to a few frames, and a fast bone
                                   moves a long way in them: a frame or two is not a difference)
               dir                 which way the student's bone points away from the coach's, over the unit
                                   (the frames where the two differ most count most; deg, the components
                                   add up in quadrature to deg): up, forward, and out = away from the
                                   body's midline, or for the trunk and the head right = the student's
                                   own right
      pose   the label: the pose distance of the pairs stays above tau for min_label_frac of the unit (a
             share of its own coach duration, so that a quick movement and a long hold are judged alike),
             at least min_label_floor_s
             -> worst = the two bones with the largest deg, mean_diff_deg = the mean distance while above"""
    C, S, D = res.C, res.S, res.debug
    d, tau, dt = D["d"], cfg.tau_deg, float(np.median(C.dt))
    aligned = {}                                       # coach frame -> its first partner in the frame alignment
    for k, i, j in D["path"]:
        if k not in DROPS:
            aligned.setdefault(i, j)
    frames = lambda seconds: int(np.ceil(seconds / dt - 1e-9))
    for u in units:
        u["pose"] = None
        if u["structure"] != "match" or u["_c"] is None:
            continue
        unit_s = float(C.t[u["_c"][1]] - C.t[u["_c"][0]])
        if unit_s <= 0.05:
            continue
        i, j = _partners(res, u, aligned)
        if not len(i):
            continue
        ang = np.degrees(np.arccos(np.clip((C.b[i] * S.b[j]).sum(-1), -1, 1)))      # [frames, bones]
        deg = _lasting(ang, frames(cfg.min_label_floor_s))
        way = (S.b[j] - C.b[i]).mean(0)                # [bones, 3]: x right, y up, z forward
        way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9) * deg[:, None]
        u["bones"] = []
        for k, name in enumerate(C.names):
            x, y, z = (round(float(v), 1) + 0.0 for v in way[k])            # + 0.0: no "-0.0" in the output
            # a mirrored student has left and right swapped and x reversed: out stays out, right becomes left
            if name[:2] in ("l_", "r_"):
                other = ("r_" if name[0] == "l" else "l_") + name[2:]
                side = dict(out=x if name[0] == "r" else 0.0 - x)
            else:
                other = name
                side = dict(right=0.0 - x if res.mirrored else x)
            u["bones"].append(dict(bone=name, student_bone=other if res.mirrored else name,
                                   deg=round(float(deg[k]), 1), dir=dict(up=y, forward=z, **side)))
        dm = d[i, j]
        if _lasting(dm, frames(max(cfg.min_label_frac * unit_s, cfg.min_label_floor_s))) > tau:
            u["pose"] = dict(worst=[dict(bone=C.names[k], diff_deg=round(float(deg[k]), 1))
                                    for k in np.argsort(-deg)[:2]],
                             mean_diff_deg=round(float(dm[dm > tau].mean()), 1))
