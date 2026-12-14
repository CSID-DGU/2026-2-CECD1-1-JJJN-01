"""All tunable parameters of the scoring pipeline (units in the comments)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- preprocessing
    sg_window_s: float = 0.30        # Savitzky-Golay window (seconds -> fps-invariant)
    sg_order: int = 3

    # --- speed. v = speed / reference speed, where the speed has the measurement noise removed:
    #     noise makes a motionless body look as if it moved (estimated from the smoothing residual)
    v_ref_pct: float = 97.0          # reference speed = this percentile of the speed (a near-peak speed)
    still_noise: bool = True         # the noise speed is also measured where the body is still (B3: slow,
                                     # correlated jitter is mostly missed by the white-noise model)
    still_window_s: float = 0.5      # ... in windows this long
    still_spread_deg: float = 5.0    # ... whose pose stays within this of the window's mean pose
    noise_gain: float = 1.0          # v_low is never below noise_gain x the noise speed (v_exit, v_peak follow
                                     # in proportion); both clips of a comparison use the higher of their two
                                     # levels. 0 = ignore the noise
    arc_floor_pct: float = 95.0      # jitter floor = this percentile of the per-frame step while still
    arc_weighted: bool = True        # pose-path length weighted by the bone weights, like the speed (B3)

    # --- checkpoints: stillness (low-speed runs with hysteresis)
    v_low: float = 0.15              # enter low-speed state (still)
    v_exit: float = 0.25             # leave low-speed state (moving) ...
    exit_hold_s: float = 0.10        # ... only if v stays above v_exit this long (debounce)
    merge_gap_s: float = 0.15        # merge low-speed runs separated by a shorter gap
    edge_s: float = 0.10             # run within this of the clip edge is attached to the edge (rest)
    pause_min_s: float = 0.35        # low-speed run at least this long -> pause
    dir_window_s: float = 0.15       # window for entry / exit motion direction

    # --- checkpoints: reversals (speed dips at which one movement ends and another begins)
    v_peak: float = 0.5              # a speed peak of a real movement is at least this
    wall_ratio: float = 0.6          # at a reversal one of the two movements may be slower than that: at least
                                     # wall_ratio x v_peak, if the other one reaches v_peak. A lift is lowered
                                     # more slowly than it is raised (a bench press: half the speed), and a
                                     # repetition that does not go all the way down is slower again, so its
                                     # descent peaks right at v_peak and the turn at the bottom was lost with it
    stop_walls: bool = True          # at a short stop (speed below v_low) the walls need only wall_ratio x as much:
                                     # a repetition both slow and short (x1.6, 70 %) peaks at 0.40-0.44 on both
                                     # sides and lost its turn at the bottom (B5)
    dip_ratio: float = 0.7           # the speed dips below dip_ratio x the lower of its two neighbouring peaks
                                     # (real squat turns: 0.15-0.4; a loose bound, the direction decides) ...
    dip_cos: float = -0.3            # ... and the pose goes back where it came from: cos(change before, change
                                     # after) below this (measured: turns <= -0.45, everything else >= -0.2)
    carry_cos: float = 0.5           # a short stop (v under v_low) is a checkpoint too unless the same movement
                                     # carries on after it (cos above this: a hesitation)

    # --- frame cost d (deg) = weighted mean bone-angle difference + direction term
    beta: float = 1.0                # direction term weight, in units of tau
    dir_gate: float = 0.2            # direction term only where both v > dir_gate
    other_bones: float = 0.3         # weight of the bones that are not the exercise's main bones, where the caller
                                     # names them (step1_preprocess.main_weights): an arm held differently in a
                                     # squat is then a small difference, but still one (0 would make raising the
                                     # arms the same as standing still)

    # --- thresholds (deg). Defaults come from a synthetic calibration; for real video the CLI sets
    #     auto_tau=True (tau, kappa estimated from the coach's own clip).
    tau_deg: float = 4.05            # "same pose" tolerance = p95 of coach-vs-coach matched d
    kappa: float = 5.8               # drop threshold = kappa * tau
    auto_tau: bool = False           # estimate tau, kappa from the coach's own repetitions (pipeline.estimate_tau):
    tau_gain: float = 1.3            #   tau = tau_gain x the distance between two visits to the same place ...
    tau_pct: float = 100.0           #   ... this percentile of it over the coach's visits (100 = the largest: what
                                     #   the coach's own repetitions differ by is never a difference. It was the
                                     #   median, 50: with noisy joints half of the coach's own repetitions were
                                     #   then further apart than "the same pose") ...
    tau_range: tuple = (3.0, 15.0)   #   ... kept inside this range (deg)
    same_place: float = 0.5          #   same place = closer than same_place x one movement (the median distance
                                     #   between consecutive checkpoints)
    kappa_min: float = 4.0           #   kappa = one movement / tau, never below this (a coach clip with one
                                     #   repetition keeps the configured tau, and kappa is still read from it:
                                     #   how far it gets from its first checkpoint / tau)
    pose_trim: float = 0.0           # alignment ignores the most different fraction of bones. Not for real video
                                     # (it was 0.3 there, so that a different arm position alone is not a different
                                     # action): the bones that differ most are not the ones that matter least. At
                                     # the bottom of a squat they are the trunk and a thigh, and a bench press
                                     # moves two bones in all. Name the main bones instead (other_bones)

    # --- checkpoint alignment (Needleman-Wunsch)
    sigma: float = 3.0               # substitution cost  (sigma < 2*gap -> substitute beats miss+extra)
    gap: float = 2.0                 # skip cost (missing / extra event)
    margin_min: float = 0.5          # matched pair becomes an anchor only if margin > margin_min
    w_pos: float = 2.0               # position weight: cost of being as many visits apart as the coach has
    w_ctx: float = 1.0               # context weight: movement into / out of the checkpoint

    # --- judgement
    rate_ok: tuple = (0.8, 1.25)     # (student/coach)/global_tempo outside -> fast / slow
    tempo_min_units: int = 4         # the global tempo is the median over the timed units if there are at least
                                     # this many; fewer do not define a tempo and it is taken as 1 (durations
                                     # are compared with the coach's as they are)
    pose_trust: float = 2.0          # boundary rest pair differing > pose_trust*tau -> clip was cut
    min_label_frac: float = 0.20     # pose flagged only if d > tau lasts this share of the unit (coach time) ...
    min_label_floor_s: float = 0.10  # ... and at least this long (a frame or two of jitter is never a label);
                                     # a bone difference (bones) has to last this long as well
    dwell_tol_s: float = 0.15        # timing differences smaller than this (s) are not judged
    hold_missing_ratio: float = 0.5  # coach pause where the student only slows down briefly: missing only if
                                     # student slow-down < this x (coach pause x global tempo); else a (short) hold
    inner_stops: bool = True         # a stop in the middle of a movement that one clip alone makes (a hesitation)
                                     # is the extra / missing unit by itself; the movement around it stays shared
    hold_pause_ratio: bool = True    # a stop both clips make is missing / extra by the same ratios when one of
                                     # them is far shorter (False: always a match, timed)
    hold_local_tempo: bool = True    # a student-only stop: stretch the coach's slow-down by the slower of the global
                                     # and the local tempo (the movements beside it), so that the bottom of a
                                     # repetition done slowly as a whole is not an extra stop (False: global only)
    low_conf: float = 0.30           # frames below this mean joint confidence are interpolated
