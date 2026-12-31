"""Local strain-interval cutbacks with committed-state rollback.

Only original observation nodes are returned. Newton/invalid-state failures
and unresolved YP transition crossings reject the complete trial increment.
The latter is an event-location criterion, not an integration-error estimate.
The legacy single-step kernels remain the constitutive update authority.
"""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from j2rin import config as cfg

from .kernels import FloatArray, SimulationResult, increment_strain_core, increment_strain_yp_core

if TYPE_CHECKING:
    from .mat import NLK


class _CutbackSettings(TypedDict):
    cutback: bool
    cutback_max_depth: int | np.integer
    cutback_max_repeats: int | np.integer
    cutback_max_steps: int | np.integer
    cutback_min_fraction: float
    cutback_event_tol: float


# Programmatic defaults for histories supplied without CLI control fields.
DEFAULT_MAX_DEPTH = 40
DEFAULT_MAX_STEPS = 4096
DEFAULT_MIN_FRACTION = 2.0**-40
DEFAULT_EVENT_TOL = 1e-12


class State(NamedTuple):
    """Stress, strain, internal variables and phase flags at one committed point."""

    sig: np.ndarray
    x: np.ndarray
    xs: np.ndarray
    eps: np.ndarray
    eps_p: np.ndarray
    p: float
    p_lt: float
    R: float
    Q: float
    y: np.ndarray
    q: float
    alpha_gamma: np.ndarray
    alpha_gamma_inf: np.ndarray
    tangent: np.ndarray
    bounded: bool
    short: bool


class Material(NamedTuple):
    """Numeric coefficients shared by all Numba increments in one history."""

    Ce: np.ndarray
    ho: np.ndarray
    afc: np.ndarray
    afgo: np.ndarray
    kapo: float
    mu: float
    alpha_gamma0: np.ndarray
    alpha_gamma_st: np.ndarray
    nb: int
    b: float
    b_st: float
    Rinf_st: float
    Qinf: float
    Qo: float
    c: float
    eta: float
    a: np.ndarray
    ainf: np.ndarray
    binf: np.ndarray
    cinf: np.ndarray
    q_tr: float
    gamma_evolution: bool
    yp: bool


class Controls(NamedTuple):
    """Transverse and consistency solve limits, tolerances and cutback limits."""

    j_max: int
    j_tol: float
    k_max: int
    k_tol: float
    surf_tol: float
    max_depth: int
    max_steps: int
    min_fraction: float
    event_tol: float


TERMINATIONS = {
    0: "complete",
    1: "cutback_max_depth",
    2: "cutback_min_fraction",
    3: "cutback_max_steps",
    4: "cutback_strain_underflow",
}


@njit(cache=True)
def _advance(
    material: Material, state: State, deps: FloatArray, controls: Controls
) -> tuple[bool | np.bool_, bool, State, bool, float | np.floating, float]:
    """Evaluate an uncommitted trial; every state array remains private."""
    m, s, c = material, state, controls
    target = np.zeros(6)
    if m.yp:
        r = increment_strain_yp_core(
            m.Ce,
            m.ho,
            m.afc,
            m.afgo,
            m.kapo,
            m.mu,
            m.alpha_gamma0,
            m.alpha_gamma_st,
            m.nb,
            m.b,
            m.b_st,
            m.Rinf_st,
            m.Qinf,
            m.Qo,
            m.c,
            m.eta,
            m.a,
            m.ainf,
            m.binf,
            m.cinf,
            m.q_tr,
            m.gamma_evolution,
            s.sig,
            s.x,
            s.xs,
            s.eps,
            s.eps_p,
            s.p,
            s.p_lt,
            s.R,
            s.Q,
            s.y,
            s.q,
            s.alpha_gamma,
            s.alpha_gamma_inf,
            s.bounded,
            s.short,
            deps,
            target,
            s.tangent,
            c.j_max,
            c.j_tol,
            c.k_max,
            c.k_tol,
            c.surf_tol,
            c.event_tol,
        )
        trial = State(
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            r[8],
            r[9],
            r[10],
            r[11],
            r[12],
            r[13],
            r[14],
            r[15],
            r[16],
            r[17],
        )
        return r[0], r[1], trial, r[19], r[20], r[21]
    r = increment_strain_core(
        m.Ce,
        m.ho,
        m.kapo,
        m.mu,
        m.nb,
        m.b,
        m.Qinf,
        m.Qo,
        m.c,
        m.eta,
        m.gamma_evolution,
        m.a,
        m.ainf,
        m.binf,
        m.cinf,
        s.sig,
        s.x,
        s.xs,
        s.eps,
        s.eps_p,
        s.p,
        s.R,
        s.Q,
        s.y,
        s.q,
        s.alpha_gamma,
        s.alpha_gamma_inf,
        deps,
        target,
        c.j_max,
        c.j_tol,
        c.k_max,
        c.k_tol,
    )
    trial = State(
        r[2],
        r[3],
        r[4],
        r[5],
        r[6],
        r[7],
        0.0,
        r[8],
        r[9],
        r[10],
        r[11],
        r[12],
        r[13],
        r[14],
        False,
        False,
    )
    return r[0], r[1], trial, False, r[15], r[16]


@njit(cache=True)
def _valid(trial: State, committed: State, kapo: float) -> bool | np.bool_:
    """Reject invalid trial states before committing an increment.

    The absolute 1e-12 allowance admits roundoff in nonnegative internal
    variables and monotone accumulated strain. A short-stage transition can
    reset the long-stage counter. The yield radius must stay positive.
    """
    return (
        np.all(np.isfinite(trial.sig))
        and np.all(np.isfinite(trial.x))
        and np.all(np.isfinite(trial.xs))
        and np.all(np.isfinite(trial.eps))
        and np.all(np.isfinite(trial.eps_p))
        and np.all(np.isfinite(trial.y))
        and np.all(np.isfinite(trial.alpha_gamma))
        and np.all(np.isfinite(trial.alpha_gamma_inf))
        and np.all(np.isfinite(trial.tangent))
        and np.isfinite(trial.p)
        and np.isfinite(trial.p_lt)
        and np.isfinite(trial.R)
        and np.isfinite(trial.Q)
        and np.isfinite(trial.q)
        and trial.q >= -1e-12
        and trial.p >= -1e-12
        and trial.p_lt >= -1e-12
        and np.all(trial.alpha_gamma >= -1e-12)
        and np.all(trial.alpha_gamma_inf >= -1e-12)
        and kapo + trial.R > 0.0
        and trial.p >= committed.p - 1e-12
        and (committed.short or trial.p_lt >= committed.p_lt - 1e-12)
    )


@njit(cache=True)
def integrate(
    material: Material, initial: State, strain: FloatArray, controls: Controls
) -> tuple[
    bool,
    int,
    FloatArray,
    FloatArray,
    NDArray[np.bool_],
    FloatArray,
    float | np.floating,
    float,
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    FloatArray,
    State,
]:
    """Bisect rejected leaves, retaining the original interval endpoint.

    The stack stores pending right endpoints. Failed solves bisect locally;
    transition brackets probe from one unchanged committed state and accept
    only the located event, then its remaining tail. An observation is written only after all its leaves
    complete, so a failed interval cannot enter the objective as a partial node.
    Statistics: failed trials, event trials, accepted leaves, deepest leaf,
    termination code, and last rejected reason (1=solve/state, 2=event).
    """
    count = len(strain)
    eps = np.zeros((count, 6))
    sig = np.zeros((count, 6))
    elastic = np.ones(count, dtype=np.bool_)
    gamma = np.zeros((count - 1, material.nb))
    cutbacks = np.zeros(count - 1, dtype=np.int64)
    accepted = np.zeros(count - 1, dtype=np.int64)
    events = np.full(count - 1, np.nan)
    stats = np.zeros(6, dtype=np.int64)
    eps[0], sig[0] = initial.eps, initial.sig
    state = initial
    completed = 0
    rj, rk = -1.0, -1.0
    right_stack = np.empty(controls.max_depth + 1)
    depth_stack = np.empty(controls.max_depth + 1, dtype=np.int64)
    for interval in range(count - 1):
        start, end = strain[interval], strain[interval + 1]
        left_fraction, right_fraction = 0.0, 1.0
        depth, stack_count, attempts = 0, 0, 0
        interval_elastic = True
        while True:
            if attempts >= controls.max_steps:
                stats[4] = 3
                break
            fraction = right_fraction - left_fraction
            target = end if right_fraction == 1.0 else start + right_fraction * (end - start)
            # Use represented target minus accepted strain, avoiding drift and
            # landing exactly on the original endpoint after internal cutbacks.
            deps = np.zeros(6)
            deps[0] = target - state.eps[0]
            if end != start and deps[0] == 0.0:
                stats[4] = 4
                break
            attempts += 1
            try:
                ok, is_elastic, trial, transitioned, rj, rk = _advance(
                    material, state, deps, controls
                )
                valid = ok and _valid(trial, state, material.kapo)
            except Exception:
                # Numba can only match Exception in nopython mode. Mark the
                # entire trial failed and retry from the committed state.
                valid = False
                is_elastic, transitioned = False, False
                trial = state
                rj, rk = np.inf, np.inf
            overshoot = (
                valid
                and material.yp
                and state.short
                and trial.short
                and trial.q - (material.q_tr + controls.surf_tol) > controls.event_tol
            )
            if overshoot:
                # Do not commit below-threshold bracket probes: doing so makes
                # the constitutive integration partition depend discontinuously
                # on the event parameter, contaminating finite differences.
                low, high = left_fraction, right_fraction
                low_q, high_q = state.q, trial.q
                target_q = material.q_tr + controls.surf_tol + 0.5 * controls.event_tol
                event_depth = depth
                bisect_event = False
                cutbacks[interval] += 1
                stats[1] += 1
                stats[5] = 2
                while True:
                    if attempts >= controls.max_steps:
                        stats[4] = 3
                        break
                    if event_depth >= controls.max_depth:
                        stats[4] = 1
                        break
                    width = high - low
                    if width < controls.min_fraction:
                        stats[4] = 2
                        break
                    ratio = (target_q - low_q) / (high_q - low_q)
                    # Keep the fast secant search until a flat memory clock
                    # is detected, then bisect the remaining bracket.
                    if bisect_event:
                        ratio = 0.5
                    else:
                        ratio = min(0.9, max(0.1, ratio))
                    probe = low + ratio * width
                    probe_target = start + probe * (end - start)
                    low_target = start + low * (end - start)
                    high_target = end if high == 1.0 else start + high * (end - start)
                    if (
                        probe <= low
                        or probe >= high
                        or probe_target == low_target
                        or probe_target == high_target
                        or probe_target == state.eps[0]
                    ):
                        stats[4] = 4
                        break
                    deps[0] = probe_target - state.eps[0]
                    attempts += 1
                    event_depth += 1
                    stats[3] = max(stats[3], event_depth)
                    try:
                        ok, is_elastic, trial, transitioned, rj, rk = _advance(
                            material, state, deps, controls
                        )
                        valid = ok and _valid(trial, state, material.kapo)
                    except Exception:
                        valid = False
                        is_elastic, transitioned = False, False
                        trial = state
                        rj, rk = np.inf, np.inf
                    if not valid:
                        # The regular failure cutback below retries the original
                        # interval, discarding every event-bracketing probe.
                        break
                    if transitioned:
                        right_stack[stack_count] = right_fraction
                        depth_stack[stack_count] = depth + 1
                        stack_count += 1
                        right_fraction = probe
                        break
                    cutbacks[interval] += 1
                    stats[1] += 1
                    # False position can repeatedly move an endpoint without
                    # changing q on a memory-radius plateau. Its secant then
                    # stagnates; bisection spends every remaining depth level
                    # halving the bracket, with no under-threshold commits.
                    if trial.q == low_q or trial.q == high_q:
                        bisect_event = True
                    if trial.q > material.q_tr + controls.surf_tol:
                        high, high_q = probe, trial.q
                    else:
                        low, low_q = probe, trial.q
                if stats[4] != 0:
                    break
            if not valid:
                cutbacks[interval] += 1
                stats[0] += 1
                stats[5] = 1
                if depth >= controls.max_depth:
                    stats[4] = 1
                    break
                middle = left_fraction + 0.5 * fraction
                if (
                    0.5 * fraction < controls.min_fraction
                    or middle <= left_fraction
                    or middle >= right_fraction
                ):
                    stats[4] = 2
                    break
                right_stack[stack_count] = right_fraction
                depth_stack[stack_count] = depth + 1
                stack_count += 1
                right_fraction = middle
                depth += 1
                stats[3] = max(stats[3], depth)
                continue
            # The only state commit occurs here. Failed/event-overshot trial
            # memories, phase resets, tangents and plastic clocks are discarded.
            state = trial
            interval_elastic = interval_elastic and is_elastic
            accepted[interval] += 1
            stats[2] += 1
            if transitioned:
                events[interval] = state.eps[0]
            left_fraction = right_fraction
            if stack_count == 0:
                break
            stack_count -= 1
            right_fraction = right_stack[stack_count]
            depth = depth_stack[stack_count]
        if stats[4] != 0:
            break
        eps[interval + 1], sig[interval + 1] = state.eps, state.sig
        elastic[interval + 1] = interval_elastic
        gamma[interval] = state.alpha_gamma
        completed = interval + 1
    return (
        stats[4] == 0,
        completed,
        eps,
        sig,
        elastic,
        gamma,
        rj,
        rk,
        stats,
        cutbacks,
        accepted,
        events,
        state,
    )


def cutback_settings(args: Namespace | SimpleNamespace | None) -> _CutbackSettings:
    """Resolve and validate local cutback controls for solving and reporting.

    Args:
        args: Simulation options. The CLI flag ``--cutback_max_repeats``
            supplies ``cutback_max_depth``. A programmatic namespace may use
            either spelling, but conflicting limits are rejected.

    Returns:
        A dictionary of effective settings including both depth keys for
        readers of existing spectral records.
    """
    depth = getattr(
        args, "cutback_max_depth", getattr(args, "cutback_max_repeats", DEFAULT_MAX_DEPTH)
    )
    if getattr(args, "cutback_max_repeats", depth) != depth:
        raise ValueError("cutback_max_depth and cutback_max_repeats disagree")
    steps = getattr(args, "cutback_max_steps", DEFAULT_MAX_STEPS)
    fraction = getattr(args, "cutback_min_fraction", DEFAULT_MIN_FRACTION)
    event_tol = getattr(args, "cutback_event_tol", DEFAULT_EVENT_TOL)
    if not isinstance(depth, (int, np.integer)) or not 1 <= depth <= 60:
        raise ValueError("cutback_max_depth (--cutback_max_repeats) must be an integer in 1..60")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("cutback_max_steps must be a positive integer")
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("cutback_min_fraction must lie strictly between zero and one")
    if not np.isfinite(event_tol) or event_tol <= 0:
        raise ValueError("cutback_event_tol must be finite and positive")
    return {
        "cutback": getattr(args, "cutback", True),
        "cutback_max_depth": depth,
        "cutback_max_repeats": depth,
        "cutback_max_steps": steps,
        "cutback_min_fraction": fraction,
        "cutback_event_tol": event_tol,
    }


def prepare(
    material: NLK, args: Namespace | SimpleNamespace | None
) -> tuple[Material, State, Controls]:
    """Pack material constants, virgin state and validated numerical controls."""
    m = material
    zeros = np.zeros(m.nb)
    ainf = getattr(m, "ainf", m.afgo)
    binf = getattr(m, "binf", zeros)
    yp = hasattr(m, "q_tr")
    packed = Material(
        m.Ce,
        m.ho,
        m.afc,
        m.afgo,
        float(m.kapo),
        float(m.mu),
        m.alpha_gamma0,
        getattr(m, "alpha_gamma_st", m.alpha_gamma0),
        m.nb,
        float(getattr(m, "b", 0)),
        float(getattr(m, "b_st", 0)),
        float(getattr(m, "Rinf_st", 0)),
        float(getattr(m, "Qinf", 0)),
        float(getattr(m, "Qo", 0)),
        float(getattr(m, "c", 0)),
        float(getattr(m, "eta", 0)),
        getattr(m, "a", zeros),
        ainf,
        binf,
        getattr(m, "cinf", zeros),
        float(getattr(m, "q_tr", 0)),
        hasattr(m, "a"),
        yp,
    )
    initial = State(
        np.zeros(6),
        np.zeros(6),
        np.zeros((m.nb, 6)),
        np.zeros(6),
        np.zeros(6),
        0.0,
        0.0,
        0.0,
        packed.Qo,
        np.zeros(6),
        0.0,
        m.alpha_gamma0.copy(),
        np.sqrt(2.0 / 3.0) * (ainf + binf),
        m.Ce.copy(),
        yp,
        yp,
    )
    settings = cutback_settings(args)
    controls = Controls(
        getattr(args, "j_iter_max", cfg.J_ITER_MAX),
        getattr(args, "j_iter_tol", cfg.J_ITER_TOL),
        getattr(args, "k_iter_max", cfg.K_ITER_MAX),
        getattr(args, "k_iter_tol", cfg.K_ITER_TOL),
        getattr(args, "surf_tol", cfg.SURF_TOL),
        settings["cutback_max_depth"],
        settings["cutback_max_steps"],
        settings["cutback_min_fraction"],
        settings["cutback_event_tol"],
    )
    return packed, initial, controls


def encode_counts(values: NDArray[np.int64]) -> dict[str, Any]:
    """Losslessly store consecutive equal interval counts without dense JSON.

    Each run is [value, number_of_intervals]; lengths sum to the driver count.
    Fine internal grids usually have one accepted step and no rejected trials.
    """
    values = np.asarray(values, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("Interval counts must be one-dimensional")
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1] if len(values) else []
    ends = np.r_[starts[1:], len(values)] if len(values) else []
    return {
        "encoding": "run-length-v1",
        "length": len(values),
        "runs": [[int(values[start]), int(end - start)] for start, end in zip(starts, ends)],
    }


def solve(
    material: NLK, strain: ArrayLike, args: Namespace | SimpleNamespace | None
) -> tuple[SimulationResult, dict[str, Any]]:
    """Advance from a virgin state on the requested axial strain grid.

    Args:
        material: An expanded material model.
        strain: Finite axial strain vector beginning at the virgin origin.
        args: Numerical controls consumed by :func:`prepare`.

    Returns:
        Solver tuple and cutback diagnostics. Only indices through the
        completed increment count contain committed observations.
    """
    raw = np.asarray(strain)
    if raw.dtype.kind not in "iuf" or (
        isinstance(strain, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in strain)
    ):
        raise ValueError("Axial strain requires real numeric samples")
    strain = np.asarray(raw, dtype=float, order="C")
    if strain.ndim != 1 or not strain.size or strain[0] != 0 or not np.isfinite(strain).all():
        raise ValueError("Axial strain must be a nonempty finite vector beginning at zero")
    packed, initial, controls = prepare(material, args)
    result = integrate(packed, initial, strain, controls)
    stats, cutbacks, accepted, events = result[8:12]
    diagnostics = {
        "method": "local-bisection-rollback-event-bracket-v3",
        "termination": TERMINATIONS[int(stats[4])],
        "failed_solver_or_state_trials": int(stats[0]),
        "rejected_transition_trials": int(stats[1]),
        "accepted_substeps": int(stats[2]),
        "deepest_cutback": int(stats[3]),
        "last_rejection": {0: None, 1: "solver_or_invalid_state", 2: "transition_bracket"}[
            int(stats[5])
        ],
        "completed_driver_intervals": int(result[1]),
        "driver_grid_points": len(strain),
        "rejected_trials_per_interval": encode_counts(cutbacks),
        "accepted_substeps_per_interval": encode_counts(accepted),
        "transition_events": [
            {"interval": int(i), "strain": float(events[i])}
            for i in np.flatnonzero(np.isfinite(events))
        ],
        "transition_predicate": "q > q_tr + surf_tol",
        "transition_overshoot_tolerance": controls.event_tol,
        "transition_bracket": "all probes from the same committed state; only the located event is committed",
        "error_estimator": "none; failure recovery and transition localization only",
    }
    return result[:8], diagnostics
