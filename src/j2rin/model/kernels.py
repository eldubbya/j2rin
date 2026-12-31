"""Compiled return-mapping equations for uniaxial J2 plasticity.

Tensor shear components use Voigt weights (1, 1, 1, 2, 2, 2).
The outer Newton iteration enforces zero transverse stress; the inner
iteration solves one plastic multiplier. Both Newton systems are 1x1;
6x6 arrays represent material tangents only, never linear systems.

``alpha_gamma`` stores alpha * gamma with alpha = sqrt(2/3). ``eta`` is
reserved for the memory-surface stabilization rate.
"""

import numpy as np
from numba import njit
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
# Completion flag, point count, strains, stresses, elastic mask, recovery rates
# and the final transverse and return-mapping residuals.
SimulationResult = tuple[
    bool,
    int | np.integer,
    FloatArray,
    FloatArray,
    NDArray[np.bool_],
    FloatArray,
    float | np.floating,
    float,
]

MVEC = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
HVEC = 1.0 / MVEC
ISYM = np.diag(HVEC)
ISD = ISYM.copy()
ISD[:3, :3] -= 1.0 / 3.0

SR23 = (2.0 / 3.0) ** 0.5
TOLSURF = 1e-9


@njit(cache=True)
def frobenius(v: FloatArray) -> float:
    """Return the Frobenius norm of a tensor-shear Voigt vector."""
    return np.sqrt(np.sum(v * v * MVEC))


@njit(cache=True)
def deviatoric(sig: FloatArray) -> FloatArray:
    """Return the deviatoric stress in tensor-shear Voigt notation."""
    hyd = (sig[0] + sig[1] + sig[2]) / 3.0
    s = sig.copy()
    s[0] -= hyd
    s[1] -= hyd
    s[2] -= hyd
    return s


@njit(cache=True)
def mises_eps_p(v: FloatArray) -> float:
    """Return the von Mises equivalent of a plastic strain tensor."""
    return np.sqrt(2.0 / 3.0) * frobenius(v)


@njit(cache=True)
def scalar_residual(
    lam: float | np.floating,
    s_trial: FloatArray,
    old_xs: FloatArray,
    ho: FloatArray,
    kapo: float,
    mu: float,
    old_R: float,
    Q: float,
    b: float,
    old_alpha_gamma: FloatArray,
    alpha_gamma_inf: FloatArray,
    a: FloatArray,
) -> tuple[float, float, float, FloatArray, FloatArray, FloatArray, float, FloatArray]:
    """Frozen-memory consistency equation and its exact scalar derivative.

    alpha_gamma = alpha * gamma with alpha = sqrt(2/3); lam is the plastic
    multiplier, not effective plastic strain. All contractions use tensorial
    Voigt shear weights.
    """
    dp = SR23 * lam
    R = old_R + (Q - old_R) * (-np.expm1(-b * dp))
    alpha_gamma = old_alpha_gamma + (alpha_gamma_inf - old_alpha_gamma) * (-np.expm1(-a * dp))
    theta = 1.0 / (1.0 + lam * alpha_gamma)
    alpha_gamma_prime = SR23 * a * (alpha_gamma_inf - alpha_gamma)
    theta_prime = -theta * theta * (alpha_gamma + lam * alpha_gamma_prime)
    v = s_trial.copy()
    vprime = np.zeros(6)
    for i in range(len(ho)):
        v -= theta[i] * old_xs[i]
        vprime -= theta_prime[i] * old_xs[i]
    vnorm = frobenius(v)
    nf = np.zeros(6)
    if vnorm > 0.0:
        nf = v / vnorm
    h = 2.0 * mu + np.dot(ho, theta)
    residual = lam * h - vnorm + kapo + R
    derivative = h + lam * np.dot(ho, theta_prime) - np.sum(nf * vprime * MVEC) + SR23 * b * (Q - R)
    return residual, derivative, R, alpha_gamma, theta, nf, vnorm, vprime


@njit(cache=True)
def scalar_return_map(
    Ce: FloatArray,
    ho: FloatArray,
    kapo: float,
    mu: float,
    old_xs: FloatArray,
    s_trial: FloatArray,
    old_R: float,
    Q: float,
    b: float,
    old_alpha_gamma: FloatArray,
    alpha_gamma_inf: FloatArray,
    a: FloatArray,
    max_iterations: int,
    tolerance: float,
) -> tuple[
    bool | np.bool_,
    float,
    float | np.floating,
    FloatArray,
    float,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Solve one nonnegative multiplier using bracketed scalar Newton steps."""
    lam = 0.0
    r, dr, R, alpha_gamma, theta, nf, vn, vp = scalar_residual(
        lam, s_trial, old_xs, ho, kapo, mu, old_R, Q, b, old_alpha_gamma, alpha_gamma_inf, a
    )
    tangent = Ce.copy()
    if not np.isfinite(r) or mu <= 0.0 or max_iterations <= 0:
        return False, abs(r), lam, nf, R, alpha_gamma, theta, tangent
    if r >= -tolerance:
        return True, 0.0, lam, nf, R, alpha_gamma, theta, tangent

    lower = 0.0
    upper = max(-r / (2.0 * mu), np.finfo(np.float64).eps)
    bracketed = False
    for _ in range(60):
        rh = scalar_residual(
            upper, s_trial, old_xs, ho, kapo, mu, old_R, Q, b, old_alpha_gamma, alpha_gamma_inf, a
        )[0]
        if np.isfinite(rh) and rh >= 0.0:
            bracketed = True
            break
        upper *= 2.0
    if not bracketed:
        return False, abs(r), lam, nf, R, alpha_gamma, theta, tangent

    for _ in range(max_iterations):
        if abs(r) < tolerance:
            break
        if r < 0.0:
            lower = lam
        else:
            upper = lam
        candidate = 0.5 * (lower + upper)
        if np.isfinite(dr) and dr > 0.0 and vn > 0.0:
            newton = lam - r / dr
            if lower < newton <= upper:
                candidate = newton
        lam = candidate
        r, dr, R, alpha_gamma, theta, nf, vn, vp = scalar_residual(
            lam, s_trial, old_xs, ho, kapo, mu, old_R, Q, b, old_alpha_gamma, alpha_gamma_inf, a
        )
        if not np.isfinite(r):
            break

    ok = (
        abs(r) < tolerance
        and vn > 0.0
        and np.isfinite(dr)
        and abs(dr) > np.finfo(np.float64).eps
        and kapo + R > 0.0
    )
    if ok:
        nn = np.outer(nf, nf)
        vp_perp = vp - nf * np.sum(nf * vp * MVEC)
        # The last term vanishes for coaxial loading, but is required for
        # a general tensor perturbation of noncoaxial backstress histories.
        tangent -= (
            4.0
            * mu
            * mu
            * (
                lam / vn * ISD
                + (1.0 / dr - lam / vn) * nn
                + lam / (vn * dr) * np.outer(vp_perp, nf)
            )
        )
        ok = np.all(np.isfinite(tangent))
    return ok, abs(r), lam, nf, R, alpha_gamma, theta, tangent


@njit(cache=True)
def memory_update(
    new_eps_p: FloatArray, old_y: FloatArray, old_q: float, eta: float
) -> tuple[FloatArray, float]:
    """Expand the memory surface by the excess excursion at stabilization rate eta."""
    direction = new_eps_p - old_y
    distance = frobenius(direction)
    excess = max(distance - old_q, 0.0)
    new_y = old_y.copy()
    if excess > 0.0 and distance > 0.0:
        new_y += (1.0 - eta) * excess / distance * direction
    return new_y, old_q + eta * excess


@njit(cache=True)
def memory_correct(
    new_eps_p: FloatArray,
    p: float,
    old_y: FloatArray,
    old_q: float,
    eta: float,
    Qinf: float,
    Qo: float,
    c: float,
    b: float,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    a: FloatArray,
    old_Q: float,
    old_alpha_gamma_inf: FloatArray,
    Rstar: float,
    alpha_gamma_star: FloatArray,
    has_gamma_evo: bool,
) -> tuple[FloatArray, float, float, float, FloatArray, FloatArray]:
    """Apply the fixed-p state-function correction to converged p-stage values."""
    new_y, new_q = memory_update(new_eps_p, old_y, old_q, eta)
    new_Q = Qinf - (Qinf - Qo) * np.exp(-2.0 * c * new_q)
    new_alpha_gamma_inf = old_alpha_gamma_inf.copy()
    if has_gamma_evo:
        new_alpha_gamma_inf = SR23 * (ainf + binf * np.exp(-cinf * new_q))
    new_R = Rstar + (-np.expm1(-b * p)) * (new_Q - old_Q)
    new_alpha_gamma = alpha_gamma_star + (-np.expm1(-a * p)) * (
        new_alpha_gamma_inf - old_alpha_gamma_inf
    )
    return new_y, new_q, new_Q, new_R, new_alpha_gamma, new_alpha_gamma_inf


@njit(cache=True)
def init_x_ratios(afc: FloatArray, afg: FloatArray, eps_p_small: float) -> FloatArray:
    """Calculate initial back stress component ratios."""
    nb = len(afc)
    vals = np.zeros(nb, dtype=np.float64)
    total = 0.0
    for i in range(nb):
        # The zero-recovery limit is finite (linear kinematic hardening).
        v = (
            afc[i] * eps_p_small / 2.0
            if afg[i] == 0.0
            else afc[i] / afg[i] * np.tanh(afg[i] * eps_p_small / 2.0)
        )
        vals[i] = v
        total += v

    ratios = np.zeros(nb, dtype=np.float64)
    for i in range(nb):
        ratios[i] = vals[i] / total if total > 0 else 1.0 / nb

    return ratios


@njit(cache=True)
def update_on_bounding(
    Ce: FloatArray,
    kapo: float,
    mu: float,
    b_st: float,
    Rinf_st: float,
    Qinf: float,
    Qo: float,
    c: float,
    a_param: FloatArray,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    alpha_gamma_st: FloatArray,
    old_eps: FloatArray,
    old_eps_p: FloatArray,
    old_p: float,
    old_y: FloatArray,
    old_q: float,
    old_alpha_gamma_inf: FloatArray,
    d_eps: FloatArray,
    sig_tri: FloatArray,
    s_tri: FloatArray,
    has_gamma_evo: bool,
) -> tuple[
    bool | np.bool_,
    float,
    FloatArray,
    FloatArray,
    float,
    FloatArray,
    FloatArray,
    float,
    FloatArray,
    float,
    float,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Return to the virgin bounding surface analytically on the yield plateau."""
    s_tri_norm = frobenius(s_tri)
    dlam = (s_tri_norm - kapo) / (2.0 * mu)
    new_p = old_p + SR23 * dlam

    s = np.zeros(6, dtype=np.float64)
    for i in range(6):
        s[i] = s_tri[i] / (1.0 + 2.0 * mu * dlam / kapo)

    s_norm_sq = 0.0
    for i in range(6):
        s_norm_sq += s[i] * s[i] * MVEC[i]
    s_norm = np.sqrt(s_norm_sq)

    nf = np.zeros(6, dtype=np.float64)
    for i in range(6):
        nf[i] = s[i] / s_norm

    new_sig = sig_tri - 2.0 * mu * dlam * nf

    new_eps_p = np.zeros(6, dtype=np.float64)
    for i in range(6):
        new_eps_p[i] = old_eps_p[i] + dlam * nf[i]

    new_eps = old_eps + d_eps

    new_R = Rinf_st * (1.0 - np.exp(-b_st * new_p))
    kap = kapo + new_R

    new_x = np.zeros(6, dtype=np.float64)
    for i in range(6):
        new_x[i] = s[i] * (1.0 - kap / kapo)

    new_y, new_q = memory_update(new_eps_p, old_y, old_q, 0.5)

    new_Q = Qinf - (Qinf - Qo) * np.exp(-2.0 * c * new_q)

    new_alpha_gamma_inf = old_alpha_gamma_inf.copy()
    new_alpha_gamma = alpha_gamma_st.copy()
    if has_gamma_evo:
        for i in range(len(a_param)):
            new_alpha_gamma_inf[i] = SR23 * (ainf[i] + binf[i] * np.exp(-cinf[i] * new_q))

    mt66 = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        for j in range(6):
            mt66[i, j] = nf[i] * nf[j]

    twomu = 2.0 * mu
    new_tangent = Ce.copy()
    for i in range(6):
        for j in range(6):
            new_tangent[i, j] -= twomu * (
                mt66[i, j] + dlam * twomu / s_tri_norm * (ISD[i, j] - mt66[i, j])
            )

    return (
        True,
        0.0,
        new_eps,
        new_eps_p,
        new_p,
        new_sig,
        new_x,
        new_R,
        new_y,
        new_q,
        new_Q,
        new_alpha_gamma,
        new_alpha_gamma_inf,
        new_tangent,
    )


@njit(cache=True)
def nr_yp_core(
    Ce: FloatArray,
    ho: FloatArray,
    kapo: float,
    mu: float,
    alpha_gamma_st: FloatArray,
    nb: int,
    b: float,
    b_st: float,
    Rinf_st: float,
    Qinf: float,
    Qo: float,
    c: float,
    eta: float,
    a_param: FloatArray,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    old_xs: FloatArray,
    old_eps: FloatArray,
    old_eps_p: FloatArray,
    old_p: float,
    old_p_lt: float,
    old_R: float,
    old_Q: float,
    old_y: FloatArray,
    old_q: float,
    old_alpha_gamma: FloatArray,
    old_alpha_gamma_inf: FloatArray,
    is_short: bool,
    d_eps: FloatArray,
    sig_tri: FloatArray,
    s_tri: FloatArray,
    K_ITER_MAX: int,
    K_ITER_TOL: float,
    has_gamma_evo: bool,
) -> tuple[
    bool | np.bool_,
    float,
    FloatArray,
    FloatArray,
    float,
    float,
    FloatArray,
    FloatArray,
    FloatArray,
    float,
    float,
    FloatArray,
    float,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """YP return map: one scalar plastic multiplier in either hardening stage."""
    rate = b_st if is_short else b
    # The attained softening is frozen when the long-range clock starts.
    # Recover its constant offset from the CM state function, including the
    # fixed-p memory correction stored at the end of the preceding increment.
    Rbase = old_R - old_Q * (-np.expm1(-b * old_p_lt))
    target = Rinf_st if is_short else Rbase + old_Q
    alpha_gamma_start = alpha_gamma_st if is_short else old_alpha_gamma
    alpha_gamma_target = alpha_gamma_st if is_short else old_alpha_gamma_inf
    rate_gamma = np.zeros(nb) if is_short else a_param
    converged_k, rnorm_k, lam, nf, Rstar, alpha_gamma_star, theta, new_tangent = scalar_return_map(
        Ce,
        ho,
        kapo,
        mu,
        old_xs,
        s_tri,
        old_R,
        target,
        rate,
        alpha_gamma_start,
        alpha_gamma_target,
        rate_gamma,
        K_ITER_MAX,
        K_ITER_TOL,
    )
    new_eps = old_eps + d_eps
    new_eps_p = old_eps_p + lam * nf
    new_p = old_p + SR23 * lam
    new_p_lt = old_p_lt if is_short else old_p_lt + SR23 * lam
    new_sig = sig_tri - 2.0 * mu * lam * nf
    new_xs = np.empty_like(old_xs)
    for i in range(nb):
        new_xs[i] = theta[i] * (old_xs[i] + lam * ho[i] * nf)
    new_x = np.sum(new_xs, axis=0)
    if is_short:
        new_y, new_q = memory_update(new_eps_p, old_y, old_q, 0.5)
        new_Q = Qinf - (Qinf - Qo) * np.exp(-2.0 * c * new_q)
        new_alpha_gamma_inf = old_alpha_gamma_inf.copy()
        if has_gamma_evo:
            new_alpha_gamma_inf = SR23 * (ainf + binf * np.exp(-cinf * new_q))
        new_R, new_alpha_gamma = Rstar, alpha_gamma_star
    else:
        new_y, new_q, new_Q, new_R, new_alpha_gamma, new_alpha_gamma_inf = memory_correct(
            new_eps_p,
            new_p_lt,
            old_y,
            old_q,
            eta,
            Qinf,
            Qo,
            c,
            b,
            ainf,
            binf,
            cinf,
            a_param,
            old_Q,
            old_alpha_gamma_inf,
            Rstar,
            alpha_gamma_star,
            has_gamma_evo,
        )
    return (
        converged_k,
        rnorm_k,
        new_eps,
        new_eps_p,
        new_p,
        new_p_lt,
        new_sig,
        new_xs,
        new_x,
        new_R,
        new_Q,
        new_y,
        new_q,
        new_alpha_gamma,
        new_alpha_gamma_inf,
        new_tangent,
    )


@njit(cache=True)
def increment_strain_yp_core(
    Ce: FloatArray,
    ho: FloatArray,
    afc: FloatArray,
    afg: FloatArray,
    kapo: float,
    mu: float,
    alpha_gamma0: FloatArray,
    alpha_gamma_st: FloatArray,
    nb: int,
    b: float,
    b_st: float,
    Rinf_st: float,
    Qinf: float,
    Qo: float,
    c: float,
    eta: float,
    a_param: FloatArray,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    q_tr: float,
    has_gamma_evo: bool,
    old_sig: FloatArray,
    old_x: FloatArray,
    old_xs: FloatArray,
    old_eps: FloatArray,
    old_eps_p: FloatArray,
    old_p: float,
    old_p_lt: float,
    old_R: float,
    old_Q: float,
    old_y: FloatArray,
    old_q: float,
    old_alpha_gamma: FloatArray,
    old_alpha_gamma_inf: FloatArray,
    old_bounded: bool,
    old_short: bool,
    deps: FloatArray,
    target_sig: FloatArray,
    curr_tangent: FloatArray,
    J_ITER_MAX: int,
    J_ITER_TOL: float,
    K_ITER_MAX: int,
    K_ITER_TOL: float,
    SURF_TOL: float,
    transition_overshoot_tol: float = np.inf,
) -> tuple[
    bool | np.bool_,
    bool,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    float,
    float,
    float,
    float,
    FloatArray,
    float,
    FloatArray,
    FloatArray,
    FloatArray,
    bool,
    bool,
    bool,
    bool,
    float | np.floating,
    float,
    FloatArray,
]:
    """Advance one YP increment with common transverse strain and phase flags.

    Finite ``transition_overshoot_tol`` defers a transition beyond the event
    bracket. The caller then retries from the original state. Infinity
    accepts a crossing on the current grid without localization.
    """
    curr_sig = old_sig.copy()
    curr_x = old_x.copy()
    curr_xs = old_xs.copy()
    curr_eps = old_eps.copy()
    curr_eps_p = old_eps_p.copy()
    curr_p = old_p
    curr_p_lt = old_p_lt
    curr_R = old_R
    curr_Q = old_Q
    curr_y = old_y.copy()
    curr_q = old_q
    curr_alpha_gamma = old_alpha_gamma.copy()
    curr_alpha_gamma_inf = old_alpha_gamma_inf.copy()

    curr_bounded = old_bounded
    curr_short = old_short
    curr_on_bounding = False

    deps_work = deps.copy()
    lateral = (-Ce[1, 0] * deps[0] + target_sig[1] - old_sig[1]) / (Ce[1, 1] + Ce[1, 2])
    deps_work[1] = lateral
    deps_work[2] = lateral
    elastic = False

    converged_j = False
    converged_k = False
    rnorm_j = 1e10
    rnorm_k = 1e10

    for _ in range(J_ITER_MAX):
        curr_x, curr_xs = old_x.copy(), old_xs.copy()
        curr_eps_p, curr_p, curr_p_lt = old_eps_p.copy(), old_p, old_p_lt
        curr_R, curr_Q = old_R, old_Q
        curr_y, curr_q = old_y.copy(), old_q
        curr_alpha_gamma, curr_alpha_gamma_inf = old_alpha_gamma.copy(), old_alpha_gamma_inf.copy()
        curr_bounded, curr_short, curr_on_bounding = old_bounded, old_short, False
        sig_tri = old_sig + np.dot(Ce, deps_work * MVEC)
        s_tri = deviatoric(sig_tri)
        elastic = frobenius(s_tri - old_x) - (kapo + old_R) < TOLSURF

        if elastic:
            curr_eps = old_eps + deps_work
            curr_sig = sig_tri.copy()
            curr_tangent = Ce.copy()
            converged_k = True
            rnorm_k = -1.0
        elif old_bounded and frobenius(s_tri) - kapo > TOLSURF:
            curr_on_bounding = True
            result = update_on_bounding(
                Ce,
                kapo,
                mu,
                b_st,
                Rinf_st,
                Qinf,
                Qo,
                c,
                a_param,
                ainf,
                binf,
                cinf,
                alpha_gamma_st,
                old_eps,
                old_eps_p,
                old_p,
                old_y,
                old_q,
                old_alpha_gamma_inf,
                deps_work,
                sig_tri,
                s_tri,
                has_gamma_evo,
            )
            (
                converged_k,
                rnorm_k,
                curr_eps,
                curr_eps_p,
                curr_p,
                curr_sig,
                curr_x,
                curr_R,
                curr_y,
                curr_q,
                curr_Q,
                curr_alpha_gamma,
                curr_alpha_gamma_inf,
                curr_tangent,
            ) = result
        else:
            # Only the first departure from the bounding surface needs
            # a split of the stored center into backstress components.
            work_xs = old_xs
            work_alpha_gamma = old_alpha_gamma
            if old_bounded:
                curr_bounded = False
                work_xs = old_xs.copy()
                rats = init_x_ratios(afc, afg, 1e-5)
                for i in range(nb):
                    for jj in range(6):
                        work_xs[i, jj] = rats[i] * old_x[jj]
                work_alpha_gamma = alpha_gamma_st

            result = nr_yp_core(
                Ce,
                ho,
                kapo,
                mu,
                alpha_gamma_st,
                nb,
                b,
                b_st,
                Rinf_st,
                Qinf,
                Qo,
                c,
                eta,
                a_param,
                ainf,
                binf,
                cinf,
                work_xs,
                old_eps,
                old_eps_p,
                old_p,
                old_p_lt,
                old_R,
                old_Q,
                old_y,
                old_q,
                work_alpha_gamma,
                old_alpha_gamma_inf,
                curr_short,
                deps_work,
                sig_tri,
                s_tri,
                K_ITER_MAX,
                K_ITER_TOL,
                has_gamma_evo,
            )
            (
                converged_k,
                rnorm_k,
                curr_eps,
                curr_eps_p,
                curr_p,
                curr_p_lt,
                curr_sig,
                curr_xs,
                curr_x,
                curr_R,
                curr_Q,
                curr_y,
                curr_q,
                curr_alpha_gamma,
                curr_alpha_gamma_inf,
                curr_tangent,
            ) = result

        residual = curr_sig[1] - target_sig[1]
        rnorm_j = np.linalg.norm(curr_sig[1:] - target_sig[1:])
        converged_j = rnorm_j < J_ITER_TOL

        if converged_j or not converged_k:
            break

        derivative = curr_tangent[1, 1] + curr_tangent[1, 2]
        if not np.isfinite(derivative) or abs(derivative) < np.finfo(np.float64).eps:
            break
        lateral -= residual / derivative
        deps_work[1] = lateral
        deps_work[2] = lateral

    all_converged = converged_j and converged_k

    transition_to_long = False
    # The cutback driver may defer an overshot transition, inspect the unreset
    # q, then reject this entire trial. Infinity preserves the legacy update.
    if (
        curr_short
        and all_converged
        and (curr_q - q_tr > SURF_TOL)
        and curr_q - (q_tr + SURF_TOL) <= transition_overshoot_tol
    ):
        transition_to_long = True
        if curr_bounded:
            # The plateau tracks one tangent-surface center. Split it only
            # once when leaving that phase; short-range NLK components have
            # their own history and must survive the transition unchanged.
            eps_p_small = max(1e-05, mises_eps_p(curr_eps_p))
            rats = init_x_ratios(afc, afg, eps_p_small)
            for i in range(nb):
                curr_xs[i] = rats[i] * curr_x
        curr_short = False
        curr_bounded = False
        curr_on_bounding = False
        curr_q = 0.0
        curr_y = curr_eps_p.copy()
        curr_p_lt = 0.0
        curr_Q = Qo
        curr_alpha_gamma = alpha_gamma0.copy()
        curr_alpha_gamma_inf = alpha_gamma0.copy()
        if has_gamma_evo:
            curr_alpha_gamma_inf = SR23 * (ainf + binf)
        # Preserve the attained R as the frozen softening offset. Subsequent
        # increments add the CM isotropic state function using curr_p_lt.

    return (
        all_converged,
        elastic,
        curr_sig,
        curr_x,
        curr_xs,
        curr_eps,
        curr_eps_p,
        curr_p,
        curr_p_lt,
        curr_R,
        curr_Q,
        curr_y,
        curr_q,
        curr_alpha_gamma,
        curr_alpha_gamma_inf,
        curr_tangent,
        curr_bounded,
        curr_short,
        curr_on_bounding,
        transition_to_long,
        rnorm_j,
        rnorm_k,
        deps_work,
    )


@njit(cache=True)
def increment_strain_core(
    Ce: FloatArray,
    ho: FloatArray,
    kapo: float,
    mu: float,
    nb: int,
    b: float,
    Qinf: float,
    Qo: float,
    c: float,
    eta: float,
    has_gamma_evo: bool,
    a_param: FloatArray,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    old_sig: FloatArray,
    old_x: FloatArray,
    old_xs: FloatArray,
    old_eps: FloatArray,
    old_eps_p: FloatArray,
    old_p: float,
    old_R: float,
    old_Q: float,
    old_y: FloatArray,
    old_q: float,
    old_alpha_gamma: FloatArray,
    old_alpha_gamma_inf: FloatArray,
    deps: FloatArray,
    target_sig: FloatArray,
    J_ITER_MAX: int,
    J_ITER_TOL: float,
    K_ITER_MAX: int,
    K_ITER_TOL: float,
) -> tuple[
    bool | np.bool_,
    bool,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    float,
    float,
    float,
    FloatArray,
    float,
    FloatArray,
    FloatArray,
    FloatArray,
    float | np.floating,
    float,
    FloatArray,
]:
    """Nested 1x1 solves for the multiplier and common transverse strain."""
    deps_work = deps.copy()
    lateral = (-Ce[1, 0] * deps[0] + target_sig[1] - old_sig[1]) / (Ce[1, 1] + Ce[1, 2])
    deps_work[1] = lateral
    deps_work[2] = lateral
    elastic = False
    converged_j = False
    converged_k = False
    rnorm_j = 1e10
    rnorm_k = 1e10
    curr_sig, curr_x, curr_xs = old_sig.copy(), old_x.copy(), old_xs.copy()
    curr_eps, curr_eps_p = old_eps.copy(), old_eps_p.copy()
    curr_p, curr_R, curr_Q = old_p, old_R, old_Q
    curr_y, curr_q = old_y.copy(), old_q
    curr_alpha_gamma, curr_alpha_gamma_inf = old_alpha_gamma.copy(), old_alpha_gamma_inf.copy()
    curr_tangent = Ce.copy()

    for _ in range(J_ITER_MAX):
        # Every outer candidate starts from the committed state.
        curr_x, curr_xs = old_x.copy(), old_xs.copy()
        curr_eps_p, curr_p = old_eps_p.copy(), old_p
        curr_R, curr_Q = old_R, old_Q
        curr_y, curr_q = old_y.copy(), old_q
        curr_alpha_gamma, curr_alpha_gamma_inf = old_alpha_gamma.copy(), old_alpha_gamma_inf.copy()
        curr_eps = old_eps + deps_work
        sig_tri = old_sig + Ce @ (deps_work * MVEC)
        s_tri = deviatoric(sig_tri)
        elastic = frobenius(s_tri - old_x) - (kapo + old_R) < TOLSURF
        curr_sig, curr_tangent = sig_tri.copy(), Ce.copy()
        converged_k, rnorm_k = True, -1.0
        if not elastic:
            converged_k, rnorm_k, lam, nf, Rstar, alpha_gamma_star, theta, curr_tangent = (
                scalar_return_map(
                    Ce,
                    ho,
                    kapo,
                    mu,
                    old_xs,
                    s_tri,
                    old_R,
                    old_Q,
                    b,
                    old_alpha_gamma,
                    old_alpha_gamma_inf,
                    a_param,
                    K_ITER_MAX,
                    K_ITER_TOL,
                )
            )
            if not converged_k:
                break
            curr_eps_p = old_eps_p + lam * nf
            curr_p = old_p + SR23 * lam
            curr_sig = sig_tri - 2.0 * mu * lam * nf
            for i in range(nb):
                curr_xs[i] = theta[i] * (old_xs[i] + lam * ho[i] * nf)
            curr_x = np.sum(curr_xs, axis=0)
            curr_y, curr_q, curr_Q, curr_R, curr_alpha_gamma, curr_alpha_gamma_inf = memory_correct(
                curr_eps_p,
                curr_p,
                old_y,
                old_q,
                eta,
                Qinf,
                Qo,
                c,
                b,
                ainf,
                binf,
                cinf,
                a_param,
                old_Q,
                old_alpha_gamma_inf,
                Rstar,
                alpha_gamma_star,
                has_gamma_evo,
            )
        residual = curr_sig[1] - target_sig[1]
        # Check every constrained component, although symmetry leaves one unknown.
        rnorm_j = np.linalg.norm(curr_sig[1:] - target_sig[1:])
        converged_j = rnorm_j < J_ITER_TOL
        if converged_j:
            break
        derivative = curr_tangent[1, 1] + curr_tangent[1, 2]
        if not np.isfinite(derivative) or abs(derivative) < np.finfo(np.float64).eps:
            break
        lateral -= residual / derivative
        deps_work[1] = lateral
        deps_work[2] = lateral

    return (
        converged_j and converged_k,
        elastic,
        curr_sig,
        curr_x,
        curr_xs,
        curr_eps,
        curr_eps_p,
        curr_p,
        curr_R,
        curr_Q,
        curr_y,
        curr_q,
        curr_alpha_gamma,
        curr_alpha_gamma_inf,
        curr_tangent,
        rnorm_j,
        rnorm_k,
        deps_work,
    )


@njit(cache=True)
def simulate_core(
    Ce: FloatArray,
    ho: FloatArray,
    kapo: float,
    mu: float,
    nb: int,
    b: float,
    Qinf: float,
    Qo: float,
    c: float,
    eta: float,
    has_gamma_evo: bool,
    a_param: FloatArray,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    init_sig: FloatArray,
    init_x: FloatArray,
    init_xs: FloatArray,
    init_eps: FloatArray,
    init_eps_p: FloatArray,
    init_p: float,
    init_R: float,
    init_Q: float,
    init_y: FloatArray,
    init_q: float,
    init_alpha_gamma: FloatArray,
    init_alpha_gamma_inf: FloatArray,
    deps_all: FloatArray,
    sig_target_all: FloatArray,
    J_ITER_MAX: int,
    J_ITER_TOL: float,
    K_ITER_MAX: int,
    K_ITER_TOL: float,
) -> SimulationResult:
    """Integrate a fixed CM or reduced-model history without local cutbacks.

    Output rows include the initial state. Recovery rates are returned only
    for the increments. On failure, only the completed prefix is valid.
    """
    n_steps = deps_all.shape[0] + 1

    eps_out = np.zeros((n_steps, 6), dtype=np.float64)
    sig_out = np.zeros((n_steps, 6), dtype=np.float64)
    elastic_mask = np.ones(n_steps, dtype=np.bool_)
    alpha_gamma_out = np.zeros((n_steps - 1, nb), dtype=np.float64)

    eps_out[0, :] = init_eps
    sig_out[0, :] = init_sig

    curr_sig = init_sig.copy()
    curr_x = init_x.copy()
    curr_xs = init_xs.copy()
    curr_eps = init_eps.copy()
    curr_eps_p = init_eps_p.copy()
    curr_p = init_p
    curr_R = init_R
    curr_Q = init_Q
    curr_y = init_y.copy()
    curr_q = init_q
    curr_alpha_gamma = init_alpha_gamma.copy()
    curr_alpha_gamma_inf = init_alpha_gamma_inf.copy()

    all_ok = True
    n_completed = 0
    rnorm_j_last = -1.0
    rnorm_k_last = -1.0

    for n in range(n_steps - 1):
        deps = deps_all[n, :].copy()
        target_sig = sig_target_all[n, :].copy()

        result = increment_strain_core(
            Ce,
            ho,
            kapo,
            mu,
            nb,
            b,
            Qinf,
            Qo,
            c,
            eta,
            has_gamma_evo,
            a_param,
            ainf,
            binf,
            cinf,
            curr_sig,
            curr_x,
            curr_xs,
            curr_eps,
            curr_eps_p,
            curr_p,
            curr_R,
            curr_Q,
            curr_y,
            curr_q,
            curr_alpha_gamma,
            curr_alpha_gamma_inf,
            deps,
            target_sig,
            J_ITER_MAX,
            J_ITER_TOL,
            K_ITER_MAX,
            K_ITER_TOL,
        )

        (
            converged,
            elastic,
            new_sig,
            new_x,
            new_xs,
            new_eps,
            new_eps_p,
            new_p,
            new_R,
            new_Q,
            new_y,
            new_q,
            new_alpha_gamma,
            new_alpha_gamma_inf,
            _new_tangent,
            rnorm_j,
            rnorm_k,
            _deps_work,
        ) = result

        rnorm_j_last, rnorm_k_last = rnorm_j, rnorm_k
        if (
            not converged
            or not np.all(np.isfinite(new_sig))
            or not np.all(np.isfinite(new_alpha_gamma))
            or not np.all(np.isfinite(new_alpha_gamma_inf))
            or not np.all(np.isfinite(new_xs))
            or not np.all(np.isfinite(new_x))
            or not np.all(np.isfinite(new_eps))
            or not np.all(np.isfinite(new_eps_p))
            or not np.all(np.isfinite(new_y))
            or not np.isfinite(new_q)
            or not np.isfinite(new_Q)
            or not np.isfinite(new_R)
            or kapo + new_R <= 0.0
            or not np.isfinite(new_p)
            or new_p < curr_p - 1e-12
        ):
            all_ok = False
            n_completed = n
            break

        curr_sig = new_sig
        curr_x = new_x
        curr_xs = new_xs
        curr_eps = new_eps
        curr_eps_p = new_eps_p
        curr_p = new_p
        curr_R = new_R
        curr_Q = new_Q
        curr_y = new_y
        curr_q = new_q
        curr_alpha_gamma = new_alpha_gamma
        curr_alpha_gamma_inf = new_alpha_gamma_inf

        eps_out[n + 1, :] = new_eps
        sig_out[n + 1, :] = new_sig
        elastic_mask[n + 1] = elastic
        alpha_gamma_out[n, :] = new_alpha_gamma

        n_completed = n + 1

    return (
        all_ok,
        n_completed,
        eps_out,
        sig_out,
        elastic_mask,
        alpha_gamma_out,
        rnorm_j_last,
        rnorm_k_last,
    )


@njit(cache=True)
def simulate_core_yp(
    Ce: FloatArray,
    ho: FloatArray,
    afc: FloatArray,
    afg: FloatArray,
    kapo: float,
    mu: float,
    alpha_gamma0: FloatArray,
    alpha_gamma_st: FloatArray,
    nb: int,
    b: float,
    b_st: float,
    Rinf_st: float,
    Qinf: float,
    Qo: float,
    c: float,
    eta: float,
    a_param: FloatArray,
    ainf: FloatArray,
    binf: FloatArray,
    cinf: FloatArray,
    q_tr: float,
    has_gamma_evo: bool,
    init_sig: FloatArray,
    init_x: FloatArray,
    init_xs: FloatArray,
    init_eps: FloatArray,
    init_eps_p: FloatArray,
    init_p: float,
    init_p_lt: float,
    init_R: float,
    init_Q: float,
    init_y: FloatArray,
    init_q: float,
    init_alpha_gamma: FloatArray,
    init_alpha_gamma_inf: FloatArray,
    init_bounded: bool,
    init_short: bool,
    deps_all: FloatArray,
    sig_target_all: FloatArray,
    J_ITER_MAX: int,
    J_ITER_TOL: float,
    K_ITER_MAX: int,
    K_ITER_TOL: float,
    SURF_TOL: float,
) -> SimulationResult:
    """Integrate a fixed YP history, accepting transitions at grid points."""
    n_steps = deps_all.shape[0] + 1

    eps_out = np.zeros((n_steps, 6), dtype=np.float64)
    sig_out = np.zeros((n_steps, 6), dtype=np.float64)
    elastic_mask = np.ones(n_steps, dtype=np.bool_)
    alpha_gamma_out = np.zeros((n_steps - 1, nb), dtype=np.float64)

    eps_out[0, :] = init_eps
    sig_out[0, :] = init_sig

    curr_sig = init_sig.copy()
    curr_x = init_x.copy()
    curr_xs = init_xs.copy()
    curr_eps = init_eps.copy()
    curr_eps_p = init_eps_p.copy()
    curr_p = init_p
    curr_p_lt = init_p_lt
    curr_R = init_R
    curr_Q = init_Q
    curr_y = init_y.copy()
    curr_q = init_q
    curr_alpha_gamma = init_alpha_gamma.copy()
    curr_alpha_gamma_inf = init_alpha_gamma_inf.copy()
    curr_tangent = Ce.copy()

    curr_bounded = init_bounded
    curr_short = init_short

    all_ok = True
    n_completed = 0
    rnorm_j_last = -1.0
    rnorm_k_last = -1.0

    for n in range(n_steps - 1):
        deps = deps_all[n, :].copy()
        target_sig = sig_target_all[n, :].copy()

        result = increment_strain_yp_core(
            Ce,
            ho,
            afc,
            afg,
            kapo,
            mu,
            alpha_gamma0,
            alpha_gamma_st,
            nb,
            b,
            b_st,
            Rinf_st,
            Qinf,
            Qo,
            c,
            eta,
            a_param,
            ainf,
            binf,
            cinf,
            q_tr,
            has_gamma_evo,
            curr_sig,
            curr_x,
            curr_xs,
            curr_eps,
            curr_eps_p,
            curr_p,
            curr_p_lt,
            curr_R,
            curr_Q,
            curr_y,
            curr_q,
            curr_alpha_gamma,
            curr_alpha_gamma_inf,
            curr_bounded,
            curr_short,
            deps,
            target_sig,
            curr_tangent,
            J_ITER_MAX,
            J_ITER_TOL,
            K_ITER_MAX,
            K_ITER_TOL,
            SURF_TOL,
        )

        (
            converged,
            elastic,
            new_sig,
            new_x,
            new_xs,
            new_eps,
            new_eps_p,
            new_p,
            new_p_lt,
            new_R,
            new_Q,
            new_y,
            new_q,
            new_alpha_gamma,
            new_alpha_gamma_inf,
            new_tangent,
            new_bounded,
            new_short,
            _new_on_bounding,
            _transition_to_long,
            rnorm_j,
            rnorm_k,
            _deps_work,
        ) = result

        rnorm_j_last, rnorm_k_last = rnorm_j, rnorm_k
        if (
            not converged
            or not np.all(np.isfinite(new_sig))
            or not np.all(np.isfinite(new_alpha_gamma))
            or not np.all(np.isfinite(new_alpha_gamma_inf))
            or not np.all(np.isfinite(new_xs))
            or not np.all(np.isfinite(new_x))
            or not np.all(np.isfinite(new_eps))
            or not np.all(np.isfinite(new_eps_p))
            or not np.all(np.isfinite(new_y))
            or not np.isfinite(new_q)
            or not np.isfinite(new_Q)
            or not np.isfinite(new_R)
            or kapo + new_R <= 0.0
            or not np.isfinite(new_p)
            or not np.isfinite(new_p_lt)
            or new_p < curr_p - 1e-12
        ):
            all_ok = False
            n_completed = n
            break

        curr_sig = new_sig
        curr_x = new_x
        curr_xs = new_xs
        curr_eps = new_eps
        curr_eps_p = new_eps_p
        curr_p = new_p
        curr_p_lt = new_p_lt
        curr_R = new_R
        curr_Q = new_Q
        curr_y = new_y
        curr_q = new_q
        curr_alpha_gamma = new_alpha_gamma
        curr_alpha_gamma_inf = new_alpha_gamma_inf
        curr_tangent = new_tangent

        curr_bounded = new_bounded
        curr_short = new_short

        eps_out[n + 1, :] = new_eps
        sig_out[n + 1, :] = new_sig
        elastic_mask[n + 1] = elastic
        alpha_gamma_out[n, :] = new_alpha_gamma

        n_completed = n + 1

    return (
        all_ok,
        n_completed,
        eps_out,
        sig_out,
        elastic_mask,
        alpha_gamma_out,
        rnorm_j_last,
        rnorm_k_last,
    )
