"""Simulation, normalized fitting errors, and ordered history dispatch."""

from __future__ import annotations

import multiprocessing as mp
import time
from argparse import Namespace
from collections.abc import Iterable
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from j2rin import config as cfg

from . import cutback
from .errors import normalized_integral_error
from .kernels import SimulationResult, simulate_core, simulate_core_yp
from .mat import NLK

if TYPE_CHECKING:
    from j2rin.common.reader import History

RETRY_LIMIT = 5
DSD_INCREMENT = 0.111


class Simulator:
    """Simulate one prescribed uniaxial strain history and score its response.

    Args:
        M: Material with all stresses and moduli in the observation units.
        H: Sampled history. Its strain, stress and ramp columns are read
            without mutation. The initial prediction and observation are
            set to the virgin origin on private copies.
        args: Simulation or calibration options from the command-line parser.
        autoex: Run :meth:`objective` immediately when true.
        silent: Suppress per-history status output.

    Attributes:
        simulated: True only for a completed, finite integration.
        ns: Number of returned observations including the initial point.
        eps: Total strain array of shape (ns, 6), using tensor shear.
        sig: Stress array of shape (ns, 6), with axial stress first.
        gam_vals: Recovery rates with shape (ns - 1, M.nb).
        error: Dimensionless path error, infinite on failure or zero measured
            energy. A strain-only history can succeed without a finite score.
        failure_reason: Solver failure diagnostic, or None on success.
    """

    def __init__(
        self,
        M: NLK,
        H: History,
        args: Namespace | SimpleNamespace,
        autoex: bool = False,
        silent: bool = False,
    ) -> None:
        """Initialize private result arrays and optionally integrate the history."""
        self.M = M
        self.H = H
        self.args = args
        self.calibration_mode = args.calibration_mode
        self.silent = silent
        self.attempt = 0
        self.attempt_limit = RETRY_LIMIT
        self.dsd_init = args.dsd
        self.simulated = False
        self.runtime = 0.0
        self.failure_reason = None
        if autoex:
            self.objective()
        else:
            self._reset_results()

    @property
    def dsd(self) -> float:
        """Sampling density for the current legacy retry attempt."""
        return self.dsd_init + DSD_INCREMENT * self.attempt

    def _reset_results(self) -> None:
        """Load a fresh observation grid without mutating the shared history."""
        frame = self.H.df_slimmer
        if frame.empty or not frame.index.is_unique:
            raise ValueError("Simulation history must have nonempty, unique row indices")
        values = frame[["e", "s"]].to_numpy(dtype=float)
        if not np.all(np.isfinite(values[:, 0])):
            raise ValueError("Simulation history strain must be finite")
        if getattr(self.H, "dummy_history", False):
            self.s11_exp = np.zeros(len(frame))
        else:
            if not np.all(np.isfinite(values[:, 1])):
                raise ValueError("Measured history stress must be finite")
            self.s11_exp = values[:, 1].copy()
        self.e11 = values[:, 0].copy()
        self.e11[0] = self.s11_exp[0] = 0.0
        self.ns = 1
        self.eps = np.zeros((len(frame), 6))
        self.sig = np.zeros_like(self.eps)
        self.s11 = self.sig[:, 0]
        self.elastic_mask = np.ones(len(frame), dtype=bool)
        self.error_mask = np.zeros(len(frame), dtype=bool)
        self.gam_vals = np.empty((0, self.M.nb))
        self.error = np.inf
        self.cutback_diagnostics = None

    def _solve(self) -> SimulationResult:
        """Optionally refine constitutive increments without changing score grids.

        Intermediate prescribed strains are linear on each observed segment.
        Only original observation nodes enter the objective and its masks.
        The opt-in study control defaults to the established one-step path.
        """
        factor = getattr(self.args, "integration_substeps", 1)
        if not isinstance(factor, (int, np.integer)) or factor < 1:
            raise ValueError("integration_substeps must be a positive integer")
        if factor == 1:
            return self._solve_core()
        original = self.e11
        fractions = np.arange(factor) / factor
        interior = (
            original[:-1, None] * (1 - fractions)[None, :] + original[1:, None] * fractions[None, :]
        ).ravel()
        self.e11 = np.r_[interior, original[-1]]
        try:
            ok, completed, eps, sig, elastic, gamma, rj, rk = self._solve_core()
        finally:
            self.e11 = original
        # A scored interval is elastic only if every internal increment was.
        coarse_elastic = np.r_[elastic[0], elastic[1:].reshape(-1, factor).all(axis=1)]
        return (
            ok,
            completed // factor,
            eps[::factor].copy(),
            sig[::factor].copy(),
            coarse_elastic,
            gamma[factor - 1 :: factor].copy(),
            rj,
            rk,
        )

    def _solve_core(self) -> SimulationResult:
        """Dispatch the selected driver with a virgin state on the current grid."""
        M = self.M
        if getattr(self.args, "cutback", True):
            result, self.cutback_diagnostics = cutback.solve(M, self.e11, self.args)
            return result
        zero = np.zeros(6)
        zero_nb = np.zeros(M.nb)
        eps = np.zeros((len(self.e11), 6))
        eps[:, 0] = self.e11
        deps = np.ascontiguousarray(np.diff(eps, axis=0))
        stress_target = np.zeros_like(eps)
        initial_xs = np.zeros((M.nb, 6))
        has_gamma_evolution = hasattr(M, "a")
        a = getattr(M, "a", zero_nb)
        ainf = getattr(M, "ainf", M.afgo)
        binf = getattr(M, "binf", zero_nb)
        cinf = getattr(M, "cinf", zero_nb)
        initial_alpha_gamma_inf = np.sqrt(2.0 / 3.0) * (ainf + binf)
        b, Qinf, Qo, c, eta = (getattr(M, key, 0.0) for key in ("b", "Qinf", "Qo", "c", "eta"))
        if hasattr(M, "q_tr"):
            return simulate_core_yp(
                M.Ce,
                M.ho,
                M.afc,
                M.afgo,
                M.kapo,
                M.mu,
                M.alpha_gamma0,
                M.alpha_gamma_st,
                M.nb,
                b,
                M.b_st,
                M.Rinf_st,
                Qinf,
                Qo,
                c,
                eta,
                a,
                ainf,
                binf,
                cinf,
                M.q_tr,
                has_gamma_evolution,
                zero,
                zero,
                initial_xs,
                zero,
                zero,
                0.0,
                0.0,
                0.0,
                Qo,
                zero,
                0.0,
                M.alpha_gamma0,
                initial_alpha_gamma_inf,
                True,
                True,
                deps,
                stress_target,
                getattr(self.args, "j_iter_max", cfg.J_ITER_MAX),
                getattr(self.args, "j_iter_tol", cfg.J_ITER_TOL),
                getattr(self.args, "k_iter_max", cfg.K_ITER_MAX),
                getattr(self.args, "k_iter_tol", cfg.K_ITER_TOL),
                getattr(self.args, "surf_tol", cfg.SURF_TOL),
            )
        return simulate_core(
            M.Ce,
            M.ho,
            M.kapo,
            M.mu,
            M.nb,
            b,
            Qinf,
            Qo,
            c,
            eta,
            has_gamma_evolution,
            a,
            ainf,
            binf,
            cinf,
            zero,
            zero,
            initial_xs,
            zero,
            zero,
            0.0,
            0.0,
            Qo,
            zero,
            0.0,
            M.alpha_gamma0,
            initial_alpha_gamma_inf,
            deps,
            stress_target,
            getattr(self.args, "j_iter_max", cfg.J_ITER_MAX),
            getattr(self.args, "j_iter_tol", cfg.J_ITER_TOL),
            getattr(self.args, "k_iter_max", cfg.K_ITER_MAX),
            getattr(self.args, "k_iter_tol", cfg.K_ITER_TOL),
        )

    def simulate(self) -> None:
        """Integrate once and score the completed response in place.

        A successful call is idempotent. On failure only completed observation
        nodes are retained and the error is infinite. Retry sampling, if
        requested, is handled by :meth:`objective`.
        """
        if self.simulated:
            return
        self._reset_results()
        start = time.perf_counter()
        self.failure_reason = None
        try:
            ok, completed, eps, sig, elastic, alpha_gamma, rj, rk = self._solve()
            self.ns = int(completed) + 1
            if self.cutback_diagnostics is not None:
                self.cutback_diagnostics["completed_observation_intervals"] = int(completed)
            self.eps, self.sig = eps[: self.ns], sig[: self.ns]
            self.elastic_mask = elastic[: self.ns]
            self.gam_vals = alpha_gamma[: max(0, self.ns - 1)] * (1.5**0.5)
            self.simulated = bool(
                ok
                and self.ns == len(self.e11)
                and np.all(np.isfinite(self.sig))
                and np.all(np.isfinite(self.eps))
                and np.all(np.isfinite(self.gam_vals))
            )
            if not self.simulated:
                self.failure_reason = (
                    f"Return mapping failed after {completed} increments (residuals {rj:g}, {rk:g})"
                )
                if self.cutback_diagnostics is not None:
                    self.failure_reason += f"; {self.cutback_diagnostics['termination']}"
        except (
            np.linalg.LinAlgError,
            FloatingPointError,
            ZeroDivisionError,
            OverflowError,
        ) as exc:
            self.simulated = False
            self.failure_reason = str(exc)
            self.ns = 1
            self.eps = self.eps[:1]
            self.sig = self.sig[:1]
            self.elastic_mask = self.elastic_mask[:1]
        self.runtime += time.perf_counter() - start
        self._score()

    def objective(self) -> float:
        """Return the normalized error, applying the configured recovery policy.

        Local cutbacks preserve the observation grid. The legacy fallback
        resamples a private copy after failure unless sampling is disabled
        or the protocol is fixed.
        """
        if not self.simulated:
            self.simulate()
        while (
            not self.simulated
            and self.attempt < self.attempt_limit
            and not getattr(self.args, "no_sample", False)
            and not getattr(self.args, "fixed_protocol", False)
            and not getattr(self.args, "cutback", True)
        ):
            if self.attempt == 0:
                self.H = deepcopy(self.H)
            self.attempt += 1
            self.H.revise_sample(dsd=self.dsd)
            self.simulate()
        if not self.silent and not self.calibration_mode:
            status = "complete" if self.simulated else self.failure_reason
            score = "not scored" if getattr(self.H, "dummy_history", False) else f"{self.error:.7g}"
            print(f"{self.H.key}: {status}; {self.ns} points; error={score}; {self.runtime:.2f}s")
        return self.error

    def _score(self) -> None:
        """Apply masks and point weights on the completed observation grid."""
        self.e11 = self.e11[: self.ns]
        self.s11_exp = self.s11_exp[: self.ns]
        self.s11 = self.sig[:, 0]
        self.error_mask = np.asarray(self.H.idxr_error[: self.ns], dtype=bool).copy()
        if self.args.omit_elastic_from_error:
            self.error_mask &= ~self.elastic_mask
        ignore_weights = getattr(self.H, "ignore_weights", False) or getattr(
            self.args, "ignore_weights", False
        )
        self.point_weights = (
            np.ones(self.ns)
            if ignore_weights
            else np.asarray(self.H.weight_array[: self.ns], dtype=float).copy()
        )
        if np.any(self.point_weights < 0) or not np.all(np.isfinite(self.point_weights)):
            raise ValueError("History weights must be finite and nonnegative")
        mask = self.error_mask
        if self.simulated:
            selected = (
                self.e11[mask],
                self.s11_exp[mask],
                self.s11[mask],
                self.H.df_slimmer["r"].to_numpy()[: self.ns][mask],
            )
            self.error = normalized_integral_error(*selected, self.point_weights[mask])
        self.error_string = f"{self.error * 100:.7g}%"

    def dataframe_1(self) -> pd.DataFrame:
        """Attach predictions to the original sampled rows, preserving their index."""
        frame = self.H.df_slim.copy()
        for column in ("elastic", "simulated", "in error"):
            frame[column] = False
        frame["e_sim"] = frame["s_sim"] = np.nan
        rows = self.H.df_slimmer.index[: self.ns]
        frame.loc[rows, "elastic"] = self.elastic_mask
        frame.loc[rows, "simulated"] = True
        frame.loc[rows, "in error"] = self.error_mask
        frame.loc[rows, "e_sim"] = self.e11
        frame.loc[rows, "s_sim"] = self.s11
        return frame

    def dataframes_exp_and_sim(self) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        """Return observed and predicted frames grouped by their scoring masks.

        The observed mapping includes references to the history frames.
        The predicted mapping is built from the completed strain and stress.
        """
        observed = {
            "simulated": self.H.df_slimmer,
            "not simulated": self.H.df_no_sim,
            "simulated; cycle in error": self.H.df_slimmer.loc[self.H.idxr_error],
            "simulated; cycle not in error": self.H.df_slimmer.loc[~self.H.idxr_error],
        }
        frame = pd.DataFrame({"e": self.e11, "s": self.s11})
        predicted = {
            "all": frame,
            "point in error": frame.loc[self.error_mask],
            "point not in error": frame.loc[~self.error_mask],
        }
        return observed, predicted


def _simulate_history(task: tuple[NLK, History, Namespace]) -> Simulator:
    material, history, args = task
    return Simulator(material, history, args, autoex=True, silent=args.silent_simulator)


def simulate_histories(
    material: NLK, histories: Iterable[History], args: Namespace
) -> list[Simulator]:
    """Simulate histories in input order, optionally with spawned processes.

    Args:
        material: Shared read-only material model.
        histories: Iterable of sampled histories in compatible stress units.
        args: Simulation options including ``n_cpu`` and ``silent_simulator``.

    Returns:
        One :class:`Simulator` per history in input order. Inspect each
        ``simulated`` flag before using its predictions.
    """
    tasks = [(material, history, args) for history in histories]
    workers = min(args.n_cpu, len(tasks))
    if workers <= 1:
        return [_simulate_history(task) for task in tasks]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_simulate_history, tasks)
