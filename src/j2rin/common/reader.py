"""Read experimental histories and build the simulation and scoring grids."""

from __future__ import annotations

import warnings
from argparse import Namespace
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, BinaryIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from j2rin import config
from j2rin.common.controls import load_controls
from j2rin.common.history_aliases import load_aliases

# Dataset file conventions
CSV_SUFFIX = ".csv"
ARCHIVE_SUFFIX = ".zip"
TEMPORARY_PREFIX = "~"
AUDIT_DIRECTORY = "_origin_audit"
README_KEY = "readme"
HistorySource = tuple[Path, str | None]


# Fixed sampling conventions
FIND_PEAK_PROMINENCE = 0.002
RELATIVE_PROXIMITY_THRESHOLD = 9
DUMMY_REFINEMENT_STRAIN = 0.005
# The final ramp caps the multiplier at 10 even for excursions over 50%.
DUMMY_DENSITIES = ((0.70, 20), (0.50, 15), (0.30, 10), (0.20, 8), (0.10, 6), (0.05, 3))
INITIAL_RAMP_REFINEMENT_STRAIN = 0.08
MEASURED_DENSITIES = ((0.10, 0.4, 1.4), (0.057, 0.5, 1.25), (0.038, 0.6, 1.15))


def f_density(strain_range_in_percent: float) -> float:
    """Return the empirical ramp density for a nonnegative strain range in percent."""
    if strain_range_in_percent < 0 or not np.isfinite(strain_range_in_percent):
        raise ValueError("Strain range must be finite and nonnegative")
    return 41.523 - 29.344 * np.exp(-0.150 * strain_range_in_percent)


def cycle_index_from_ramp_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the zero-based cycle count, two successive ramps per cycle."""
    df = df.copy()
    df["N"] = df["r"].astype(int) // 2
    return df


def build_ramp_column(
    x: np.ndarray, return_idx_peaks: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Infer ramp numbers from prominent maxima and minima of strain.

    Args:
        x: One-dimensional finite true strain in acquisition order.
        return_idx_peaks: Include the indices of detected turning points.

    Returns:
        Integer ramp numbers aligned with x and, if requested, turning point
        indices. Each interior peak starts a new ramp. The endpoints do not.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Ramp detection requires a finite one-dimensional strain vector")
    maxima, _ = find_peaks(x, prominence=FIND_PEAK_PROMINENCE)
    minima, _ = find_peaks(-x, prominence=FIND_PEAK_PROMINENCE)
    peaks = np.sort(np.concatenate((maxima, minima)))
    changes = np.zeros_like(x, dtype=int)
    changes[peaks] = 1
    ramps = np.cumsum(changes)
    return (ramps, peaks) if return_idx_peaks else ramps


@contextmanager
def _open_history(source: HistorySource) -> Iterator[IO[bytes]]:
    """Close both the source archive and the selected member after reading."""
    path, member = source
    if member is None:
        with path.open("rb") as stream:
            yield stream
    else:
        with ZipFile(path) as archive, archive.open(member) as stream:
            yield stream


def _same_history(left: HistorySource, right: HistorySource) -> bool:
    """Compare original bytes without materializing two large CSVs in memory."""
    block_size = 1024 * 1024
    with _open_history(left) as a, _open_history(right) as b:
        while True:
            block = a.read(block_size)
            if block != b.read(block_size):
                return False
            if not block:
                return True


def history_sources(
    folder: str | Path, aliases_path: str | Path | tuple[Path, str] | None = None
) -> dict[str, HistorySource]:
    """Index ordered CSV histories and ZIP members by exact specimen key.

    Args:
        folder: Directory containing CSV and ZIP files.
        aliases_path: Optional alias mapping file or archive member.

    Returns:
        History keys mapped to a file path and optional ZIP member. A loose CSV
        and its byte-identical archived copy contribute one history. The origin
        audit directory, temporary files and README records are excluded.

    Raises:
        ValueError: Duplicate keys conflict or aliases collide.
    """
    sources: dict[str, HistorySource] = {}
    for path in sorted(Path(folder).iterdir()):
        if not path.is_file() or path.name.startswith(TEMPORARY_PREFIX):
            continue
        if path.suffix.lower() == CSV_SUFFIX:
            entries = [(path.stem, None)]
        elif path.suffix.lower() == ARCHIVE_SUFFIX:
            with ZipFile(path) as archive:
                entries = [
                    (Path(name).stem, name)
                    for name in archive.namelist()
                    if not name.endswith("/")
                    and Path(name).suffix.lower() == CSV_SUFFIX
                    and not Path(name).name.startswith(TEMPORARY_PREFIX)
                    and AUDIT_DIRECTORY not in Path(name).parts
                ]
                if len(set(entries)) != len(entries):
                    raise ValueError(f"Duplicate history member in {path}")
        else:
            continue
        for key, member in entries:
            if key.lower() == README_KEY:
                continue
            if key in sources:
                existing = sources[key]
                if (existing[1] is None) != (member is None) and _same_history(
                    existing, (path, member)
                ):
                    continue
                raise ValueError(f"Duplicate history key {key!r} in {folder}")
            sources[key] = (path, member)
    if aliases_path is not None:
        aliases = load_aliases(aliases_path)
        renamed = {}
        labels = set()
        for key, source in sources.items():
            label = aliases.get(key, key)
            if label.casefold() in labels:
                raise ValueError(f"Alias collides with history key {label!r}")
            labels.add(label.casefold())
            renamed[label] = source
        return renamed
    return sources


def read_curve_csv(
    source: Path | BinaryIO, *, label: str | None = None, comment: str | None = None
) -> pd.DataFrame:
    """Read a measurement or solver table without discarding duplicate columns.

    Args:
        source: CSV path, single-member ZIP path or seekable binary stream.
        label: Diagnostic name for a stream, including its archive member.
        comment: Optional single character introducing a comment.

    Returns:
        A new DataFrame in acquisition order with the original named columns.

    Raises:
        ValueError: Repeated names or inconsistent fields make the data ambiguous.
    """
    name = label or str(source)
    try:
        with warnings.catch_warnings():
            # An extra field can otherwise silently turn the first column
            # into an index and shift every measured quantity one place.
            warnings.simplefilter("error", pd.errors.ParserWarning)
            frame = pd.read_csv(source, comment=comment, index_col=False)
        # pandas disambiguates a repeated label e.g. s as s.1. Consult the raw
        # header only for those candidates. A literal s.1 is perfectly valid.
        if any(column.rpartition(".")[2].isdigit() and "." in column for column in frame):
            if not isinstance(source, Path):
                source.seek(0)
            header = pd.read_csv(
                source, comment=comment, header=None, nrows=1, dtype=str, keep_default_na=False
            ).iloc[0]
            duplicates = [key for key, count in Counter(header).items() if key and count > 1]
            if duplicates:
                raise ValueError(f"Repeated CSV column names {duplicates!r}")
    except (pd.errors.ParserWarning, ValueError) as exc:
        raise ValueError(f"Invalid CSV in {name}: {exc}") from exc
    return frame


def read_history(source: HistorySource) -> pd.DataFrame:
    """Load a raw CSV as a new frame, treating hash-prefixed lines as comments."""
    with _open_history(source) as stream:
        path, member = source
        return read_curve_csv(
            stream, label=f"{path}/{member}" if member else str(path), comment="#"
        )


class History:
    """Hold the experimental and simulated grids for one uniaxial history.

    Args:
        key: History name, including any selected display alias.
        args: Resolved workflow namespace specifying dataset, model and sampling options.
        counter: Position in the selection, starting at zero.
        source: Optional pre-indexed source from ``history_sources``.
        silent: Suppress progress while retaining validation warnings.

    Attributes:
        df_full: Processed dense grid. The columns are time in seconds (or row
            index), true strain, true stress in ksi, ramp and cycle index.
        df_slim: Sampled grid before final simulation exclusions.
        df_slimmer: Selected simulation points in acquisition order.
        idxr_error: Boolean mask of points eligible for scoring on that grid.
        weight_array: Nonnegative point weights aligned with ``df_slimmer``.

    Raises:
        ValueError: Invalid columns, sampling inputs or an empty simulation range.
    """

    def __init__(
        self,
        key: str,
        args: Namespace,
        counter: int = 0,
        source: HistorySource | None = None,
        *,
        controls: dict | None = None,
        silent: bool = True,
    ) -> None:
        """Load one specimen and prepare the observed, sampled and scored grids."""
        self._silent = silent
        self.folderpath = Path(args.data_folder_path)
        self.key = key
        self.counter = counter
        if source is None:
            sources = history_sources(self.folderpath, getattr(args, "history_aliases", None))
            if key not in sources:
                raise ValueError(f"History {key!r} not found in {self.folderpath}")
            source = sources[key]
        self.source = source
        self.df_full = read_history(source)
        # Display aliases everywhere, but apply the original specimen's controls.
        self.control_key = Path(source[1]).stem if source[1] is not None else source[0].stem
        if len(self.df_full) < 2:
            raise ValueError(f"History {key!r} requires at least two data points")
        self.data_folder: str = args.data_folder
        self.mknb: str = args.mknb
        self.extra_ramps = args.extra_ramps

        self.dsd_init: float = args.dsd
        if not np.isfinite(self.dsd_init) or self.dsd_init <= 0:
            raise ValueError("Sampling density must be finite and positive")
        self.ignore_weights: bool = args.ignore_weights
        self.ignore_exclusions: bool = args.ignore_exclusions
        self.calibration_mode: bool = args.calibration_mode

        self._column_checks()
        self._format()
        self._check_dummy_history()
        if controls is None:
            controls = load_controls(
                getattr(args, "controls", None), self.data_folder, self.mknb, self.extra_ramps
            )
        self._check_for_exclusions(controls)

        if self.dummy_history:
            if args.no_sample:
                raise ValueError(f"History {key!r} requires interpolation. Remove --no_sample.")
            self._turning_points = self.df_full
            self.df_full = self._sample_dummy()
            self.df_slim = self.df_full.copy()
        elif not args.no_sample:
            self._pre_sample_1_force_mono()
            self._interp_uniformly()
            self._sample()
        else:
            self.df_slim = self.df_full.copy()

        self._reduce_sample()
        # Report this once at input, rather than on every optimizer evaluation.
        strain, stress = self.df_slimmer[["e", "s"]].iloc[0]
        if strain != 0 or (not self.dummy_history and stress != 0):
            observed = f"strain={strain:g}"
            if not self.dummy_history:
                observed += f", stress={stress:g}"
            warnings.warn(
                f"History {key!r} starts at {observed}. The virgin-state solver uses "
                "zero strain and stress at the first point and leaves later samples unchanged. "
                "Check the origin before interpreting the response.",
                stacklevel=2,
            )

    def _column_checks(self) -> None:
        """Select the highest priority column for each quantity and validate its values."""
        for attr, primary, fallbacks in (
            ("tc", config.TC, config.TC_FALLBACKS),
            ("xc", config.XC, config.XC_FALLBACKS),
            ("yc", config.YC, config.YC_FALLBACKS),
        ):
            candidates = (name for name in (primary, *fallbacks) if name in self.df_full)
            setattr(self, attr, next(candidates, primary))
        if self.xc not in self.df_full:
            raise ValueError(f"History {self.key!r} has no strain column")
        self.no_time_col = self.tc not in self.df_full
        if self.no_time_col:
            self.df_full[self.tc] = np.arange(len(self.df_full), dtype=float)
        self.dummy_history = self.yc not in self.df_full
        if self.dummy_history:
            self.df_full[self.yc] = np.nan
        for name in (self.xc, self.tc, self.yc):
            if pd.api.types.is_bool_dtype(self.df_full[name]):
                raise ValueError(f"History {self.key!r} has boolean {name!r} values")
            try:
                self.df_full[name] = pd.to_numeric(self.df_full[name], errors="raise")
            except (TypeError, ValueError) as error:
                raise ValueError(f"History {self.key!r} has nonnumeric {name!r} values") from error
            if name == self.yc and self.df_full[name].isna().all():
                self.dummy_history = True
            elif not np.isfinite(self.df_full[name]).all():
                raise ValueError(f"History {self.key!r} has non-finite {name!r} values")
        if config.RC not in self.df_full:
            self.df_full[config.RC] = build_ramp_column(self.df_full[self.xc].to_numpy())
            if not self._silent:
                print(
                    f"{self.key}: inferred ramp indices from strain peaks. Inspect before calibration."
                )
        if pd.api.types.is_bool_dtype(self.df_full[config.RC]):
            raise ValueError(f"History {self.key!r} has boolean ramp indices")
        try:
            ramps = self.df_full[config.RC].to_numpy(dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"History {self.key!r} has nonnumeric ramp indices") from error
        if (
            not np.isfinite(ramps).all()
            or np.any(ramps < 0)
            or np.any(ramps >= 2**63)
            or np.any(ramps != np.floor(ramps))
            or np.any(np.diff(ramps) < 0)
        ):
            raise ValueError(
                f"History {self.key!r} requires nonnegative, nondecreasing integer ramp indices"
            )

    def _format(self) -> None:
        """Canonicalize the selected columns, retaining the first sample at each time."""
        # Select before renaming so a fallback label cannot duplicate a primary column.
        self.df_full = self.df_full.loc[:, [self.tc, self.xc, self.yc, config.RC]].copy()
        self.df_full.columns = ["t", "e", "s", "r"]
        if not self.no_time_col:
            if not self.df_full["t"].is_monotonic_increasing:
                warnings.warn(
                    f"History {self.key!r} contains decreasing times. "
                    "Measured samples retain their original row order.",
                    stacklevel=3,
                )
            duplicates = self.df_full["t"].duplicated()
            if duplicates.any():
                warnings.warn(
                    f"History {self.key!r} retains the first observation at each time. "
                    f"Repeated timestamps removed: {duplicates.sum()}.",
                    stacklevel=3,
                )
                self.df_full = self.df_full.loc[~duplicates].reset_index(drop=True)
                if len(self.df_full) < 2:
                    raise ValueError(f"History {self.key!r} requires at least two distinct times")

        initial_time = self.df_full["t"].iloc[0]
        if initial_time != 0:
            self.df_full["t"] = self.df_full["t"].astype(float) - initial_time
            if not np.isfinite(self.df_full["t"]).all():
                raise ValueError(f"History {self.key!r} time offset exceeds floating-point range")

        self.df_full["r"] = self.df_full["r"].astype(int)
        self.df_full = cycle_index_from_ramp_index(self.df_full)

    def _check_dummy_history(self) -> None:
        """Validate the time and ramp inputs required by turning-point interpolation."""
        constant_stress = self.df_full["s"].nunique() == 1
        self.dummy_history = self.dummy_history or constant_stress
        if not self.dummy_history:
            return
        if self.calibration_mode:
            raise ValueError(f"Dummy history {self.key!r} cannot be used for calibration")
        if not self.df_full["t"].is_monotonic_increasing:
            raise ValueError(f"Dummy history {self.key!r} requires increasing times")
        ramps = self.df_full["r"].to_numpy()
        if np.any(np.diff(ramps) > 1):
            raise ValueError(f"Dummy history {self.key!r} requires consecutive ramp indices")
        if constant_stress and (ramps[-2] != ramps[-1] or np.any(np.diff(ramps[:-1]) != 1)):
            raise ValueError(
                f"Constant-stress dummy history {self.key!r} must repeat only the final ramp index"
            )

    def _check_for_exclusions(self, controls: dict[str, Any]) -> None:
        """Keep simulation limits, error exclusions, and ramp weights distinct."""
        exclusion = controls.get("exclusions", {}).get(self.control_key, {})
        self.no_sims = exclusion.get("sim")
        self.no_errors = exclusion.get("err")
        limits = self.no_sims or {}
        errors = self.no_errors or {}
        self.r_max, self.N_max = limits.get("rmax"), limits.get("Nmax")
        self.r_no_err, self.N_no_err = errors.get("r"), errors.get("N")
        self.weights = controls.get("weights", {}).get(self.control_key)

    def _sample_dummy(self, dsd: float | None = None) -> pd.DataFrame:
        """Interpolate the original turning points, refining near each reversal."""
        df = self._turning_points
        dsd = self.dsd_init if dsd is None else dsd
        t_data, r_data = [], []
        # A reversal belongs to the next ramp. The last ramp includes its endpoint.
        starts = np.flatnonzero(~df["r"].duplicated())
        ends = np.r_[starts[1:], len(df) - 1]
        strain, time = df["e"].to_numpy(), df["t"].to_numpy()
        for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
            final = i == len(starts) - 1
            excursion = abs(strain[end] - strain[start])
            factor = next((f for lower, f in DUMMY_DENSITIES if excursion >= lower), 1)
            if final:
                factor = min(factor, 10)
            count = max(2, int(f_density(excursion * 100) * dsd * factor))
            if final:
                t_ramp = np.linspace(time[start], time[end], count)
            else:
                t_ramp = np.linspace(time[start], time[end], count + 1)[:-1]
                e_ramp = np.linspace(strain[start], strain[end], count + 1)[:-1]
                near = t_ramp[np.abs(e_ramp - e_ramp[0]) <= DUMMY_REFINEMENT_STRAIN]
                midpoints = (near[1:] + near[:-1]) / 2
                t_ramp = np.sort(np.hstack([t_ramp, midpoints]))
            t_data.append(t_ramp)
            r_data.append(np.repeat(df["r"].iloc[start], len(t_ramp)))

        t_data = np.hstack(t_data)
        r_data = np.hstack(r_data)
        e_data = np.interp(t_data, df["t"], df["e"])
        s_data = np.interp(t_data, df["t"], df["s"])
        data = np.column_stack((t_data, e_data, s_data, r_data))
        df1 = pd.DataFrame(data, columns=["t", "e", "s", "r"])
        df1["r"] = df1["r"].astype(int)
        return cycle_index_from_ramp_index(df1)

    def _interp_uniformly(self) -> None:
        """Interpolate each ramp uniformly in strain before distance-based sampling."""
        e_diff_accum = self.df_full["e"].diff().fillna(0).abs().cumsum()
        mean_strain_separation = np.mean(np.diff(e_diff_accum.values))
        if not np.isfinite(mean_strain_separation) or mean_strain_separation <= 0:
            raise ValueError(f"History {self.key!r} has no finite strain excursion")

        dfdata = []
        for r, dfr in self.df_full.groupby("r", sort=False):
            e1, e2 = dfr["e"].iloc[[0, -1]]
            n = max(2, int(abs(e2 - e1) / mean_strain_separation))

            if r == 0 and e2 - e1 >= INITIAL_RAMP_REFINEMENT_STRAIN:
                n *= 2
            x = np.linspace(e1, e2, n)

            # np.interp requires increasing abscissas even on unloading ramps.
            if e2 > e1:
                y = np.interp(x, dfr["e"], dfr["s"])
                t = np.interp(x, dfr["e"], dfr["t"])
            else:
                y = np.interp(x[::-1], dfr["e"].iloc[::-1], dfr["s"].iloc[::-1])[::-1]
                t = np.interp(x[::-1], dfr["e"].iloc[::-1], dfr["t"].iloc[::-1])[::-1]

            arr_for_ramp = np.column_stack([t, x, y, np.full(x.shape, r, dtype=float)])
            dfdata.append(arr_for_ramp)

        self.df_full = pd.DataFrame(np.vstack(dfdata), columns=["t", "e", "s", "r"])
        self.df_full["r"] = self.df_full["r"].astype(int)
        self.df_full = cycle_index_from_ramp_index(self.df_full)

    def _pre_sample_1_force_mono(self) -> None:
        """Keep running extrema in each ramp's end-to-end loading direction."""
        frames = []
        for _, ramp in self.df_full.groupby("r", sort=False):
            strain = ramp["e"].to_numpy()
            if len(strain) < 2 or strain[0] == strain[-1]:
                continue
            direction = 1 if strain[-1] > strain[0] else -1
            directed = strain * direction
            # Running extrema keep the first point and remove local reversals in one pass.
            keep = np.r_[True, directed[1:] >= np.maximum.accumulate(directed)[:-1]]
            frames.append(ramp.loc[keep])
        if not frames:
            raise ValueError(f"History {self.key!r} has no nonconstant strain ramp")
        self.df_full = pd.concat(frames, ignore_index=True)

    def _simulation_mask(self, frame: pd.DataFrame) -> np.ndarray:
        """Apply the inclusive ramp limit in preference to a cycle limit."""
        if not self.ignore_exclusions:
            if self.r_max is not None:
                return frame["r"].to_numpy() <= self.r_max
            if self.N_max is not None:
                return frame["N"].to_numpy() <= self.N_max
        return np.ones(len(frame), dtype=bool)

    def _sample(self, dsd_alt: float | None = None) -> None:
        """Sample in scaled stress-strain arc length, retaining each ramp's extreme."""
        dsd = self.dsd_init if dsd_alt is None else dsd_alt
        df = self.df_full
        mask = self._simulation_mask(df)
        indices = []
        for ramp_number, ramp in df.loc[mask].groupby("r", sort=False):
            strain, stress = ramp["e"].to_numpy(), ramp["s"].to_numpy()
            strain_range = np.ptp(strain)
            stress_range = np.ptp(stress)
            if len(ramp) < 2 or strain_range == 0:
                indices.extend(ramp.index)
                continue
            for threshold, stress_ceiling, factor in MEASURED_DENSITIES:
                if strain_range > threshold:
                    break
            else:
                stress_ceiling = 1.0
                factor = 0.8 if strain_range < 0.009 and ramp_number > 0 else 1.0
            e = strain * (1 / strain_range) - strain.min() * (1 / strain_range)
            stress_scaled = (
                stress * (stress_ceiling / stress_range)
                - stress.min() * (stress_ceiling / stress_range)
                if stress_range
                else np.zeros(len(stress))
            )
            distance = np.linalg.norm(np.column_stack((np.diff(e), np.diff(stress_scaled))), axis=1)
            count = max(2, int(f_density(strain_range * 100) * dsd * factor))
            cumulative = np.cumsum(distance)
            targets = np.cumsum(np.full(count, np.sum(distance) / count))
            positions = np.minimum(np.searchsorted(cumulative, targets), len(ramp) - 1)
            extreme = np.argmax(stress) if strain[-1] > strain[0] else np.argmin(stress)
            # Preserve the original first/last/extreme-point sampling convention.
            positions = np.unique(
                np.r_[positions, len(ramp) - 1, extreme, [0] if ramp_number == 0 else []]
            ).astype(int)
            indices.extend(ramp.index[positions])
        self.df_slim = df.loc[indices].reset_index(drop=True)
        self._handle_proximity_at_reversals()

    def _handle_proximity_at_reversals(self) -> None:
        """Drop a penultimate point when its spacing is too small near a reversal."""
        if self.df_slim["r"].nunique() < 2:
            return
        drop = []
        for _, ramp in self.df_slim.groupby("r", sort=False):
            strain = ramp["e"].to_numpy()
            if len(strain) < 3:
                continue
            separation = abs(strain[-1] - strain[-2])
            if (
                separation == 0
                or abs(np.diff(strain).mean()) > RELATIVE_PROXIMITY_THRESHOLD * separation
            ):
                drop.append(ramp.index[-2])
        self.df_slim = self.df_slim.drop(index=drop).reset_index(drop=True)

    def _reduce_sample(self, silent: bool = False) -> None:
        """Align simulation, error, and plot masks after any change in sampling density."""
        mask = self._simulation_mask(self.df_slim)
        self.df_slimmer = self.df_slim.loc[mask].copy()
        self.df_no_sim = self.df_full.loc[~self.df_full["r"].isin(self.df_slimmer["r"])].copy()
        if len(self.df_slimmer) < 2:
            raise ValueError(f"History {self.key!r} has fewer than two simulation points")
        self.idxr_error = np.ones(len(self.df_slimmer), dtype=bool)
        if not self.ignore_exclusions:
            for column, excluded in (("r", self.r_no_err), ("N", self.N_no_err)):
                if excluded is not None:
                    self.idxr_error &= (
                        ~self.df_slimmer[column].isin(np.atleast_1d(excluded)).to_numpy()
                    )
        self.idxr_not_error = ~self.idxr_error
        excluded = self.df_slimmer.loc[self.idxr_not_error]
        self.dfd_no_err = {r: frame.copy() for r, frame in excluded.groupby("r")} or None
        self.weight_array = np.ones(len(self.df_slimmer))
        self.dfd_wt = None
        if not self.ignore_weights and self.weights:
            for ramp, weight in zip(self.weights["r"], self.weights["w"]):
                self.weight_array[self.df_slimmer["r"].to_numpy() == ramp] = weight
            selected = self.df_slimmer[self.df_slimmer["r"].isin(self.weights["r"])]
            self.dfd_wt = {r: frame.copy() for r, frame in selected.groupby("r")} or None
        if not silent and not self._silent and not self.calibration_mode:
            print(f"{self.key}: {len(self.df_slimmer)} simulation points")

    def revise_sample(self, dsd: float) -> None:
        """Rebuild this history's sampled grid, error mask and weights in place.

        Args:
            dsd: Finite positive density multiplier. The original loading path
                is retained so that resampling does not compound interpolation.
        """
        if not np.isfinite(dsd) or dsd <= 0:
            raise ValueError("Sampling density must be finite and positive")
        if not self.dummy_history:
            self._sample(dsd_alt=dsd)
        else:
            self.df_full = self._sample_dummy(dsd=dsd)
            self.df_slim = self.df_full.copy()
        self._reduce_sample(silent=True)
