"""Material parameters and the supported hardening model families.

Reduced models expand their parameters once at construction. The solver sees
consistent kinematic, isotropic, and memory-surface coefficients in every case.
``params_nosubs`` retains the caller's parameter names for calibration/output.
The input key ``eta`` supplies the memory-surface rate parameter.
Recovery rates use ``alpha_gamma`` for alpha * gamma, alpha = sqrt(2/3).
"""

import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from j2rin.model.kernels import SR23

DEFAULT_NU = 0.3
MODEL_ALIAS_MAP = {
    "LV": "LK_NLIp",
    "CV": "NLK{nb}_NLIp",
    "CM": "NLK{nb}pq_NLIpq",
    "CMA": "NLK{nb}Apq_NLIp",
    "CMB": "NLK{nb}Bpq_NLIp",
    "YP": "NLK{nb}pq_NLIpq_YP",
    "YPB": "NLK{nb}Bpq_NLIpq_YP",
}
_PLATEAU_PARAMETERS = frozenset({"cR", "b_st", "q_tr"})
_SCALAR_PARAMETERS = _PLATEAU_PARAMETERS | {"E", "syo", "tm", "b", "c", "eta", "Qinf", "Qo", "Rinf"}
_EXPANDED_KEY = re.compile(r"(N?LK)([1-9][0-9]*)?([A-Za-z_]*)")


def resolve_model_key(value: str) -> str:
    """Expand a short model alias such as CV2 to its internal material key.

    Args:
        value: Alias with the required positive backstress count, or a full key.

    Returns:
        The expanded key, preserving already expanded names.

    Raises:
        ValueError: A recognized alias or expanded model key has an invalid count.
    """
    if not isinstance(value, str) or not value:
        raise ValueError("Material model must be a nonempty string")
    key = re.sub(r"\d+", "", value)
    if key in MODEL_ALIAS_MAP:
        template = MODEL_ALIAS_MAP[key]
        if "{nb}" not in template:
            if key != value:
                raise ValueError(f"model alias {key} does not take a backstress count")
            return template
        count = value.removeprefix(key)
        if not re.fullmatch(r"[1-9][0-9]*", count):
            raise ValueError("model alias requires a positive backstress count, e.g. CV2")
        return template.format(nb=count)
    if value.startswith(("NLK", "LK")):
        match = _EXPANDED_KEY.fullmatch(value)
        if not match:
            raise ValueError(f"Invalid backstress count in {value!r}. Use e.g. NLK2_NLIp.")
        if match[1] == "LK" and match[2] not in (None, "1"):
            raise ValueError("Linear kinematic hardening requires a single backstress component")
    return value


def numeric_parameter(name: str, value: object) -> np.ndarray:
    """Check a single physical coefficient or vector without coercing text or flags.

    Args:
        name: Nonempty parameter name used in diagnostics.
        value: Finite real scalar or nonempty vector of real values.

    Returns:
        A zero- or one-dimensional numeric array. The array may share storage
        with the input and retains the source precision.

    Raises:
        ValueError: Invalid name, shape, type, or numerical value.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Parameter names must be nonempty strings")
    message = (
        "Poisson's ratio 'nu' must be a finite scalar with -1 < nu < 0.5"
        if name == "nu"
        else f"Parameter {name!r} must be a finite scalar or nonempty numeric vector"
    )
    try:
        numeric = np.asarray(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(message) from error
    if (
        numeric.ndim > 1
        or not numeric.size
        or numeric.dtype.kind not in "iuf"
        or not np.all(np.isfinite(numeric))
        or (name == "nu" and (numeric.ndim or not -1 < float(numeric) < 0.5))
        or (
            isinstance(value, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in value)
        )
    ):
        raise ValueError(message)
    return numeric


def _copy_parameters(params: Mapping[str, Any]) -> dict[str, Any]:
    """Own the numeric arrays so expansions cannot mutate a caller's record."""
    result = {}
    for key, value in params.items():
        numeric = numeric_parameter(key, value)
        if numeric.ndim and key in _SCALAR_PARAMETERS:
            raise ValueError(f"Material parameter {key!r} must be a scalar")
        result[key] = float(numeric) if numeric.ndim == 0 else numeric.astype(float, copy=True)
    return result


def _linear_parameters(p: dict[str, Any]) -> dict[str, Any]:
    """Convert a post-yield tangent modulus to the kinematic modulus C."""
    if "tm" in p:
        tm = p.pop("tm")
        if p["E"] <= 0:
            raise ValueError("Elastic modulus E must be positive")
        if tm == p["E"]:
            raise ValueError("The tangent modulus must differ from E")
        p["C"] = tm / (1 - tm / p["E"])
        if not np.isfinite(p["C"]):
            raise ValueError("The tangent modulus produces a non-finite kinematic modulus C")
    p["C"] = np.atleast_1d(p["C"])
    if p["C"].size != 1:
        raise ValueError("Linear hardening requires exactly one C value")
    p["go"] = np.zeros(1)
    return p


def _kinematic_only_parameters(p: dict[str, Any]) -> dict[str, Any]:
    """Keep the initial yield radius fixed while the backstresses evolve."""
    p["Rinf"] = p["b"] = 0.0
    return p


def _strain_isotropic_parameters(p: dict[str, Any], *, memory_recovery: bool) -> dict[str, Any]:
    """Use a fixed isotropic target and retain memory growth only for recovery."""
    p["Qo"] = p["Qinf"] = p.pop("Rinf")
    if not memory_recovery:
        p["eta"] = 0.0
    p["c"] = 0.0
    return p


def _strain_recovery_parameters(p: dict[str, Any]) -> dict[str, Any]:
    """Hold each recovery target at ginf for all memory radii."""
    if np.size(p["ginf"]) != np.size(p["C"]):
        raise ValueError("ginf must have one value per backstress component")
    p["Do"] = p["Dinf"] = p.pop("ginf")
    p["cinf"] = np.zeros_like(p["Dinf"])
    return p


def _constant_recovery_parameters(p: dict[str, Any]) -> dict[str, Any]:
    """Keep each recovery rate at go throughout the long-term YP stage."""
    if np.size(p["go"]) != np.size(p["C"]):
        raise ValueError("C and go must have the same nonzero length")
    p["ginf"] = np.atleast_1d(p["go"]).copy()
    p["a"] = np.zeros_like(p["ginf"])
    return p


def _reduced_gamma_parameters(p: dict[str, Any]) -> dict[str, Any]:
    """Expand the first component's rate coefficients for the B variants."""
    nb = np.size(p["C"])
    if nb < 2:
        raise ValueError("The B model requires at least two back stresses")
    if np.size(p["go"]) != nb:
        raise ValueError("C and go must have the same nonzero length")
    for key in ("Dinf", "a", "cinf"):
        if np.size(p[key]) != 1:
            raise ValueError(f"The B model requires exactly one {key} value")
        tail = p["go"][1:] if key == "Dinf" else np.zeros(nb - 1)
        p[key] = np.concatenate((np.atleast_1d(p[key]), tail))
    return p


class MatBase:
    """Construct the isotropic elastic stiffness and initial J2 yield radius.

    Args:
        params: Mapping containing positive Young's modulus ``E`` and yield
            stress ``syo`` in a common stress unit. Optional ``nu`` is the
            dimensionless Poisson's ratio, strictly between -1 and 0.5.
            The model owns its copies.

    Attributes:
        Ce: Elastic stiffness of shape (6, 6) acting on engineering strains.
        kapo: Initial deviatoric yield radius, sqrt(2/3) times ``syo``.
        nu: Poisson's ratio, defaulting to 0.3 when omitted.
        mu: Shear modulus in the supplied stress unit.
    """

    coefficients = frozenset({"E", "nu", "syo"})

    @classmethod
    def _validate_input_keys(cls, parameters: Mapping[str, Any]) -> None:
        """Reject unused or competing coefficients before any model substitutions."""
        if not isinstance(parameters, dict):
            raise ValueError("Material parameters must be a dictionary")
        # An unused active coefficient would otherwise have an identically zero gradient.
        unexpected = parameters.keys() - cls.coefficients
        if unexpected:
            names = ", ".join(sorted(map(repr, unexpected)))
            raise ValueError(
                f"Unexpected parameter(s) for {cls.__name__}: {names}. Put notes under _meta in files."
            )
        if "tm" in parameters and "C" in parameters:
            raise ValueError(f"Supply either C or tm for {cls.__name__}, not both")
        if {"Do", "Dinf"} & parameters.keys() and {"ainf", "binf"} & parameters.keys():
            raise ValueError(
                f"Choose one representation for {cls.__name__}: Do and Dinf, or ainf and binf"
            )
        if "Do" in parameters and "Dinf" not in parameters:
            raise ValueError(f"Missing parameter 'Dinf' for {cls.__name__} with Do")

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        """Expand a private dictionary of validated coefficients for the solver."""
        return p

    def __init__(self, params: dict[str, Any]) -> None:
        """Validate the original coefficients and construct the elastic stiffness."""
        # Retain the input representation independently of the expanded model.
        # Each reduced form operates on the same private copy during expansion.
        self._validate_input_keys(params)
        original = _copy_parameters(params)
        self.params = self._expand(
            {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in original.items()}
        )
        self.params_nosubs = original
        self.syo = float(self.params["syo"])
        self.youngs = float(self.params["E"])
        if self.syo <= 0 or self.youngs <= 0:
            raise ValueError("Yield stress and elastic modulus must be positive")
        self.nu = self.params.setdefault("nu", DEFAULT_NU)
        self.kapo = SR23 * self.syo
        self.mu = self.youngs / (2 * (1 + self.nu))
        self.bulk = self.youngs / (3 * (1 - 2 * self.nu))
        self.Ce = np.diag([2 * self.mu] * 3 + [self.mu] * 3)
        self.Ce[:3, :3] += self.bulk - 2 * self.mu / 3


class NLK(MatBase):
    """Armstrong–Frederick kinematic hardening with constant recovery rates.

    Args:
        params: Physical parameters. Supply ``E``, ``syo``, and equal-length
            vectors of moduli ``C`` in stress units and nonnegative recovery
            rates ``go`` per unit accumulated plastic strain.

    Attributes:
        nb: Number of backstress components.
        params_nosubs: Original parameters before model-specific substitutions.
        params: Expanded parameters used to construct the numerical coefficients.
    """

    coefficients = MatBase.coefficients | {"C", "go"}

    def __init__(self, params: dict[str, Any]) -> None:
        """Pair each kinematic modulus with one nonnegative initial recovery rate."""
        super().__init__(params)
        self.afc = np.atleast_1d(self.params["C"])
        self.afgo = np.atleast_1d(self.params["go"])
        if self.afc.size == 0 or self.afc.shape != self.afgo.shape:
            raise ValueError("C and go must have the same nonzero length")
        if np.any(self.afgo < 0):
            raise ValueError("Recovery rates (go) must be nonnegative")
        self.ho = 2 * self.afc / 3
        self.alpha_gamma0 = SR23 * self.afgo
        self.nb = len(self.ho)
        self.mkg = type(self).__name__
        self.mknb = self.mkg.replace("K", f"K{self.nb}")

    @property
    def saturated_stress(self) -> float | None:
        """Tensile saturation from virgin monotonic loading.

        For YP, use the continuous plateau threshold to estimate the frozen
        softening offset. Cyclic prehistory and finite increments crossing
        that threshold can give a different attained offset.

        Returns:
            Stress in the input units, infinity for a nonzero modulus with
            zero asymptotic recovery, or None for the linear models.
        """
        if isinstance(self, (LK, LK_NLIp)):
            return None
        gamma = self.afgo.copy()
        memory_grows = getattr(self, "eta", 0.0) > 0
        if hasattr(self, "a"):
            gamma_inf = np.where((self.cinf > 0) & memory_grows, self.Dinf, self.Do)
            gamma = np.where(self.a > 0, gamma_inf, gamma)
        if np.any((gamma == 0) & (self.afc != 0)):
            return np.inf
        kinematic = np.divide(self.afc, gamma, out=np.zeros_like(gamma), where=gamma != 0).sum()
        isotropic = 0.0
        if getattr(self, "b", 0.0) > 0:
            isotropic = self.Qinf if memory_grows and self.c > 0 else self.Qo
        if hasattr(self, "Rinf_st") and self.b_st > 0:
            # The plateau uses eta=1/2, hence q=p/(2*sqrt(2/3)).
            plateau_p = 2.0 * SR23 * self.q_tr
            isotropic += self.Rinf_st * (-np.expm1(-self.b_st * plateau_p))
        return float(self.syo + kinematic + (1.5**0.5) * isotropic)


class LK(NLK):
    """Linear kinematic hardening with one zero-recovery term.

    Supply ``E``, ``syo``, and either ``C`` or post-yield tangent ``tm`` in
    consistent stress units.
    """

    coefficients = MatBase.coefficients | {"C", "tm"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_linear_parameters(p))


class NLK_NLIpq(NLK):
    """Add memory-dependent isotropic hardening to :class:`NLK`.

    ``Qo`` and ``Qinf`` are initial and limiting saturation radii in stress
    units. Rates ``b`` and ``c`` refer to accumulated plastic strain and
    memory radius, respectively. ``eta`` partitions memory growth and translation.
    """

    coefficients = NLK.coefficients | {"b", "c", "Qo", "Qinf", "eta"}

    def __init__(self, params: dict[str, Any]) -> None:
        """Set the initial and limiting isotropic radii and the memory partition."""
        super().__init__(params)
        self.b = float(self.params["b"])
        self.c = float(self.params["c"])
        self.Qo = float(self.params["Qo"])
        self.Qinf = float(self.params["Qinf"])
        self.eta = float(self.params["eta"])


class NLKpq_NLIpq(NLK_NLIpq):
    """Add recovery evolution to :class:`NLK_NLIpq`.

    Supply ``Do`` and ``Dinf`` (initial and limiting recovery targets) or
    ``ainf`` and ``binf`` (limit and initial excess). Rates ``a`` and
    ``cinf`` act on accumulated plastic strain and memory radius. Each
    coefficient has one entry per backstress component.
    """

    coefficients = NLK_NLIpq.coefficients | {"a", "cinf", "Do", "Dinf", "ainf", "binf"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        if "Dinf" in p:
            if np.size(p["Do"]) != np.size(p["C"]) or np.size(p["Dinf"]) != np.size(p["C"]):
                raise ValueError("Do and Dinf must have one value per backstress component")
            # Preserve dictionary order for exported material parameter tables.
            expanded = {}
            for key, value in p.items():
                if key == "Dinf":
                    expanded["ainf"] = value
                    expanded["binf"] = p["Do"] - value
                    if not np.isfinite(expanded["binf"]).all():
                        raise ValueError("Do - Dinf must be finite for each backstress component")
                elif key != "Do":
                    expanded[key] = value
            p = expanded
        return super()._expand(p)

    def __init__(self, params: dict[str, Any]) -> None:
        """Convert either recovery representation to aligned per-component arrays."""
        super().__init__(params)
        for key in ("a", "cinf", "ainf", "binf"):
            value = np.atleast_1d(self.params[key])
            if value.shape != self.afc.shape:
                raise ValueError(f"{key} must have one value per back stress")
            setattr(self, key, value)
        self.Dinf = self.ainf
        self.Do = self.ainf + self.binf


class NLKpq_NLIp(NLKpq_NLIpq):
    """Memory-dependent recovery rates and strain-dependent isotropic hardening."""

    coefficients = (NLKpq_NLIpq.coefficients - {"c", "Qo", "Qinf"}) | {"Rinf"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_strain_isotropic_parameters(p, memory_recovery=True))


class NLKApq_NLIp(NLKpq_NLIp):
    """Reduced CM model: initial recovery-rate saturation equals go."""

    coefficients = NLKpq_NLIp.coefficients - {"Do", "ainf", "binf"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        p["Do"] = np.atleast_1d(p["go"]).copy()
        return super()._expand(p)


class NLKBpq_NLIp(NLKApq_NLIp):
    """Use only the first recovery rate's evolution in :class:`NLKApq_NLIp`."""

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_reduced_gamma_parameters(p))


class NLK_NLIp(NLK_NLIpq):
    """Add isotropic saturation radius ``Rinf`` and rate ``b`` to :class:`NLK`."""

    coefficients = NLK.coefficients | {"Rinf", "b"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_strain_isotropic_parameters(p, memory_recovery=False))


class LK_NLIp(NLK_NLIp):
    """Add isotropic saturation radius ``Rinf`` and rate ``b`` to :class:`LK`."""

    coefficients = LK.coefficients | {"Rinf", "b"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_linear_parameters(p))


class NLKp_NLIp(NLKpq_NLIpq):
    """Recovery rates and isotropic hardening depend on accumulated strain."""

    coefficients = NLK_NLIp.coefficients | {"ginf", "a"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        p = _strain_recovery_parameters(p)
        return super()._expand(_strain_isotropic_parameters(p, memory_recovery=False))


class NLKp(NLKp_NLIp):
    """Use strain-dependent recovery with a fixed yield radius.

    Add a limiting recovery rate ``ginf`` and evolution rate ``a`` per
    backstress component to :class:`NLK`.
    """

    coefficients = NLKp_NLIp.coefficients - {"Rinf", "b"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_kinematic_only_parameters(p))


class NLKpq(NLKpq_NLIp):
    """Use the memory-dependent recovery of :class:`NLKpq_NLIp` with a fixed yield radius."""

    coefficients = NLKpq_NLIp.coefficients - {"Rinf", "b"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_kinematic_only_parameters(p))


class NLKp_NLIpq(NLKpq_NLIpq):
    """Combine the recovery of :class:`NLKp` with memory-dependent isotropic hardening."""

    coefficients = NLK_NLIpq.coefficients | {"ginf", "a"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_strain_recovery_parameters(p))


class NLKpq_NLIpq_YP(NLKpq_NLIpq):
    """Yield plateau followed by long-term memory-dependent hardening.

    Add a softening fraction ``cR``, rate ``b_st``, and transition radius
    ``q_tr`` in plastic strain units to :class:`NLKpq_NLIpq`.
    """

    coefficients = NLKpq_NLIpq.coefficients | _PLATEAU_PARAMETERS

    def __init__(self, params: dict[str, Any]) -> None:
        """Set the plateau contraction limit relative to the initial yield radius."""
        super().__init__(params)
        self.b_st = float(self.params["b_st"])
        self.cR = float(self.params["cR"])
        self.q_tr = float(self.params["q_tr"])
        self.alpha_gamma_st = self.alpha_gamma0.copy()
        self.Rinf_st = -self.cR * self.kapo


class NLKpq_NLIp_YP(NLKpq_NLIpq_YP):
    """Use the yield plateau followed by the hardening of :class:`NLKpq_NLIp`."""

    coefficients = NLKpq_NLIp.coefficients | _PLATEAU_PARAMETERS

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_strain_isotropic_parameters(p, memory_recovery=True))


class NLKp_NLIp_YP(NLKpq_NLIpq_YP):
    """Use the yield plateau followed by the hardening of :class:`NLKp_NLIp`."""

    coefficients = NLKp_NLIp.coefficients | _PLATEAU_PARAMETERS

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        p = _strain_recovery_parameters(p)
        return super()._expand(_strain_isotropic_parameters(p, memory_recovery=False))


class NLK_NLIp_YP(NLKp_NLIp_YP):
    """Use the yield plateau followed by the hardening of :class:`NLK_NLIp`."""

    coefficients = NLK_NLIp.coefficients | _PLATEAU_PARAMETERS

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_constant_recovery_parameters(p))


class NLKp_NLIpq_YP(NLKpq_NLIpq_YP):
    """Use the yield plateau followed by the hardening of :class:`NLKp_NLIpq`."""

    coefficients = NLKp_NLIpq.coefficients | _PLATEAU_PARAMETERS

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_strain_recovery_parameters(p))


class NLK_NLIpq_YP(NLKp_NLIpq_YP):
    """Use the yield plateau followed by the hardening of :class:`NLK_NLIpq`."""

    coefficients = NLK_NLIpq.coefficients | _PLATEAU_PARAMETERS

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        return super()._expand(_constant_recovery_parameters(p))


class NLKBpq_NLIpq_YP(NLKpq_NLIpq_YP):
    """Yield plateau model with evolving recovery for only the first component."""

    coefficients = NLKpq_NLIpq_YP.coefficients - {"Do", "ainf", "binf"}

    @classmethod
    def _expand(cls, p: dict[str, Any]) -> dict[str, Any]:
        p = _reduced_gamma_parameters(p)
        p["Do"] = np.atleast_1d(p["go"]).copy()
        return super()._expand(p)


_MODEL_TYPES = {
    model.__name__: model
    for model in (
        LK,
        LK_NLIp,
        NLK,
        NLKp,
        NLKpq,
        NLK_NLIp,
        NLKp_NLIp,
        NLKpq_NLIp,
        NLK_NLIpq,
        NLKp_NLIpq,
        NLKpq_NLIpq,
        NLKApq_NLIp,
        NLKBpq_NLIp,
        NLK_NLIp_YP,
        NLKp_NLIp_YP,
        NLKpq_NLIp_YP,
        NLK_NLIpq_YP,
        NLKp_NLIpq_YP,
        NLKpq_NLIpq_YP,
        NLKBpq_NLIpq_YP,
    )
}


def resolve_model(mkg: str) -> type[NLK]:
    """Resolve an internal model key, e.g. ``NLK_NLIp``, to its material class.

    Raises:
        ValueError: The key does not name a supported constitutive model.
    """
    if not isinstance(mkg, str) or mkg not in _MODEL_TYPES:
        raise ValueError(f"Unknown material model: {mkg}")
    return _MODEL_TYPES[mkg]


def make_material(model: str, parameters: dict) -> NLK:
    """Construct a material from a model alias or expanded key.

    Args:
        model: Case-sensitive name such as ``CV2`` or ``NLK2_NLIp``. The
            count specifies the number of backstress components. For full
            keys without a count the coefficients determine that number.
        parameters: Physical scalar and vector coefficients in consistent
            stress units. The optional dimensionless Poisson's ratio ``nu``
            defaults to 0.3 and must satisfy ``-1 < nu < 0.5``. The returned
            model owns copies of these values.

    Returns:
        A material ready for simulation.

    Raises:
        ValueError: The model is unknown, coefficients are missing, conflicting
            or unused, or the backstress count disagrees with the name.

    Example:
        >>> m = make_material("LK", {"E": 210000, "nu": 0.28, "syo": 250, "C": 1200})
        >>> m.nb
        1
    """
    key = resolve_model_key(model)
    match = _EXPANDED_KEY.fullmatch(key)
    if not match:
        raise ValueError(f"Invalid material model key: {model!r}")
    family, count, suffix = match.groups()
    model_type = resolve_model(family + suffix)
    try:
        material = model_type(parameters)
    except KeyError as exc:
        raise ValueError(f"Missing parameter {exc.args[0]!r} for {model}") from exc
    if count is not None and material.nb != int(count):
        raise ValueError(f"{model} requires {count} backstress components, received {material.nb}")
    return material


def saturated_stress(params: dict[str, Any], mkg: str) -> float | None:
    """Calculate virgin tensile saturation with the simulation coefficients.

    Args:
        params: Material parameter mapping in consistent stress units.
        mkg: Internal class key without a component count.

    Returns:
        Stress, infinity for divergent saturation, or None for linear models.
    """
    return make_material(mkg, params).saturated_stress
