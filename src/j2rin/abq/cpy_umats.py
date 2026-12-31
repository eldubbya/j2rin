"""Serialize material coefficients in the order expected by a recognized external UMAT."""

import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from j2rin.model import mat


def _source_parameters(source: str | Path) -> dict[str, str]:
    """Read layout declarations and known YP controls without evaluating Fortran."""
    declarations = {}
    for line in Path(source).read_text().splitlines():
        line = re.sub(r"\s+", "", line.split("!")[0]).lower()
        match = re.fullmatch(r"integer,parameter::(\w+)=(.+)", line) or re.fullmatch(
            r"real\(dp\),parameter::(hbsurf|b_short)=(.+)", line
        )
        if match:
            declarations[match[1]] = match[2]
    return declarations


def _source_layout(
    source: str | Path, declarations: Mapping[str, str], backstresses: int
) -> tuple[int, str, bool]:
    """Return state count, model family and endpoint-property convention."""
    if declarations.get("nb") != str(backstresses):
        raise ValueError(f"UMAT {source} must declare nb={backstresses} to match the material")
    if declarations.get("bsnsv") == "6*nb":
        for family, base, property_base in (
            ("CM", 16, 8),
            ("YP", 22, 11),
            ("CM", 17, 8),
            ("YP", 30, 11),
        ):
            if (
                declarations.get("nsv") == f"{base}+bsnsv"
                and declarations.get("nprops_required") == f"{property_base}+6*nb"
            ):
                return base + 6 * backstresses, family, True
    layout = declarations.get("n_state_variables")
    if layout == "17+8*nb":
        return 17 + 8 * backstresses, "CM", False
    if layout == "30+8*nb":
        return 30 + 8 * backstresses, "YP", False
    if layout == "21+nsv_addon" and declarations.get("nsv_addon") == "nb*6+nb*2":
        return 21 + 8 * backstresses, "CM", False
    raise ValueError(
        f"Unverified state-variable layout in {source}; use a CM or YP source "
        "with verified state and property declarations"
    )


def state_variable_count(source: str | Path, backstresses: int) -> int:
    """Read the total state length for a recognized CM or YP UMAT.

    Args:
        source: Fortran source path with integer layout declarations.
        backstresses: Expected number of backstress components.

    Returns:
        Required number of scalar state variables per material point.

    Raises:
        ValueError: Source counts disagree with the material or are unknown.
    """
    return _source_layout(source, _source_parameters(source), backstresses)[0]


class UserMat:
    """Serialize a material for an identified Abaqus UMAT layout.

    Args:
        model_key: CM or YP alias or expanded key including backstress count.
        parameters: Material parameters in the analysis stress units.
        source: Path to the corresponding Fortran file.

    Attributes:
        constants: Flat numeric property vector in Fortran input order.
        n_state_vars: Required state variable count for the source.
        n_uout_vars: Number of user-defined output variables.

    Warns:
        UserWarning: A YP template declares additional plateau or short-stage
            constants. The state layout alone cannot establish equivalent laws.
    """

    def __init__(self, model_key: str, parameters: dict[str, Any], source: str | Path) -> None:
        """Check the source layout before packing material properties in Fortran order."""
        model = mat.make_material(model_key, parameters)
        if not isinstance(model, mat.NLKpq_NLIpq):
            raise ValueError(f"Material {model_key} does not support CM or YP UMAT serialization")
        declarations = _source_parameters(source)
        self.n_state_vars, source_family, uses_endpoints = _source_layout(
            source, declarations, model.nb
        )
        is_yp = hasattr(model, "q_tr")
        source_is_yp = source_family == "YP"
        if is_yp != source_is_yp:
            expected = "YP" if is_yp else "CM"
            raise ValueError(f"Material {model_key} requires a verified {expected} UMAT source")
        if is_yp:
            controls = [
                f"{key}={declarations[key.lower()]}"
                for key in ("Hbsurf", "b_short")
                if key.lower() in declarations
            ]
            if controls:
                warnings.warn(
                    f"YP source {Path(source).name} declares {', '.join(controls)}. "
                    "The Python YP model uses a flat plateau and b_st throughout the short "
                    "stage. Verify the constitutive law before transferring coefficients.",
                    stacklevel=2,
                )
        self.n_uout_vars = 2
        coefficients = [
            model.youngs,
            model.nu,
            model.syo,
            model.afc,
            model.afgo,
            model.a,
            model.Do if uses_endpoints else model.ainf,
            model.Dinf if uses_endpoints else model.binf,
            model.cinf,
            model.Qo,
            model.Qinf,
            model.b,
            model.c,
            model.eta,
        ]
        if is_yp:
            coefficients.extend([model.q_tr, model.b_st, model.cR])
            if not uses_endpoints:
                coefficients.extend([model.afc, model.afgo])
        properties = np.hstack(coefficients).astype(float)
        if not np.isfinite(properties).all():
            raise ValueError(f"Material {model_key} has nonfinite UMAT properties")
        self.constants = properties.tolist()
