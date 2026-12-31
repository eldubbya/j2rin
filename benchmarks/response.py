"""Measure cold startup and repeatable, warmed 221-point history evaluations."""

import statistics
import time

import numpy as np

from j2rin import simulate

# Include each strain reversal once. Stress parameters are in ksi.
STRAIN = np.concatenate(
    (np.linspace(0, 0.02, 41), np.linspace(0.02, -0.02, 81)[1:], np.linspace(-0.02, 0.03, 101)[1:])
)
REPEATS = 7
EVALUATIONS = 40
ELASTIC = {"E": 28500.0, "syo": 40.0}
KINEMATIC = {"C": [1000.0, 200.0], "go": [30.0, 5.0], "b": 8.0}
MEMORY = {"eta": 0.5, "Dinf": [70.0], "a": [5.0], "cinf": [10.0]}
PLATEAU = {"Qo": 10.0, "Qinf": 20.0, "c": 10.0, "cR": 0.2, "b_st": 200.0, "q_tr": 0.004}
MATERIALS = {
    "CV2": {**ELASTIC, **KINEMATIC, "Rinf": 10.0},
    "CMB2": {**ELASTIC, **KINEMATIC, **MEMORY, "Rinf": 10.0},
    "YP2": {
        **ELASTIC,
        **KINEMATIC,
        **PLATEAU,
        "eta": 0.5,
        "Do": [30.0, 5.0],
        "Dinf": [70.0, 10.0],
        "a": [5.0, 5.0],
        "cinf": [10.0, 10.0],
    },
    "YPB2": {**ELASTIC, **KINEMATIC, **MEMORY, **PLATEAU},
}


def main() -> None:
    """Compare per-call medians and verify exact repeatability of axial stresses."""
    print("model   first (s)   median (ms)   final stress (ksi)")
    for model, parameters in MATERIALS.items():
        start = time.perf_counter()
        reference = simulate(STRAIN, model=model, parameters=parameters)
        first = time.perf_counter() - start
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            for _ in range(EVALUATIONS):
                stress = simulate(STRAIN, model=model, parameters=parameters)
            times.append(1000 * (time.perf_counter() - start) / EVALUATIONS)
            np.testing.assert_array_equal(stress, reference)
        print(f"{model:5s} {first:11.4f} {statistics.median(times):13.4f} {stress[-1]:20.10f}")


if __name__ == "__main__":
    main()
