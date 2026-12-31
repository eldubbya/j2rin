"""Package-wide defaults for history columns, integration and nested calibration.

Use JSONC study files for material parameters, loading histories and scoring
rules. Edit this module in a source installation only to change the defaults
for every study that uses that installation.
"""

# COLUMNS
# Required axial true strain, expressed as a fraction with tension positive.
XC = "etrue"
# Axial true stress in ksi. Histories without stress can be simulated but not scored.
YC = "strue(ksi)"
# Loading ramp index. If absent, the reader infers ramps from strain reversals.
# The zero-based cycle index N is derived from the ramp index as r // 2.
RC = "r"
# Elapsed time in seconds. If absent, the reader uses the sample index.
TC = "t(s)"
# Alternative column names in order of preference when the primary name is absent.
XC_FALLBACKS = ("e",)  # True strain.
YC_FALLBACKS = ("s", "s_ksi", "strue_ksi")  # True stress in ksi.
TC_FALLBACKS = ("t", "t_sec")  # Elapsed time in seconds.

# CONSTITUTIVE INTEGRATION
# Memory-radius tolerance in strain units for the YP transition at q > q_tr + SURF_TOL.
SURF_TOL = 1e-9
# Absolute tolerance on the norm of the nonaxial stress residuals, in stress units.
J_ITER_TOL = 1e-8
# Maximum outer iterations to enforce transverse equilibrium in one increment.
J_ITER_MAX = 50
# Absolute tolerance on the scalar return-mapping residual, in stress units.
K_ITER_TOL = 1e-8
# Maximum iterations to solve for the plastic multiplier per outer iteration.
K_ITER_MAX = 50

# NESTED CALIBRATION
# Flag a nonconverged inner fit if its objective exceeds the reference median
# by more than this fraction. The next completed solve must recover.
INNER_OBJECTIVE_RTOL = 0.10
# Maximum number of recent accepted inner objectives used to compute that median.
INNER_REFERENCE_COUNT = 3
