"""Parameters of all experiments (Fortuna and Szwabiński, 2026)."""

# --- Model (all experiments) ---
# Equilibrium level b of eq. (8), state units; Sec. 3.3.
B = 0.0
# Deterministic initial value x_0, state units; Sec. 3.3.
X0 = 0.25
# |c| (1/time) at or below which the c = 0 form of eq. (21) is used; not specified in the paper.
C_ZERO_TOL = 1e-12
# The six (c, sigma) pairs, c in 1/time, sigma in state units per sqrt(time); Figure 1.
FIG1_PAIRS = ((0.7, 5.0), (0.3, 1.0), (0.05, 5.0), (0.0, 1.0), (-0.02, 1.0), (-0.05, 1.0))

# --- Experiment 1: moments of the solution and Monte Carlo validation ---
# Reversion rates c, 1/time; signs and values of Figure 1.
EXP1_C_VALUES = (0.7, 0.3, 0.05, 0.0, -0.02, -0.05)
# Volatilities sigma; Figure 1.
EXP1_SIGMA_VALUES = (1.0, 5.0)
# Additional (c, sigma, b, x0) cases with b != 0 and x0 < b; not specified in the paper.
EXP1_EXTRA_CASES = ((0.3, 1.0, 1.0, -0.5), (-0.05, 1.0, 1.0, -0.5))
# Ensemble size, trajectories; not specified in the paper.
EXP1_N_PATHS = 100_000
# Horizon T, time units; Sec. 3.3 grids.
EXP1_T_MAX = 50.0
# Time step, time units; Figure 3 grid.
EXP1_DT = 0.1
# Seed of NumPy's PCG64 generator; not specified in the paper.
EXP1_SEED = 1
# Family-wise significance level of the Monte Carlo z-tests; not specified in the paper.
EXP1_ALPHA = 0.01
# Number of random (x, y) pairs for the Lipschitz check of eqs. (10)-(11); not specified.
EXP1_LIPSCHITZ_SAMPLES = 10_000

# --- Experiment 2: Euler-Maruyama trajectories (Figure 1) ---
# Time step, time units; Sec. 3.3, eq. (34).
EXP2_DT = 1.0
# Grid points t = 0, ..., 49; Sec. 3.3.
EXP2_N_POINTS = 50
# Trajectories per (c, sigma) pair; Sec. 3.3.
EXP2_N_PATHS = 18
# Seed of the common noise sample; Sec. 3.3.
EXP2_SEED = 0
# Columns drawn per trajectory; the first EXP2_N_POINTS - 1 are used. Draw layout not specified.
EXP2_N_DRAWS = 50
# Grid times at which ensemble statistics are reported; not specified in the paper.
EXP2_REPORT_TIMES = (10, 20, 30, 40, 49)

# --- Experiment 3: absolute mean displacement (Theorem 1, Figure 2a-b) ---
# Stable reversion rate c, 1/time; Figure 2.
EXP3_C_STABLE = 0.3
# Magnitudes c~ of the unstable rates -c~, 1/time; Figure 2(b).
EXP3_C_TILDE_VALUES = (0.05, 0.02)
# Decreasing c~ for the limit T -> infinity; not specified in the paper.
EXP3_C_TILDE_LIMIT = (0.1, 0.05, 0.02, 0.01, 0.005, 0.001, 1e-4, 1e-6)
# Initial deviations |x0 - b| of the sensitivity check; not specified in the paper.
EXP3_DEVIATIONS = (0.0, 0.05, 0.25, 1.0, 5.0)
# Volatility of the stable and unstable sample paths; Figure 2(a).
EXP3_SIGMA_STABLE = 1.0
EXP3_SIGMA_UNSTABLE = 0.3
# Horizon and time step of the sample paths, time units; Figure 2(a).
EXP3_T_MAX = 50.0
EXP3_DT = 0.05
# Time range of the analytical displacement table and plot; not specified in the paper.
EXP3_T_PLOT = 60.0
# Sample paths per process; Figure 2(a).
EXP3_N_PATHS = 10
# Ensemble size for the empirical displacement; not specified in the paper.
EXP3_N_ENSEMBLE = 200_000
# Seed of NumPy's PCG64 generator; not specified in the paper.
EXP3_SEED = 3

# --- Experiment 4: variance (Theorems 2 and 3, Figure 2c-d) ---
# Stable process (c, sigma); Figure 2.
EXP4_STABLE = (0.3, 1.0)
# Unstable reversion rate, 1/time; Figure 2.
EXP4_C_UNSTABLE = -0.05
# Unstable volatilities: equal (Theorem 2) and lower (Theorem 3); Figure 2(c)-(d).
EXP4_SIGMA_EQUAL = 1.0
EXP4_SIGMA_HATS = (0.3, 0.15)
# Decreasing sigma_hat for the limit T -> infinity; not specified in the paper.
EXP4_SIGMA_HAT_SWEEP = (0.5, 0.3, 0.15, 0.05, 0.01, 1e-4, 1e-8)
# Times (time units) at which Var is plotted against c; not specified in the paper.
EXP4_MONOTONICITY_TIMES = (1.0, 10.0, 30.0)
# Range of c (1/time) of the monotonicity check; not specified in the paper.
EXP4_MONOTONICITY_C_RANGE = (-0.1, 0.5)
# Dense analytical grid: end (time units) and number of points; not specified in the paper.
EXP4_T_DENSE = 60.0
EXP4_N_DENSE = 6001
# Horizon and time step of the simulations, time units; Figure 2.
EXP4_T_MAX = 50.0
EXP4_DT = 0.05
# Ensemble size for the empirical variances; not specified in the paper.
EXP4_N_PATHS = 100_000
# Seed of NumPy's PCG64 generator; not specified in the paper.
EXP4_SEED = 4

# --- Experiment 5: representative pair (Figure 3) ---
# (c, sigma) of the stable and the unstable process; Figure 3.
EXP5_STABLE = (0.7, 5.0)
EXP5_UNSTABLE = (-0.05, 1.0)
# Sample paths of each process; Sec. 3.3.
EXP5_N_STABLE = 9
EXP5_N_UNSTABLE = 11
# Horizon and time step, time units; Sec. 3.3.
EXP5_T_MAX = 50.0
EXP5_DT = 0.1
# Half-width of the envelopes in standard deviations; Figure 3(a).
EXP5_N_SD = 2.0
# Ensemble size for the moment cross-check; not specified in the paper.
EXP5_N_ENSEMBLE = 100_000
# Seed of NumPy's PCG64 generator; not specified in the paper.
EXP5_SEED = 5

# --- Experiment 6: dispersion, eq. (24) ---
# Equilibrium level b != 0 and initial value x0 with |x0 - b| != |b|; not specified in the paper.
EXP6_B = 1.0
EXP6_X0 = 1.5
# Stable and unstable reversion rates, 1/time; not specified in the paper.
EXP6_C_STABLE = (0.05, 0.3, 0.7)
EXP6_C_UNSTABLE = (-0.02, -0.05, -0.3)
# Volatilities; not specified in the paper.
EXP6_SIGMA_VALUES = (1.0, 5.0)
# |c| t at which D(t) is compared with its limit (dimensionless); not specified in the paper.
EXP6_LARGE_CT = 30.0
# |c| values of the small-rate sweep, 1/time; not specified in the paper.
EXP6_ABS_C_SWEEP = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 1e-4, 1e-5)
# Deviations |x0 - b| of the unstable sweep; not specified in the paper.
EXP6_DEVIATION_SWEEP = (1.0, 0.5, 0.25, 0.1, 0.05, 0.01)
# |c| values of the large-rate sweep, 1/time; not specified in the paper.
EXP6_ABS_C_LARGE = (1.0, 10.0, 100.0, 1e4)
# (c, sigma) of the fixed-parameter sweeps; not specified in the paper.
EXP6_SWEEP_SIGMA = 1.0
EXP6_SWEEP_C_UNSTABLE = -0.05
# Time, time step and ensemble size of the simulation cross-check; not specified in the paper.
EXP6_T_CHECK = 10.0
EXP6_DT = 0.1
EXP6_N_PATHS = 200_000
# Seed of NumPy's PCG64 generator; not specified in the paper.
EXP6_SEED = 6
