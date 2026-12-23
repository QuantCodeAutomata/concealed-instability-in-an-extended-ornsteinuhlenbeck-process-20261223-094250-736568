"""Experiment 1: moments of the extended OU solution, validated by Monte Carlo
for stable, critical and unstable reversion rates (Sec. 2 and 3.1).

Run with ``python -m exp.exp1``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import QuantLib as ql
from scipy.stats import norm

from data import generate_synthetic
from src import config, ou_process, reporting, schemes

QUANTLIB_TIMES = (0.1, 1.0, 10.0, 50.0)


def settings() -> list[tuple[float, float, float, float]]:
    """All (c, sigma, b, x0) cases: the grid with the paper's b and x0, then b != 0."""
    grid = [
        (c, sigma, config.B, config.X0)
        for sigma in config.EXP1_SIGMA_VALUES
        for c in config.EXP1_C_VALUES
    ]
    return grid + list(config.EXP1_EXTRA_CASES)


def validate_setting(
    case: tuple[float, float, float, float], index: int, n_paths: int, t_max: float, dt: float
) -> tuple[dict, dict[str, np.ndarray]]:
    """Simulate one case and compare ensemble moments with eqs. (19), (20) and (22)."""
    c, sigma, b, x0 = case
    rng = generate_synthetic.pcg64_generator([config.EXP1_SEED, index])
    moments = schemes.exact_ensemble_moments(
        rng, n_paths, int(round(t_max / dt)), c, sigma, b, x0, dt
    )
    times = moments["times"]
    mean = ou_process.mean(times, c, b, x0)
    var = ou_process.variance(times, c, sigma)
    # Gaussian ensemble: se(mean) = sqrt(V / N), se(s^2) = V sqrt(2 / (N - 1)).
    z_mean = (moments["mean"][1:] - mean[1:]) / np.sqrt(var[1:] / n_paths)
    z_var = (moments["var"][1:] - var[1:]) / (var[1:] * np.sqrt(2.0 / (n_paths - 1)))
    identity = (mean - x0) - ou_process.mean_displacement(times, c, b, x0)
    row = {
        "c": c,
        "sigma": sigma,
        "b": b,
        "x0": x0,
        "regime": "critical" if ou_process.is_critical(c) else "stable" if c > 0 else "unstable",
        "n_paths": n_paths,
        "max_abs_z_mean": np.abs(z_mean).max(),
        "max_abs_z_var": np.abs(z_var).max(),
        "max_rel_error_var": np.abs(moments["var"][1:] / var[1:] - 1.0).max(),
        "max_abs_identity_error": np.abs(identity).max(),
        "mean_T_analytical": mean[-1],
        "mean_T_empirical": moments["mean"][-1],
        "var_T_analytical": var[-1],
        "var_T_empirical": moments["var"][-1],
        "stationary_var": sigma**2 / (2 * c) if c > config.C_ZERO_TOL else np.inf,
    }
    curves = {"times": times, "mean": mean, "var": var}
    curves |= {"emp_mean": moments["mean"], "emp_var": moments["var"]}
    return row, curves


def lipschitz_table(n_samples: int) -> pd.DataFrame:
    """Largest ratio (|h(x)-h(y)| + |sigma(x)-sigma(y)|) / |x-y|, eqs. (10)-(11)."""
    rng = generate_synthetic.pcg64_generator([config.EXP1_SEED, 10_000])
    x, y = rng.uniform(-100.0, 100.0, size=(2, n_samples))
    rows = []
    for c in config.EXP1_C_VALUES:
        # sigma is constant, so its difference term vanishes.
        ratio = np.abs(c * (config.B - x) - c * (config.B - y)) / np.abs(x - y)
        rows.append({"c": c, "L": abs(c), "max_ratio": ratio.max(), "min_ratio": ratio.min()})
    return pd.DataFrame(rows)


def quantlib_table() -> pd.DataFrame:
    """Cross-check of eqs. (19)-(20) against QuantLib's OrnsteinUhlenbeckProcess."""
    rows = []
    for c, sigma, b, x0 in settings():
        process = ql.OrnsteinUhlenbeckProcess(c, sigma, x0, b)
        mean_error = max(
            abs(process.expectation(0.0, x0, t) - ou_process.mean(t, c, b, x0))
            / max(1.0, abs(ou_process.mean(t, c, b, x0)))
            for t in QUANTLIB_TIMES
        )
        var_error = max(
            abs(process.variance(0.0, x0, t) / ou_process.variance(t, c, sigma) - 1.0)
            for t in QUANTLIB_TIMES
        )
        rows.append(
            {"c": c, "sigma": sigma, "b": b, "x0": x0,
             "rel_error_mean": float(mean_error), "rel_error_var": float(var_error)}
        )
    return pd.DataFrame(rows)


def plot_moments(curves: dict[float, dict[str, np.ndarray]], results_dir: Path) -> None:
    """Analytical (lines) against empirical (markers) moments for sigma = first value."""
    groups = [("stable, c > 0", 1), ("critical, c = 0", 0), ("unstable, c < 0", -1)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for column, (title, sign) in enumerate(groups):
        for c, data in curves.items():
            if np.sign(c) != sign:
                continue
            for row, (key, emp) in enumerate((("mean", "emp_mean"), ("var", "emp_var"))):
                line, = axes[row, column].plot(data["times"], data[key], label=f"c = {c:g}")
                axes[row, column].plot(
                    data["times"][::25], data[emp][::25], "o", ms=3.5, color=line.get_color()
                )
        axes[0, column].set_title(title)
        axes[0, column].set_ylabel("E[x_t]")
        axes[1, column].set_ylabel("Var(x_t)")
        axes[1, column].set_xlabel("time t")
        axes[0, column].legend()
        if sign == -1:
            axes[1, column].set_yscale("log")
    fig.suptitle("Analytical moments (lines) and ensemble estimates (markers), sigma = "
                 f"{config.EXP1_SIGMA_VALUES[0]:g}")
    reporting.save_figure(fig, "exp1_moments", results_dir)


def run(
    results_dir: Path = reporting.RESULTS_DIR,
    n_paths: int = config.EXP1_N_PATHS,
    t_max: float = config.EXP1_T_MAX,
    dt: float = config.EXP1_DT,
) -> dict[str, pd.DataFrame]:
    """Run the experiment and write its tables and figure to ``results_dir``."""
    rows, curves = [], {}
    for index, case in enumerate(settings()):
        row, data = validate_setting(case, index, n_paths, t_max, dt)
        rows.append(row)
        if case[1] == config.EXP1_SIGMA_VALUES[0] and case[2:] == (config.B, config.X0):
            curves[case[0]] = data
    n_tests = 2 * len(rows) * int(round(t_max / dt))
    z_critical = float(norm.ppf(1 - config.EXP1_ALPHA / (2 * n_tests)))  # Bonferroni
    for row in rows:
        row["z_critical"] = z_critical
        row["mean_matches"] = bool(row["max_abs_z_mean"] <= z_critical)
        row["var_matches"] = bool(row["max_abs_z_var"] <= z_critical)

    table = reporting.save_table(rows, "exp1_moment_validation", results_dir)
    lipschitz = reporting.save_table(
        lipschitz_table(config.EXP1_LIPSCHITZ_SAMPLES), "exp1_lipschitz", results_dir
    )
    quantlib = reporting.save_table(quantlib_table(), "exp1_quantlib_check", results_dir)

    comparison = []
    for regime, group in table.groupby("regime", sort=False):
        comparison.append(reporting.claim_row(
            f"E[x_t] = b + (x0-b)exp(-ct), {regime}", bool(group.mean_matches.all()), "eq. (19)"))
        comparison.append(reporting.claim_row(
            f"Var(x_t) = sigma^2/(2c) (1-exp(-2ct)), {regime}",
            bool(group.var_matches.all()), "eqs. (20)-(21)"))
    comparison.append(reporting.claim_row(
        "E[x_t - x0] = (b-x0)(1-exp(-ct))",
        bool(table.max_abs_identity_error.max() < 1e-9 and table.mean_matches.all()), "eq. (22)"))
    lipschitz_holds = np.allclose(lipschitz[["max_ratio", "min_ratio"]].T, lipschitz["L"])
    comparison.append(reporting.claim_row(
        "Lipschitz condition holds with L = |c|", bool(lipschitz_holds), "eqs. (10)-(11)"))
    comparison = reporting.save_table(comparison, "exp1_comparison", results_dir)
    plot_moments(curves, results_dir)
    return {"validation": table, "lipschitz": lipschitz, "quantlib": quantlib,
            "comparison": comparison}


def main() -> None:
    """Command-line entry point."""
    tables = run()
    print(tables["validation"][
        ["c", "sigma", "b", "max_abs_z_mean", "max_abs_z_var", "max_rel_error_var", "z_critical"]
    ].to_string(index=False))
    print(tables["quantlib"][["rel_error_mean", "rel_error_var"]].max().to_string())
    print(tables["comparison"][["metric", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
