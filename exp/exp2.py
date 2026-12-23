"""Experiment 2: Euler-Maruyama trajectories across the stable, critical and
unstable regimes (Figure 1).

Run with ``python -m exp.exp2``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic
from src import concealment, config, ou_process, reporting, schemes

# Ensemble means at the right edge of the panels of Figure 1 (read from the plot).
PAPER_FINAL_MEAN = {-0.02: -5.5, -0.05: -15.0}


def figure1_noise() -> np.ndarray:
    """Common noise (18, 49) reused by all six parameter pairs."""
    return generate_synthetic.common_noise(
        config.EXP2_SEED, config.EXP2_N_PATHS, config.EXP2_N_DRAWS, config.EXP2_N_POINTS - 1
    )


def simulate(noise: np.ndarray) -> dict[tuple[float, float], np.ndarray]:
    """Trajectories (n_paths, n_points) for every (c, sigma) of Figure 1."""
    return {
        (c, sigma): schemes.euler_maruyama_paths(
            noise, c, sigma, config.B, config.X0, config.EXP2_DT
        )
        for c, sigma in config.FIG1_PAIRS
    }


def summary_table(paths: dict[tuple[float, float], np.ndarray]) -> pd.DataFrame:
    """Per-panel statistics of the trajectories."""
    last = config.EXP2_N_POINTS - 1
    rows = []
    for (c, sigma), x in paths.items():
        ar_coefficient = 1.0 - c * config.EXP2_DT
        row = {"c": c, "sigma": sigma, "em_ar_coefficient": ar_coefficient,
               "exact_ar_coefficient": np.exp(-c * config.EXP2_DT)}
        row |= {f"ensemble_mean_t{t}": x[:, t].mean() for t in config.EXP2_REPORT_TIMES}
        row["ensemble_std_final"] = x[:, last].std(ddof=1)
        row["em_mean_final"] = config.B + (config.X0 - config.B) * ar_coefficient**last
        row["sde_mean_final"] = float(ou_process.mean(last * config.EXP2_DT, c, config.B, config.X0))
        row["em_std_final_theory"] = sigma * np.sqrt(
            config.EXP2_DT * np.sum(ar_coefficient ** (2 * np.arange(last)))
        )
        row["max_abs_value"] = np.abs(x).max()
        rows.append(row)
    return pd.DataFrame(rows)


def seed_sensitivity(paths: dict[tuple[float, float], np.ndarray]) -> pd.DataFrame:
    """Final ensemble means under the two readings of "NumPy generator with seed 0"."""
    pcg = simulate(generate_synthetic.pcg64_noise(
        config.EXP2_SEED, config.EXP2_N_PATHS, config.EXP2_N_POINTS - 1))
    return pd.DataFrame([
        {"c": c, "sigma": sigma,
         "final_mean_randomstate": paths[c, sigma][:, -1].mean(),
         "final_mean_pcg64": pcg[c, sigma][:, -1].mean()}
        for c, sigma in config.FIG1_PAIRS
    ])


def theorem1_holds_for_panels() -> bool:
    """For every unstable c~ smaller than a stable c of Figure 1, the SDE mean
    displacement of the unstable process is the smaller one up to the bound.
    """
    stable = [c for c, _ in config.FIG1_PAIRS if c > 0]
    unstable = [-c for c, _ in config.FIG1_PAIRS if c < 0]
    checks = []
    for c in stable:
        for c_tilde in (value for value in unstable if value < c):
            times = np.linspace(0.0, concealment.displacement_bound(c, c_tilde), 200)
            g = concealment.displacement_difference(times, c, c_tilde, config.B, config.X0)
            checks.append(np.all(g <= 0))
    return bool(checks) and all(checks)


def comparison_table(paths: dict[tuple[float, float], np.ndarray], table: pd.DataFrame) -> list[dict]:
    """Compare with the values and statements attached to Figure 1."""
    final = table.set_index("c")[f"ensemble_mean_t{config.EXP2_REPORT_TIMES[-1]}"]
    rows = [
        reporting.numeric_row(
            f"ensemble mean at final time, c = {c:g}", paper, float(final[c]), "Figure 1 (plot)")
        for c, paper in PAPER_FINAL_MEAN.items()
    ]
    early = slice(0, 11)
    critical = paths[0.0, 1.0][:, early]
    barely = paths[-0.02, 1.0][:, early]
    closeness = np.sqrt(np.mean((barely - critical) ** 2) / np.mean((critical - config.X0) ** 2))
    rows.append(reporting.claim_row(
        "barely negative c: paths close to the c = 0 paths up to t = 10 (RMS ratio < 0.25)",
        bool(closeness < 0.25), "Sec. 3.3", f"ratio {closeness:.3f}"))
    rows.append(reporting.claim_row(
        "more negative c gives the stronger divergence of the ensemble mean",
        bool(abs(final[-0.05]) > abs(final[-0.02])), "Figure 1"))
    centred = [
        abs(x[:, 10:].mean()) < x[:, 10:].std() for (c, _), x in paths.items() if c > 0
    ]
    rows.append(reporting.claim_row(
        "stable paths oscillate around the equilibrium 0", all(centred), "Figure 1"))
    rows.append(reporting.claim_row(
        "slightly negative c: smaller initial absolute mean displacement than positive c",
        theorem1_holds_for_panels(), "Sec. 3.3, Theorem 1"))
    return rows


def plot_figure1(paths: dict[tuple[float, float], np.ndarray], results_dir: Path) -> None:
    """Six-panel reproduction of Figure 1."""
    times = config.EXP2_DT * np.arange(config.EXP2_N_POINTS)
    fig, axes = plt.subplots(3, 2, figsize=(11, 11))
    for axis, ((c, sigma), x) in zip(axes.ravel(), paths.items()):
        axis.plot(times, x.T, color=reporting.regime_color(c), alpha=0.5, lw=0.8)
        axis.plot(times, x.mean(axis=0), color="black", lw=2.0, label="ensemble mean")
        axis.set_title(f"c = {c:g}, sigma = {sigma:g}")
        axis.set_xlabel("time step t")
        axis.set_ylabel("x_t")
        axis.legend(loc="upper left")
    fig.suptitle("Euler-Maruyama trajectories (Figure 1): blue stable, grey critical, red unstable")
    reporting.save_figure(fig, "exp2_figure1", results_dir)


def run(results_dir: Path = reporting.RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """Run the experiment and write its tables and figure to ``results_dir``."""
    paths = simulate(figure1_noise())
    table = reporting.save_table(summary_table(paths), "exp2_panel_statistics", results_dir)
    sensitivity = reporting.save_table(
        seed_sensitivity(paths), "exp2_seed_sensitivity", results_dir)
    comparison = reporting.save_table(
        comparison_table(paths, table), "exp2_comparison", results_dir)
    plot_figure1(paths, results_dir)
    return {"panels": table, "sensitivity": sensitivity, "comparison": comparison}


def main() -> None:
    """Command-line entry point."""
    tables = run()
    print(tables["panels"].T.to_string())
    print(tables["sensitivity"].to_string(index=False))
    print(tables["comparison"][["metric", "paper", "replication", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
