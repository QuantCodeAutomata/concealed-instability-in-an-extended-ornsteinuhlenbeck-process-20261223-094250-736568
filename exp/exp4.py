"""Experiment 4: variance as an instability detector with equal volatility
(Theorem 2) and with a less volatile unstable process (Theorem 3), Figure 2(c)-(d).

Run with ``python -m exp.exp4``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic
from src import concealment, config, ou_process, reporting, schemes

# Crossing times of Figure 2(d) stated in Sec. 3.3, keyed by sigma_hat.
PAPER_CROSSING = {0.3: 10.5, 0.15: 21.0}
# Unstable variance for sigma = 1 read from Figure 2(c), keyed by t.
PAPER_UNSTABLE_VARIANCE = {3.0: 3.0, 8.0: 12.0, 15.0: 35.0}


def dense_times() -> np.ndarray:
    """Analytical evaluation grid."""
    return np.linspace(0.0, config.EXP4_T_DENSE, config.EXP4_N_DENSE)


def theorem2_table() -> pd.DataFrame:
    """g = Var(stable) - Var(unstable) and the function f of the proof, equal sigma."""
    c, _ = config.EXP4_STABLE
    c_tilde, sigma = -config.EXP4_C_UNSTABLE, config.EXP4_SIGMA_EQUAL
    times = dense_times()
    g = -concealment.variance_difference(times, c, sigma, -c_tilde, sigma)
    f = c * np.exp(2 * c_tilde * times) + c_tilde * np.exp(-2 * c * times) - (c_tilde + c)
    stable = ou_process.variance(times, c, sigma)
    return pd.DataFrame([{
        "c": c, "c_tilde": c_tilde, "sigma": sigma,
        "max_g": g.max(), "max_g_positive_t": g[1:].max(),
        "f0": f[0], "min_diff_f": np.diff(f).min(),
        "stable_variance_bound": sigma**2 / (2 * c),
        "max_stable_variance": stable.max(),
        "unstable_variance_t60": float(ou_process.variance(times[-1], -c_tilde, sigma)),
    }])


def monotonicity_table() -> pd.DataFrame:
    """Var(x_t) must decrease strictly in c at fixed sigma and t (eq. 21)."""
    rates = np.linspace(*config.EXP4_MONOTONICITY_C_RANGE, 601)
    rows = []
    for t in config.EXP4_MONOTONICITY_TIMES:
        values = np.array([ou_process.variance(t, c, config.EXP4_SIGMA_EQUAL) for c in rates])
        rows.append({"t": t, "c_min": rates[0], "c_max": rates[-1],
                     "max_increment_in_c": np.diff(values).max(),
                     "strictly_decreasing": bool(np.all(np.diff(values) < 0))})
    return pd.DataFrame(rows)


def theorem3_table(sigma_hats: tuple[float, ...]) -> pd.DataFrame:
    """f(0), f'(0), guaranteed bound and actual crossing for each sigma_hat."""
    c, sigma = config.EXP4_STABLE
    c_hat = config.EXP4_C_UNSTABLE
    step = 1e-6
    rows = []
    for sigma_hat in sigma_hats:
        bound = concealment.variance_bound(c, sigma, c_hat, sigma_hat)
        crossing = concealment.variance_crossing_time(c, sigma, c_hat, sigma_hat)
        times = np.linspace(0.0, bound, 1001)
        f = concealment.variance_difference(times, c, sigma, c_hat, sigma_hat)
        rows.append({
            "c": c, "sigma": sigma, "c_hat": c_hat, "sigma_hat": sigma_hat,
            "f0": f[0],
            "f_prime0_numerical": float(concealment.variance_difference(
                step, c, sigma, c_hat, sigma_hat)) / step,
            "f_prime0_analytical": sigma_hat**2 - sigma**2,
            "max_f_on_bound_interval": f.max(),
            "bound": bound, "crossing_time": crossing,
            "crossing_over_bound": crossing / bound,
        })
    return pd.DataFrame(rows)


def finite_window_table() -> pd.DataFrame:
    """Times after which each measure ranks the unstable process as the riskier one."""
    c, sigma = config.EXP4_STABLE
    c_hat = config.EXP4_C_UNSTABLE
    displacement_time = concealment.displacement_crossing_time(c, -c_hat)
    rows = []
    for sigma_hat in (config.EXP4_SIGMA_EQUAL, *config.EXP4_SIGMA_HATS):
        variance_time = 0.0 if sigma_hat >= sigma else concealment.variance_crossing_time(
            c, sigma, c_hat, sigma_hat)
        rows.append({
            "sigma_hat": sigma_hat,
            "variance_concealment_ends": variance_time,
            "displacement_concealment_ends": displacement_time,
            "both_rank_unstable_riskier_after": max(variance_time, displacement_time),
        })
    return pd.DataFrame(rows)


def simulate_variances(n_paths: int, dt: float) -> dict[tuple[float, float], dict]:
    """Ensemble moments with the exact scheme for every process of Figure 2(c)-(d)."""
    stable = config.EXP4_STABLE
    processes = [stable] + [
        (config.EXP4_C_UNSTABLE, sigma)
        for sigma in (config.EXP4_SIGMA_EQUAL, *config.EXP4_SIGMA_HATS)
    ]
    n_steps = int(round(config.EXP4_T_MAX / dt))
    return {
        (c, sigma): schemes.exact_ensemble_moments(
            generate_synthetic.pcg64_generator([config.EXP4_SEED, index]),
            n_paths, n_steps, c, sigma, config.B, config.X0, dt)
        for index, (c, sigma) in enumerate(processes)
    }


def simulation_table(moments: dict[tuple[float, float], dict], n_paths: int) -> pd.DataFrame:
    """Agreement of ensemble variances with eq. (20) and simulated crossing times."""
    stable = moments[config.EXP4_STABLE]
    rows = []
    for (c, sigma), data in moments.items():
        times = data["times"][1:]
        analytical = ou_process.variance(times, c, sigma)
        row = {"c": c, "sigma": sigma, "n_paths": n_paths,
               "max_rel_error_var": np.abs(data["var"][1:] / analytical - 1).max(),
               "max_abs_z_var": np.abs(
                   (data["var"][1:] / analytical - 1) / np.sqrt(2 / (n_paths - 1))).max()}
        if c < 0:
            above = times[data["var"][1:] > stable["var"][1:]]
            row["simulated_crossing_time"] = above[0] if above.size else np.nan
            row["simulated_always_above_stable"] = bool(above.size == times.size)
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(tables: dict[str, pd.DataFrame]) -> list[dict]:
    """Compare with Sec. 3.2-3.3 and Figure 2(c)-(d)."""
    theorem2 = tables["theorem2"].iloc[0]
    theorem3, sweep = tables["theorem3"], tables["sweep"]
    simulation = tables["simulation"].set_index(["c", "sigma"])
    rows = [
        reporting.numeric_row(
            f"variance crossing time, sigma_hat = {row.sigma_hat:g}",
            PAPER_CROSSING[row.sigma_hat], row.crossing_time, "Sec. 3.3, Figure 2(d)")
        for row in theorem3.itertuples()
    ]
    rows += [
        reporting.numeric_row(
            f"unstable variance at t = {t:g}, sigma = 1", paper,
            float(ou_process.variance(t, config.EXP4_C_UNSTABLE, config.EXP4_SIGMA_EQUAL)),
            "Figure 2(c) (plot)")
        for t, paper in PAPER_UNSTABLE_VARIANCE.items()
    ]
    rows.append(reporting.numeric_row(
        "stable variance plateau, c = 0.3, sigma = 1", 1.6, theorem2.stable_variance_bound,
        "Sec. 3.3, Figure 2(d) (plot)"))
    rows.append(reporting.claim_row(
        "equal sigma: stable variance <= unstable variance for all t",
        bool(theorem2.max_g <= 0 and theorem2.min_diff_f >= 0), "Theorem 2"))
    rows.append(reporting.claim_row(
        "variance strictly decreasing in c at common sigma",
        bool(tables["monotonicity"].strictly_decreasing.all()), "Sec. 3.2, eq. (21)"))
    rows.append(reporting.claim_row(
        "lower sigma_hat: f(0) = 0 and f'(0) < 0",
        bool((theorem3.f0 == 0).all() and (theorem3.f_prime0_numerical < 0).all()), "Theorem 3"))
    rows.append(reporting.claim_row(
        "variance crossing later than the guaranteed bound",
        bool((theorem3.crossing_time > theorem3.bound).all()), "Theorem 3",
        "bounds " + ", ".join(f"{v:.2f}" for v in theorem3.bound)))
    rows.append(reporting.claim_row(
        "concealment window grows without limit as sigma_hat -> 0",
        bool(sweep.bound.is_monotonic_increasing and sweep.crossing_time.is_monotonic_increasing
             and sweep.bound.iloc[-1] > 10 * sweep.bound.iloc[0]), "Theorem 3"))
    equal = simulation.loc[(config.EXP4_C_UNSTABLE, config.EXP4_SIGMA_EQUAL)]
    rows.append(reporting.claim_row(
        "simulated ensemble: equal sigma gives larger unstable variance at every step",
        bool(equal.simulated_always_above_stable), "Theorem 2"))
    simulated = simulation.loc[(config.EXP4_C_UNSTABLE, 0.3), "simulated_crossing_time"]
    rows.append(reporting.numeric_row(
        "simulated variance crossing time, sigma_hat = 0.3", PAPER_CROSSING[0.3], simulated,
        "Sec. 3.3"))
    finite = tables["finite_window"]
    rows.append(reporting.claim_row(
        "concealment is finite under both measures",
        bool(np.isfinite(finite.both_rank_unstable_riskier_after).all()), "Sec. 3.2"))
    return rows


def plot_figure(moments: dict[tuple[float, float], dict], results_dir: Path) -> None:
    """Figure 2(c)-(d) and the dependence of the variance on c."""
    times = dense_times()[1:]
    c, sigma = config.EXP4_STABLE
    c_hat = config.EXP4_C_UNSTABLE
    fig, (equal, lower, rate) = plt.subplots(1, 3, figsize=(17, 4.5))

    def draw(axis: plt.Axes, process: tuple[float, float], style: str) -> None:
        color = reporting.regime_color(process[0])
        axis.plot(times, ou_process.variance(times, *process), color=color, ls=style,
                  label=f"c = {process[0]:g}, sigma = {process[1]:g}")
        data = moments[process]
        stride = max(1, len(data["times"]) // 20)
        axis.plot(data["times"][stride::stride], data["var"][stride::stride], "o", ms=3, color=color)

    draw(equal, config.EXP4_STABLE, "-")
    draw(equal, (c_hat, config.EXP4_SIGMA_EQUAL), "-")
    equal.set_title("(c) equal volatility (markers: simulation)")
    draw(lower, config.EXP4_STABLE, "-")
    for sigma_hat, style in zip(config.EXP4_SIGMA_HATS, ("-", "--")):
        draw(lower, (c_hat, sigma_hat), style)
        lower.axvline(concealment.variance_crossing_time(c, sigma, c_hat, sigma_hat),
                      color="black", ls=":")
    lower.set_title("(d) lower unstable volatility (dotted: crossing times)")
    for axis in (equal, lower):
        axis.set(xlabel="time t", ylabel="Var(x_t)", yscale="log", ylim=(1e-2, None))
        axis.legend(loc="lower right")
    rates = np.linspace(*config.EXP4_MONOTONICITY_C_RANGE, 601)
    for t in config.EXP4_MONOTONICITY_TIMES:
        rate.plot(rates, [ou_process.variance(t, r, config.EXP4_SIGMA_EQUAL) for r in rates],
                  label=f"t = {t:g}")
    rate.set(title="Var(x_t) against c, sigma = 1", xlabel="reversion rate c",
             ylabel="Var(x_t)", yscale="log")
    rate.legend()
    reporting.save_figure(fig, "exp4_figure2cd", results_dir)


def run(
    results_dir: Path = reporting.RESULTS_DIR,
    n_paths: int = config.EXP4_N_PATHS,
    dt: float = config.EXP4_DT,
) -> dict[str, pd.DataFrame]:
    """Run the experiment and write its tables and figure to ``results_dir``."""
    moments = simulate_variances(n_paths, dt)
    raw = {
        "theorem2": theorem2_table(),
        "monotonicity": monotonicity_table(),
        "theorem3": theorem3_table(config.EXP4_SIGMA_HATS),
        "sweep": theorem3_table(config.EXP4_SIGMA_HAT_SWEEP),
        "finite_window": finite_window_table(),
        "simulation": simulation_table(moments, n_paths),
    }
    tables = {name: reporting.save_table(table, f"exp4_{name}", results_dir)
              for name, table in raw.items()}
    tables["comparison"] = reporting.save_table(
        comparison_table(tables), "exp4_comparison", results_dir)
    plot_figure(moments, results_dir)
    return tables


def main() -> None:
    """Command-line entry point."""
    for name, table in run().items():
        print(f"--- {name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
