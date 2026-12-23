"""Experiment 3: concealment of instability under the absolute mean
displacement (Theorem 1, Figure 2(a)-(b)).

Run with ``python -m exp.exp3``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic
from src import concealment, config, ou_process, reporting, schemes

# Theorem 1 bounds quoted in Sec. 3.3, keyed by c~.
PAPER_BOUNDS = {0.05: 5.1, 0.02: 8.5}
# Unstable displacement for c = -0.05 read from Figure 2(b), keyed by t.
PAPER_DISPLACEMENT = {10.0: 0.15, 20.0: 0.40, 40.0: 1.50}
# Unstable displacement for c = -0.02, read from Figure 2(b): (t, value).
PAPER_DISPLACEMENT_SLOW = (60.0, 0.6)


def displacement(t: np.ndarray | float, c: float) -> np.ndarray:
    """|E[x_t - x0]| for the paper's b and x0."""
    return ou_process.abs_mean_displacement(t, c, config.B, config.X0)


def theorem1_table() -> pd.DataFrame:
    """Bound, actual crossing and check of g <= 0 on [0, bound] for each c~."""
    c = config.EXP3_C_STABLE
    rows = []
    for c_tilde in config.EXP3_C_TILDE_VALUES:
        bound = concealment.displacement_bound(c, c_tilde)
        times = np.linspace(0.0, bound, 1001)
        g = concealment.displacement_difference(times, c, c_tilde, config.B, config.X0)
        f = np.exp(c_tilde * times) + np.exp(-c * times) - 2.0
        crossing = concealment.displacement_crossing_time(c, c_tilde)
        rows.append({
            "c": c, "c_tilde": c_tilde, "bound": bound, "crossing_time": crossing,
            "crossing_over_bound": crossing / bound,
            "max_g_on_bound_interval": g.max(),
            "argmin_f": times[np.argmin(f)],
            "f_at_bound": f[-1],
            "stable_plateau": abs(config.X0 - config.B),
            "stable_displacement_at_crossing": float(displacement(crossing, c)),
        })
    return pd.DataFrame(rows)


def limit_table() -> pd.DataFrame:
    """Growth of the bound and of the crossing time as c~ -> 0+."""
    c = config.EXP3_C_STABLE
    return pd.DataFrame([
        {"c_tilde": c_tilde,
         "bound": concealment.displacement_bound(c, c_tilde),
         "crossing_time": concealment.displacement_crossing_time(c, c_tilde)}
        for c_tilde in config.EXP3_C_TILDE_LIMIT
    ])


def deviation_table() -> pd.DataFrame:
    """Dependence of the crossing time and displacement size on |x0 - b|."""
    c = config.EXP3_C_STABLE
    rows = []
    for c_tilde in config.EXP3_C_TILDE_VALUES:
        for deviation in config.EXP3_DEVIATIONS:
            x0 = config.B + deviation
            bound = concealment.displacement_bound(c, c_tilde)
            times = np.linspace(0.0, config.EXP3_T_PLOT, 601)
            stable = ou_process.abs_mean_displacement(times, c, config.B, x0)
            unstable = ou_process.abs_mean_displacement(times, -c_tilde, config.B, x0)
            rows.append({
                "c_tilde": c_tilde,
                "abs_x0_minus_b": deviation,
                "crossing_time": np.nan if deviation == 0 else
                concealment.displacement_crossing_from_curves(c, c_tilde, config.B, x0),
                "bound": bound,
                "max_stable_displacement": stable.max(),
                "max_unstable_displacement": unstable.max(),
            })
    return pd.DataFrame(rows)


def sample_paths() -> tuple[np.ndarray, np.ndarray]:
    """Trajectories of Figure 2(a): stable (c, sigma=1) and unstable (-0.05, sigma=0.3)."""
    n_steps = int(round(config.EXP3_T_MAX / config.EXP3_DT))
    pair = []
    for index, (c, sigma) in enumerate((
        (config.EXP3_C_STABLE, config.EXP3_SIGMA_STABLE),
        (-config.EXP3_C_TILDE_VALUES[0], config.EXP3_SIGMA_UNSTABLE),
    )):
        noise = generate_synthetic.pcg64_noise(
            [config.EXP3_SEED, index], config.EXP3_N_PATHS, n_steps)
        pair.append(schemes.exact_paths(
            noise, c, sigma, config.B, config.X0, config.EXP3_DT))
    return pair[0], pair[1]


def empirical_table(
    paths: tuple[np.ndarray, np.ndarray], n_ensemble: int, dt: float
) -> pd.DataFrame:
    """Share of the guaranteed window in which the simulated unstable displacement
    is below the stable one, for the plotted paths and for a large ensemble.
    """
    c = config.EXP3_C_STABLE
    n_steps = int(round(config.EXP3_T_MAX / dt))

    def ensemble(index: int, rate: float, sigma: float) -> np.ndarray:
        rng = generate_synthetic.pcg64_generator([config.EXP3_SEED, 100 + index])
        moments = schemes.exact_ensemble_moments(
            rng, n_ensemble, n_steps, rate, sigma, config.B, config.X0, dt)
        return np.abs(moments["mean"] - config.X0)

    times = dt * np.arange(n_steps + 1)
    stable = ensemble(0, c, config.EXP3_SIGMA_STABLE)
    stable_few = np.abs(paths[0].mean(axis=0) - config.X0)
    few_times = config.EXP3_DT * np.arange(paths[0].shape[1])
    rows = []
    for index, c_tilde in enumerate(config.EXP3_C_TILDE_VALUES, start=1):
        unstable = ensemble(index, -c_tilde, config.EXP3_SIGMA_UNSTABLE)
        bound = concealment.displacement_bound(c, c_tilde)
        window = (times > 0) & (times <= bound)
        above = times[(times > bound) & (unstable > stable)]
        row = {
            "c_tilde": c_tilde,
            "n_paths": n_ensemble,
            "fraction_unstable_below_in_bound_window": np.mean(unstable[window] <= stable[window]),
            "empirical_crossing_time": above[0] if above.size else np.nan,
            "analytical_crossing_time": concealment.displacement_crossing_time(c, c_tilde),
        }
        if index == 1:  # Figure 2(a) simulates only the first unstable rate.
            few = np.abs(paths[1].mean(axis=0) - config.X0)
            few_window = (few_times > 0) & (few_times <= bound)
            row["fraction_below_with_plotted_paths"] = np.mean(
                few[few_window] <= stable_few[few_window])
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(
    theorem: pd.DataFrame, limit: pd.DataFrame, deviations: pd.DataFrame, empirical: pd.DataFrame
) -> list[dict]:
    """Compare with Sec. 3.2-3.3 and Figure 2(b)."""
    c_tilde = config.EXP3_C_TILDE_VALUES[0]
    rows = [
        reporting.numeric_row(
            f"Theorem 1 bound, c~ = {row.c_tilde:g}", PAPER_BOUNDS[row.c_tilde], row.bound,
            "Sec. 3.3")
        for row in theorem.itertuples()
    ]
    rows += [
        reporting.numeric_row(
            f"unstable displacement at t = {t:g}, c = -{c_tilde:g}", paper,
            float(displacement(t, -c_tilde)), "Figure 2(b) (plot)")
        for t, paper in PAPER_DISPLACEMENT.items()
    ]
    t_slow, paper_slow = PAPER_DISPLACEMENT_SLOW
    c_slow = config.EXP3_C_TILDE_VALUES[1]
    rows.append(reporting.numeric_row(
        f"unstable displacement at t = {t_slow:g}, c = -{c_slow:g}", paper_slow,
        float(displacement(t_slow, -c_slow)), "Figure 2(b) (plot)"))
    rows.append(reporting.claim_row(
        "unstable displacement <= stable displacement on [0, bound]",
        bool((theorem.max_g_on_bound_interval <= 0).all()), "Theorem 1"))
    rows.append(reporting.claim_row(
        "the curves cross much later than the bound",
        bool((theorem.crossing_over_bound > 2).all()), "Sec. 3.2, Figure 2(b)",
        "crossing/bound " + ", ".join(f"{v:.2f}" for v in theorem.crossing_over_bound)))
    rows.append(reporting.claim_row(
        "bound and crossing time grow without limit as c~ -> 0+",
        bool(limit.bound.is_monotonic_increasing and limit.crossing_time.is_monotonic_increasing
             and limit.bound.iloc[-1] > 10 * limit.bound.iloc[0]), "Theorem 1"))
    spread = deviations.dropna().groupby("c_tilde").crossing_time.agg(np.ptp)
    rows.append(reporting.claim_row(
        "crossing time independent of |x0 - b|", bool(spread.max() < 1e-6), "Sec. 3.2",
        f"largest spread {spread.max():.1e}"))
    zero = deviations[deviations.abs_x0_minus_b == 0]
    rows.append(reporting.claim_row(
        "both displacements vanish identically for x0 = b",
        bool((zero[["max_stable_displacement", "max_unstable_displacement"]] == 0).all().all()),
        "Sec. 3.2"))
    rows.append(reporting.claim_row(
        "simulated ensemble: unstable displacement below stable one within the bound",
        bool((empirical.fraction_unstable_below_in_bound_window > 0.99).all()),
        "Sec. 3.3",
        "share of grid times " + ", ".join(
            f"{v:.3f}" for v in empirical.fraction_unstable_below_in_bound_window)))
    return rows


def plot_figure(paths: tuple[np.ndarray, np.ndarray], results_dir: Path) -> None:
    """Figure 2(a) sample paths and 2(b) displacement curves."""
    c = config.EXP3_C_STABLE
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5))
    path_times = config.EXP3_DT * np.arange(paths[0].shape[1])
    for x, color, label in (
        (paths[0], reporting.STABLE_COLOR, f"stable c = {c:g}, sigma = {config.EXP3_SIGMA_STABLE:g}"),
        (paths[1], reporting.UNSTABLE_COLOR,
         f"unstable c = -{config.EXP3_C_TILDE_VALUES[0]:g}, sigma = {config.EXP3_SIGMA_UNSTABLE:g}"),
    ):
        lines = left.plot(path_times, x.T, color=color, lw=0.6, alpha=0.6)
        lines[0].set_label(label)
    left.set(title="(a) sample paths", xlabel="time t", ylabel="x_t")
    left.legend(loc="upper left")

    times = np.linspace(0.0, config.EXP3_T_PLOT, 1201)[1:]
    right.plot(times, displacement(times, c), color=reporting.STABLE_COLOR, label=f"c = {c:g}")
    for c_tilde, style in zip(config.EXP3_C_TILDE_VALUES, ("-", "--")):
        right.plot(times, displacement(times, -c_tilde), color=reporting.UNSTABLE_COLOR,
                   ls=style, label=f"c = -{c_tilde:g}")
        right.axvline(concealment.displacement_bound(c, c_tilde), color="black", ls=":")
    right.set(title="(b) absolute mean displacement (dotted: Theorem 1 bounds)",
              xlabel="time t", ylabel="|E[x_t - x_0]|", yscale="log")
    right.legend()
    reporting.save_figure(fig, "exp3_figure2ab", results_dir)


def run(
    results_dir: Path = reporting.RESULTS_DIR,
    n_ensemble: int = config.EXP3_N_ENSEMBLE,
    ensemble_dt: float = config.EXP3_DT,
) -> dict[str, pd.DataFrame]:
    """Run the experiment and write its tables and figure to ``results_dir``."""
    paths = sample_paths()
    tables = {
        "theorem1": reporting.save_table(theorem1_table(), "exp3_theorem1", results_dir),
        "limit": reporting.save_table(limit_table(), "exp3_bound_limit", results_dir),
        "deviations": reporting.save_table(
            deviation_table(), "exp3_initial_deviation", results_dir),
        "empirical": reporting.save_table(
            empirical_table(paths, n_ensemble, ensemble_dt), "exp3_simulation", results_dir),
    }
    tables["comparison"] = reporting.save_table(
        comparison_table(tables["theorem1"], tables["limit"], tables["deviations"],
                         tables["empirical"]),
        "exp3_comparison", results_dir)
    plot_figure(paths, results_dir)
    return tables


def main() -> None:
    """Command-line entry point."""
    for name, table in run().items():
        print(f"--- {name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
