"""Experiment 6: dispersion (coefficient of variation) of the extended OU
process and its limit in the stable and unstable regimes (Sec. 3.1, eq. 24).

Run with ``python -m exp.exp6``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic
from src import config, ou_process, reporting, schemes

RELATIVE_TOL = 1e-8


def limit_table() -> pd.DataFrame:
    """D(t) at |c| t = EXP6_LARGE_CT against the closed-form limit."""
    rows = []
    for c in (*config.EXP6_C_STABLE, *config.EXP6_C_UNSTABLE):
        for sigma in config.EXP6_SIGMA_VALUES:
            t_large = config.EXP6_LARGE_CT / abs(c)
            value = float(ou_process.dispersion(
                t_large, c, sigma, config.EXP6_B, config.EXP6_X0))
            limit = ou_process.asymptotic_dispersion(c, sigma, config.EXP6_B, config.EXP6_X0)
            rows.append({
                "c": c, "sigma": sigma, "b": config.EXP6_B, "x0": config.EXP6_X0,
                "t_large": t_large, "dispersion_t_large": value, "asymptotic_formula": limit,
                "rel_error": abs(value / limit - 1),
            })
    return pd.DataFrame(rows)


def rate_sweep() -> pd.DataFrame:
    """Asymptotic dispersion against |c| in both regimes."""
    rows = []
    rates = sorted({*config.EXP6_ABS_C_SWEEP, *config.EXP6_ABS_C_LARGE})
    for abs_c in rates:
        stable = ou_process.asymptotic_dispersion(
            abs_c, config.EXP6_SWEEP_SIGMA, config.EXP6_B, config.EXP6_X0)
        unstable = ou_process.asymptotic_dispersion(
            -abs_c, config.EXP6_SWEEP_SIGMA, config.EXP6_B, config.EXP6_X0)
        rows.append({"abs_c": abs_c, "D_stable": stable, "D_unstable": unstable})
    return pd.DataFrame(rows)


def deviation_sweep() -> pd.DataFrame:
    """Unstable asymptotic dispersion against |x0 - b|."""
    c = config.EXP6_SWEEP_C_UNSTABLE
    return pd.DataFrame([
        {"c": c, "sigma": config.EXP6_SWEEP_SIGMA, "abs_x0_minus_b": deviation,
         "D_unstable": ou_process.asymptotic_dispersion(
             c, config.EXP6_SWEEP_SIGMA, config.EXP6_B, config.EXP6_B + deviation)}
        for deviation in config.EXP6_DEVIATION_SWEEP
    ])


def caveat_table() -> pd.DataFrame:
    """D(t) growth when the mean in the denominator tends to zero."""
    cases = [
        ("stable, b = 0", config.EXP6_C_STABLE[1], 0.0, config.EXP6_X0),
        ("unstable, x0 = b", config.EXP6_C_UNSTABLE[1], config.EXP6_B, config.EXP6_B),
    ]
    rows = []
    for label, c, b, x0 in cases:
        times = np.array([10.0, 20.0, 30.0]) / abs(c)
        values = ou_process.dispersion(times, c, config.EXP6_SWEEP_SIGMA, b, x0)
        rows.append({
            "case": label, "c": c, "b": b, "x0": x0,
            "D_ct10": values[0], "D_ct20": values[1], "D_ct30": values[2],
            "asymptotic": ou_process.asymptotic_dispersion(c, config.EXP6_SWEEP_SIGMA, b, x0),
        })
    return pd.DataFrame(rows)


def simulation_table(n_paths: int, dt: float) -> pd.DataFrame:
    """Ensemble estimate of D at t = EXP6_T_CHECK against eq. (24)."""
    n_steps = int(round(config.EXP6_T_CHECK / dt))
    pairs = [(c, sigma) for sigma in config.EXP6_SIGMA_VALUES
             for c in (*config.EXP6_C_STABLE, *config.EXP6_C_UNSTABLE)]
    rows = []
    for index, (c, sigma) in enumerate(pairs):
        rng = generate_synthetic.pcg64_generator([config.EXP6_SEED, index])
        data = schemes.exact_ensemble_moments(
            rng, n_paths, n_steps, c, sigma, config.EXP6_B, config.EXP6_X0, dt)
        empirical = np.sqrt(data["var"][-1]) / abs(data["mean"][-1])
        analytical = float(ou_process.dispersion(
            config.EXP6_T_CHECK, c, sigma, config.EXP6_B, config.EXP6_X0))
        # Delta-method standard error of the sample coefficient of variation.
        standard_error = analytical * np.sqrt((0.5 + analytical**2) / n_paths)
        rows.append({
            "c": c, "sigma": sigma, "t": config.EXP6_T_CHECK, "n_paths": n_paths,
            "D_analytical": analytical, "D_empirical": empirical,
            "rel_error": abs(empirical / analytical - 1),
            "abs_z": abs(empirical - analytical) / standard_error,
        })
    return pd.DataFrame(rows)


def log_slope(x: pd.Series, y: pd.Series) -> float:
    """Slope of log y against log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def comparison_table(tables: dict[str, pd.DataFrame]) -> list[dict]:
    """Compare with the statements of Sec. 3.1."""
    limits, rates = tables["limits"], tables["rate_sweep"]
    deviations, caveat = tables["deviation_sweep"], tables["caveat"]
    rows = []
    for label, group in (("stable: D = sigma/(|b| sqrt(2c))", limits[limits.c > 0]),
                         ("unstable: D = sigma/(|x0-b| sqrt(-2c))", limits[limits.c < 0])):
        rows.append(reporting.claim_row(
            label, bool(group.rel_error.max() < RELATIVE_TOL), "Sec. 3.1",
            f"largest relative error {group.rel_error.max():.1e}"))
    small = rates[rates.abs_c <= 1.0]
    for regime in ("stable", "unstable"):
        slope = log_slope(small.abs_c, small[f"D_{regime}"])
        rows.append(reporting.claim_row(
            f"{regime}: small |c| gives large asymptotic dispersion",
            bool(small[f"D_{regime}"].is_monotonic_decreasing and abs(slope + 0.5) < 1e-6),
            "Sec. 3.1", f"log-log slope {slope:.3f}"))
    columns = ["D_stable", "D_unstable"]
    slopes = [log_slope(rates.abs_c, rates[column]) for column in columns]
    rows.append(reporting.claim_row(
        "dispersion vanishes as |c| grows",
        bool(all(rates[column].is_monotonic_decreasing for column in columns)
             and np.allclose(slopes, -0.5, atol=1e-6, rtol=0)),
        "Sec. 3.1",
        f"D proportional to |c|^-0.5 up to |c| = {rates.abs_c.max():g}"))
    slope = log_slope(deviations.abs_x0_minus_b, deviations.D_unstable)
    rows.append(reporting.claim_row(
        "unstable: smaller |x0 - b| gives greater asymptotic dispersion",
        bool(abs(slope + 1.0) < 1e-6), "Sec. 3.1", f"log-log slope {slope:.3f}"))
    rows.append(reporting.claim_row(
        "limit not finite for stable b = 0 and unstable x0 = b",
        bool(np.isinf(caveat.asymptotic).all() and (caveat.D_ct30 > 100 * caveat.D_ct10).all()),
        "Sec. 3.1"))
    simulation = tables["simulation"]
    rows.append(reporting.claim_row(
        "simulated D(t) agrees with eq. (24)", bool(simulation.abs_z.max() < 4.0), "eq. (24)",
        f"largest |z| {simulation.abs_z.max():.2f}"))
    return rows


def plot_figure(tables: dict[str, pd.DataFrame], results_dir: Path) -> None:
    """D(t), and the asymptotic dispersion against |c| and |x0 - b|."""
    fig, (paths, rate, deviation) = plt.subplots(1, 3, figsize=(17, 4.5))
    times = np.linspace(0.0, 100.0, 1001)
    sigma = config.EXP6_SWEEP_SIGMA
    for c, style in zip((*config.EXP6_C_STABLE, *config.EXP6_C_UNSTABLE),
                        ("-", "--", ":") * 2):
        line, = paths.plot(
            times, ou_process.dispersion(times, c, sigma, config.EXP6_B, config.EXP6_X0),
            color=reporting.regime_color(c), ls=style, label=f"c = {c:g}")
        paths.axhline(ou_process.asymptotic_dispersion(c, sigma, config.EXP6_B, config.EXP6_X0),
                      color=line.get_color(), lw=0.6, alpha=0.4)
    paths.set(title=f"D(t), b = {config.EXP6_B:g}, x0 = {config.EXP6_X0:g}, sigma = {sigma:g}",
              xlabel="time t", ylabel="D(t)")
    paths.legend()
    sweep = tables["rate_sweep"]
    rate.loglog(sweep.abs_c, sweep.D_stable, "o-", color=reporting.STABLE_COLOR, label="stable")
    rate.loglog(sweep.abs_c, sweep.D_unstable, "x--", color=reporting.UNSTABLE_COLOR,
                label="unstable")
    rate.set(title="asymptotic D against |c|", xlabel="|c|", ylabel="D")
    rate.legend()
    sweep = tables["deviation_sweep"]
    deviation.loglog(sweep.abs_x0_minus_b, sweep.D_unstable, "o-", color=reporting.UNSTABLE_COLOR,
                     label=f"unstable, c = {config.EXP6_SWEEP_C_UNSTABLE:g}")
    deviation.set(title="unstable asymptotic D against |x0 - b|", xlabel="|x0 - b|", ylabel="D")
    deviation.legend()
    reporting.save_figure(fig, "exp6_dispersion", results_dir)


def run(
    results_dir: Path = reporting.RESULTS_DIR,
    n_paths: int = config.EXP6_N_PATHS,
    dt: float = config.EXP6_DT,
) -> dict[str, pd.DataFrame]:
    """Run the experiment and write its tables and figure to ``results_dir``."""
    raw = {
        "limits": limit_table(),
        "rate_sweep": rate_sweep(),
        "deviation_sweep": deviation_sweep(),
        "caveat": caveat_table(),
        "simulation": simulation_table(n_paths, dt),
    }
    tables = {name: reporting.save_table(table, f"exp6_{name}", results_dir)
              for name, table in raw.items()}
    tables["comparison"] = reporting.save_table(
        comparison_table(tables), "exp6_comparison", results_dir)
    plot_figure(tables, results_dir)
    return tables


def main() -> None:
    """Command-line entry point."""
    for name, table in run().items():
        print(f"--- {name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
