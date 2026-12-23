"""Experiment 5: concealed instability for the pair (0.7, 5) and (-0.05, 1),
apparent-calm window and indicator crossing times (Figure 3).

Run with ``python -m exp.exp5``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic
from src import concealment, config, ou_process, reporting, schemes

# Values stated in Sec. 3.3 and the caption of Figure 3.
PAPER = {"t_std": 10.0, "variance_bound": 2.1, "displacement_bound": 3.5,
         "displacement_crossing": 14.0, "stable_asymptotic_std": 4.2}
# (c, sigma) of less extreme unstable processes for the widening of both windows;
# not specified in the paper.
NARROWER_UNSTABLE = ((-0.05, 1.0), (-0.02, 1.0), (-0.05, 0.5), (-0.02, 0.5), (-0.005, 0.2))


def crossing_times() -> pd.DataFrame:
    """Bounds and crossing times for the pair of Figure 3."""
    (c_s, sigma_s), (c_u, sigma_u) = config.EXP5_STABLE, config.EXP5_UNSTABLE
    return pd.DataFrame([{
        "t_std": concealment.variance_crossing_time(c_s, sigma_s, c_u, sigma_u),
        "variance_bound": concealment.variance_bound(c_s, sigma_s, c_u, sigma_u),
        "displacement_bound": concealment.displacement_bound(c_s, -c_u),
        "displacement_crossing": concealment.displacement_crossing_time(c_s, -c_u),
        "envelope_exit": concealment.envelope_exit_time(
            config.EXP5_STABLE, config.EXP5_UNSTABLE, config.B, config.X0, config.EXP5_N_SD),
        "stable_asymptotic_std": sigma_s / np.sqrt(2 * c_s),
    }])


def widening_table() -> pd.DataFrame:
    """Both concealment windows for unstable processes with smaller |c| or sigma."""
    c_s, sigma_s = config.EXP5_STABLE
    return pd.DataFrame([
        {"c_unstable": c_u, "sigma_unstable": sigma_u,
         "t_std": concealment.variance_crossing_time(c_s, sigma_s, c_u, sigma_u),
         "displacement_crossing": concealment.displacement_crossing_time(c_s, -c_u)}
        for c_u, sigma_u in NARROWER_UNSTABLE
    ])


def sample_paths() -> tuple[np.ndarray, np.ndarray]:
    """Trajectories of Figure 3(a): 9 stable and 11 unstable."""
    n_steps = int(round(config.EXP5_T_MAX / config.EXP5_DT))
    pair = []
    for index, ((c, sigma), n_paths) in enumerate((
        (config.EXP5_STABLE, config.EXP5_N_STABLE),
        (config.EXP5_UNSTABLE, config.EXP5_N_UNSTABLE),
    )):
        noise = generate_synthetic.pcg64_noise([config.EXP5_SEED, index], n_paths, n_steps)
        pair.append(schemes.exact_paths(noise, c, sigma, config.B, config.X0, config.EXP5_DT))
    return pair[0], pair[1]


def path_statistics(paths: tuple[np.ndarray, np.ndarray], t_std: float) -> pd.DataFrame:
    """Spread of the plotted trajectories inside and after the apparent-calm window."""
    times = config.EXP5_DT * np.arange(paths[0].shape[1])
    calm = times <= t_std
    rows = []
    for label, x in zip(("stable", "unstable"), paths):
        rows.append({
            "process": label, "n_paths": x.shape[0],
            "rms_deviation_from_b_calm": np.sqrt(np.mean((x[:, calm] - config.B) ** 2)),
            "max_abs_calm": np.abs(x[:, calm]).max(),
            "rms_deviation_from_b_after": np.sqrt(np.mean((x[:, ~calm] - config.B) ** 2)),
            "max_abs_after": np.abs(x[:, ~calm]).max(),
        })
    return pd.DataFrame(rows)


def ensemble_check(n_paths: int, dt: float) -> pd.DataFrame:
    """Ensemble moments of both processes against eqs. (19)-(20)."""
    n_steps = int(round(config.EXP5_T_MAX / dt))
    rows = []
    for index, (c, sigma) in enumerate((config.EXP5_STABLE, config.EXP5_UNSTABLE)):
        rng = generate_synthetic.pcg64_generator([config.EXP5_SEED, 100 + index])
        data = schemes.exact_ensemble_moments(
            rng, n_paths, n_steps, c, sigma, config.B, config.X0, dt)
        times = data["times"][1:]
        var = ou_process.variance(times, c, sigma)
        z_mean = (data["mean"][1:] - ou_process.mean(times, c, config.B, config.X0)) / np.sqrt(
            var / n_paths)
        rows.append({"c": c, "sigma": sigma, "n_paths": n_paths,
                     "max_abs_z_mean": np.abs(z_mean).max(),
                     "max_rel_error_var": np.abs(data["var"][1:] / var - 1).max()})
    return pd.DataFrame(rows)


def comparison_table(times_row: pd.Series, widening: pd.DataFrame) -> list[dict]:
    """Compare with Sec. 3.3 and Figure 3."""
    source = "Sec. 3.3, Figure 3"
    labels = {
        "t_std": "standard deviation crossing T_std",
        "variance_bound": "Theorem 3 bound",
        "displacement_bound": "Theorem 1 bound T_|Delta|",
        "displacement_crossing": "displacement crossing time",
        "stable_asymptotic_std": "stable asymptotic standard deviation",
    }
    rows = [
        reporting.numeric_row(label, PAPER[key], float(times_row[key]), source)
        for key, label in labels.items()
    ]
    (c_s, sigma_s), (c_u, sigma_u) = config.EXP5_STABLE, config.EXP5_UNSTABLE
    before_std = np.linspace(0.0, times_row.t_std, 1001)[1:-1]
    rows.append(reporting.claim_row(
        "unstable standard deviation smaller before T_std",
        bool(np.all(ou_process.std(before_std, c_u, sigma_u)
                    < ou_process.std(before_std, c_s, sigma_s))), source))
    before_disp = np.linspace(0.0, times_row.displacement_crossing, 1001)[1:-1]
    rows.append(reporting.claim_row(
        "unstable absolute mean displacement smaller before its crossing",
        bool(np.all(
            ou_process.abs_mean_displacement(before_disp, c_u, config.B, config.X0)
            < ou_process.abs_mean_displacement(before_disp, c_s, config.B, config.X0))), source))
    rows.append(reporting.claim_row(
        "displacement conceals the instability longer than standard deviation",
        bool(times_row.displacement_crossing > times_row.t_std), source))
    rows.append(reporting.claim_row(
        "unstable +/- 2 SD envelope inside the stable one during the apparent calm (T ~ 10)",
        bool(reporting.numeric_verdict(PAPER["t_std"], times_row.envelope_exit) == "reproduced"),
        source, f"envelope leaves at t = {times_row.envelope_exit:.2f}"))
    ordered = widening.sort_values(["c_unstable", "sigma_unstable"], ascending=[True, False])
    base, smallest = ordered.iloc[0], ordered.iloc[-1]
    rows.append(reporting.claim_row(
        "both windows widen when |c| and sigma of the unstable process are reduced",
        bool(smallest.t_std > base.t_std
             and smallest.displacement_crossing > base.displacement_crossing), source))
    return rows


def plot_figure(
    paths: tuple[np.ndarray, np.ndarray], times_row: pd.Series, results_dir: Path
) -> None:
    """Figure 3: trajectories with envelopes (a) and risk measures (b)."""
    times = config.EXP5_DT * np.arange(paths[0].shape[1])
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5))
    for x, (c, sigma) in zip(paths, (config.EXP5_STABLE, config.EXP5_UNSTABLE)):
        color = reporting.regime_color(c)
        label = f"{'stable' if c > 0 else 'unstable'} c = {c:g}, sigma = {sigma:g}"
        left.plot(times, x.T, color=color, lw=0.5, alpha=0.45)
        mean = ou_process.mean(times, c, config.B, config.X0)
        band = config.EXP5_N_SD * ou_process.std(times, c, sigma)
        left.plot(times, mean, color=color, lw=2.5, label=label)
        left.plot(times, mean + band, color=color, lw=2.0, ls="--")
        left.plot(times, mean - band, color=color, lw=2.0, ls="--")
        right.plot(times[1:], ou_process.std(times[1:], c, sigma), color=color, ls="--",
                   label=f"standard deviation, c = {c:g}")
        right.plot(times[1:], ou_process.abs_mean_displacement(times[1:], c, config.B, config.X0),
                   color=color, label=f"|mean displacement|, c = {c:g}")
    left.axvspan(0.0, times_row.t_std, color="gold", alpha=0.2, label="apparent calm")
    band = config.EXP5_N_SD * ou_process.std(times, *config.EXP5_UNSTABLE)
    limit = 1.05 * max(np.abs(paths[0]).max(), np.abs(paths[1]).max(), band.max())
    left.set(title="(a) trajectories, means and mean +/- 2 SD", xlabel="time t",
             ylabel="x_t", ylim=(-limit, limit))
    left.legend(loc="upper left")
    for value, label in ((times_row.displacement_bound, "T_|Delta|"), (times_row.t_std, "T_std")):
        right.axvline(value, color="black", ls=":")
        right.annotate(f"{label} = {value:.1f}", (value, 1.5e-3), rotation=90, ha="right")
    right.set(title="(b) risk measures", xlabel="time t", yscale="log", ylim=(1e-3, None))
    right.legend(loc="lower right")
    reporting.save_figure(fig, "exp5_figure3", results_dir)


def run(
    results_dir: Path = reporting.RESULTS_DIR,
    n_ensemble: int = config.EXP5_N_ENSEMBLE,
    ensemble_dt: float = config.EXP5_DT,
) -> dict[str, pd.DataFrame]:
    """Run the experiment and write its tables and figure to ``results_dir``."""
    paths = sample_paths()
    times = reporting.save_table(crossing_times(), "exp5_crossing_times", results_dir)
    times_row = times.iloc[0]
    widening = reporting.save_table(widening_table(), "exp5_window_widening", results_dir)
    tables = {
        "crossing_times": times,
        "widening": widening,
        "paths": reporting.save_table(
            path_statistics(paths, times_row.t_std), "exp5_path_statistics", results_dir),
        "simulation": reporting.save_table(
            ensemble_check(n_ensemble, ensemble_dt), "exp5_simulation", results_dir),
        "comparison": reporting.save_table(
            comparison_table(times_row, widening), "exp5_comparison", results_dir),
    }
    plot_figure(paths, times_row, results_dir)
    return tables


def main() -> None:
    """Command-line entry point."""
    for name, table in run().items():
        print(f"--- {name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
