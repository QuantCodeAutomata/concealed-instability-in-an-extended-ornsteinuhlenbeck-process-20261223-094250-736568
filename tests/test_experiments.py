"""Integration tests of the experiment workflows with small ensembles."""

import numpy as np
import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6


def assert_all_reproduced(comparison):
    failed = comparison[comparison.verdict == "not reproduced"]
    assert failed.empty, failed.metric.tolist()


def assert_saved(results_dir, prefix, tables, figure):
    assert (results_dir / f"{figure}.png").stat().st_size > 0
    assert (results_dir / f"{prefix}_comparison.csv").exists()
    assert all(not table.empty for table in tables.values())


def test_exp1_moments_match_for_all_signs_of_c(tmp_path):
    tables = exp1.run(tmp_path, n_paths=4_000, t_max=10.0, dt=0.5)
    assert_saved(tmp_path, "exp1", tables, "exp1_moments")
    assert set(tables["validation"].regime) == {"stable", "critical", "unstable"}
    assert_all_reproduced(tables["comparison"])


def test_exp2_figure1_panels(tmp_path):
    tables = exp2.run(tmp_path)
    assert_saved(tmp_path, "exp2", tables, "exp2_figure1")
    assert_all_reproduced(tables["comparison"])
    panels = tables["panels"].set_index("c")
    assert panels.ensemble_mean_t49[-0.05] < panels.ensemble_mean_t49[-0.02] < 0


def test_exp2_panels_share_one_noise_sample():
    paths = exp2.simulate(exp2.figure1_noise())
    assert all(x.shape == (18, 50) for x in paths.values())
    np.testing.assert_allclose(
        paths[(0.0, 1.0)][:, 1] - 0.25,
        (paths[(0.7, 5.0)][:, 1] - 0.25 * (1 - 0.7)) / 5.0,
    )


def test_exp3_concealment_under_displacement(tmp_path):
    tables = exp3.run(tmp_path, n_ensemble=50_000, ensemble_dt=0.5)
    assert_saved(tmp_path, "exp3", tables, "exp3_figure2ab")
    assert_all_reproduced(tables["comparison"])


def test_exp4_concealment_under_variance(tmp_path):
    tables = exp4.run(tmp_path, n_paths=20_000, dt=0.5)
    assert_saved(tmp_path, "exp4", tables, "exp4_figure2cd")
    exact = tables["comparison"][~tables["comparison"].metric.str.startswith("simulated")]
    assert_all_reproduced(exact)


def test_exp5_crossing_times_and_figure(tmp_path):
    tables = exp5.run(tmp_path, n_ensemble=20_000, ensemble_dt=0.5)
    assert_saved(tmp_path, "exp5", tables, "exp5_figure3")
    assert_all_reproduced(tables["comparison"])
    times = tables["crossing_times"].iloc[0]
    assert times.t_std == pytest.approx(10.0, rel=0.05)


def test_exp6_dispersion_limits(tmp_path):
    tables = exp6.run(tmp_path, n_paths=50_000, dt=0.5)
    assert_saved(tmp_path, "exp6", tables, "exp6_dispersion")
    assert_all_reproduced(tables["comparison"])
