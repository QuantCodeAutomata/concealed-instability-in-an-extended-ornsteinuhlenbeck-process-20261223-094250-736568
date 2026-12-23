import numpy as np
import pytest

from src import concealment, ou_process


@pytest.mark.parametrize("c_tilde, bound", ((0.05, 5.1), (0.02, 8.5)))
def test_theorem1_bounds_of_figure_2b(c_tilde, bound):
    assert concealment.displacement_bound(0.3, c_tilde) == pytest.approx(bound, abs=0.05)


def test_displacement_is_concealed_up_to_the_crossing():
    crossing = concealment.displacement_crossing_time(0.3, 0.05)
    assert crossing > concealment.displacement_bound(0.3, 0.05)
    before = np.linspace(0.01, crossing - 0.01, 500)
    assert np.all(concealment.displacement_difference(before, 0.3, 0.05, 0.0, 0.25) < 0)
    assert concealment.displacement_difference(crossing + 0.01, 0.3, 0.05, 0.0, 0.25) > 0


@pytest.mark.parametrize("x0", (0.05, 5.0, -3.0))
def test_crossing_time_is_independent_of_initial_deviation(x0):
    assert concealment.displacement_crossing_from_curves(0.3, 0.05, 0.0, x0) == pytest.approx(
        concealment.displacement_crossing_time(0.3, 0.05), rel=1e-9
    )


def test_displacement_bound_diverges_for_small_unstable_rate():
    bounds = [concealment.displacement_bound(0.3, c) for c in (0.1, 0.01, 1e-4, 1e-8)]
    assert np.all(np.diff(bounds) > 0)
    assert bounds[-1] > 50


@pytest.mark.parametrize("sigma_hat", (0.5, 0.3, 0.15, 0.01))
def test_theorem3_crossing_lies_beyond_the_bound(sigma_hat):
    args = (0.3, 1.0, -0.05, sigma_hat)
    crossing = concealment.variance_crossing_time(*args)
    assert crossing > concealment.variance_bound(*args)
    assert np.all(concealment.variance_difference(np.linspace(0.01, crossing - 0.01, 300), *args) < 0)
    assert concealment.variance_difference(crossing + 0.01, *args) > 0


def test_theorem2_equal_volatility_detects_instability_immediately():
    t = np.linspace(1e-3, 60.0, 1000)
    assert np.all(concealment.variance_difference(t, 0.3, 1.0, -0.05, 1.0) > 0)


def test_envelope_exit_time_is_where_the_envelopes_touch():
    time = concealment.envelope_exit_time((0.7, 5.0), (-0.05, 1.0), 0.0, 0.25, 2.0)
    upper = [
        ou_process.mean(time, c, 0.0, 0.25) + 2.0 * ou_process.std(time, c, sigma)
        for c, sigma in ((-0.05, 1.0), (0.7, 5.0))
    ]
    assert upper[0] == pytest.approx(upper[1], rel=1e-9)


@pytest.mark.parametrize(
    "function, args",
    (
        (concealment.displacement_bound, (0.3, 0.3)),
        (concealment.displacement_crossing_from_curves, (0.3, 0.05, 1.0, 1.0)),
        (concealment.variance_bound, (0.3, 1.0, -0.05, 1.0)),
    ),
)
def test_theorem_assumptions_are_enforced(function, args):
    with pytest.raises(ValueError):
        function(*args)
