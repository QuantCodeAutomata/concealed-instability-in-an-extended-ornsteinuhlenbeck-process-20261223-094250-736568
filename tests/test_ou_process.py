import numpy as np
import pytest
from scipy.integrate import quad

from src import ou_process

RATES = (0.7, 0.05, 0.0, -0.02, -0.05)


@pytest.mark.parametrize("c", RATES)
def test_variance_equals_integral_form(c):
    expected = 4.0 * quad(lambda u: np.exp(-2 * c * u), 0.0, 12.0)[0]
    assert ou_process.variance(12.0, c, 2.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("c", (1e-9, -1e-9, 1e-14))
def test_variance_is_continuous_at_critical_rate(c):
    assert ou_process.variance(3.0, c, 1.0) == pytest.approx(3.0, rel=1e-7)


@pytest.mark.parametrize("c", RATES)
def test_initial_moments(c):
    assert ou_process.mean(0.0, c, 1.0, 0.25) == pytest.approx(0.25)
    assert ou_process.variance(0.0, c, 5.0) == 0.0


def test_mean_direction_by_regime():
    t = np.linspace(0.0, 20.0, 50)
    assert np.all(np.diff(ou_process.mean(t, 0.3, 0.0, 1.0)) < 0)
    assert np.all(np.diff(ou_process.mean(t, -0.3, 0.0, 1.0)) > 0)
    np.testing.assert_allclose(ou_process.mean(t, 0.0, 0.0, 1.0), 1.0)


@pytest.mark.parametrize("c", RATES)
def test_mean_displacement_identity(c):
    t = np.linspace(0.0, 30.0, 31)
    np.testing.assert_allclose(
        ou_process.mean_displacement(t, c, 1.5, -0.5),
        ou_process.mean(t, c, 1.5, -0.5) - (-0.5),
        atol=1e-9,
    )


@pytest.mark.parametrize("t, sigma", ((-1.0, 1.0), (1.0, -1.0)))
def test_variance_rejects_invalid_input(t, sigma):
    with pytest.raises(ValueError):
        ou_process.variance(t, 0.3, sigma)


@pytest.mark.parametrize("c", (0.3, -0.05))
def test_dispersion_converges_to_asymptotic_value(c):
    assert ou_process.dispersion(40.0 / abs(c), c, 2.0, 1.0, 1.5) == pytest.approx(
        ou_process.asymptotic_dispersion(c, 2.0, 1.0, 1.5), rel=1e-10
    )


def test_asymptotic_dispersion_is_infinite_for_vanishing_mean():
    assert np.isinf(ou_process.asymptotic_dispersion(0.3, 1.0, 0.0, 0.25))
    assert np.isinf(ou_process.asymptotic_dispersion(-0.3, 1.0, 1.0, 1.0))
    assert np.isinf(ou_process.asymptotic_dispersion(0.0, 1.0, 1.0, 0.25))
