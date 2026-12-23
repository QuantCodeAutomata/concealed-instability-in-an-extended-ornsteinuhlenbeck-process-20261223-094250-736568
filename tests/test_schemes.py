import numpy as np
import pytest

from data import generate_synthetic
from src import ou_process, schemes


@pytest.mark.parametrize("c", (0.7, 0.0, -0.05))
def test_exact_paths_without_noise_follow_the_mean(c):
    paths = schemes.exact_paths(np.zeros((2, 40)), c, 1.0, 1.0, 0.25, 0.5)
    expected = ou_process.mean(0.5 * np.arange(41), c, 1.0, 0.25)
    np.testing.assert_allclose(paths, np.tile(expected, (2, 1)), rtol=1e-12)


def test_euler_maruyama_single_step():
    paths = schemes.euler_maruyama_paths(np.array([[2.0]]), 0.3, 5.0, 1.0, 0.25, 4.0)
    assert paths[0, 1] == pytest.approx(0.25 + 0.3 * 0.75 * 4.0 + 5.0 * 2.0 * 2.0)


@pytest.mark.parametrize("c", (0.3, 0.0, -0.05))
def test_exact_ensemble_moments_match_theory(c):
    result = schemes.exact_ensemble_moments(
        generate_synthetic.pcg64_generator(11), 100_000, 20, c, 2.0, 1.0, 0.25, 0.5
    )
    t = result["times"][1:]
    var = ou_process.variance(t, c, 2.0)
    mean_error = result["mean"][1:] - ou_process.mean(t, c, 1.0, 0.25)
    assert np.all(np.abs(mean_error) < 5 * np.sqrt(var / 100_000))
    np.testing.assert_allclose(result["var"][1:], var, rtol=5 * np.sqrt(2 / 100_000))


def test_paths_depend_only_on_past_noise():
    noise = generate_synthetic.pcg64_noise(1, 3, 10)
    changed = noise.copy()
    changed[:, 6:] = 0.0
    for scheme in (schemes.exact_paths, schemes.euler_maruyama_paths):
        first = scheme(noise, 0.3, 1.0, 0.0, 0.25, 1.0)
        second = scheme(changed, 0.3, 1.0, 0.0, 0.25, 1.0)
        np.testing.assert_array_equal(first[:, :7], second[:, :7])


@pytest.mark.parametrize("noise, dt", ((np.empty((0, 0)), 1.0), (np.zeros((2, 3)), 0.0)))
def test_paths_reject_invalid_input(noise, dt):
    with pytest.raises(ValueError):
        schemes.exact_paths(noise, 0.3, 1.0, 0.0, 0.25, dt)


def test_common_noise_is_seeded_and_truncated():
    noise = generate_synthetic.common_noise(0, 18, 50, 49)
    assert noise.shape == (18, 49)
    np.testing.assert_array_equal(noise, generate_synthetic.common_noise(0, 18, 50, 49))
    with pytest.raises(ValueError):
        generate_synthetic.common_noise(0, 18, 50, 51)
