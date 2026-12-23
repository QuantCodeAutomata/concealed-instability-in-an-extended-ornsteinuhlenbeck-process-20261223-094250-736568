"""Discretisation schemes of the extended Ornstein-Uhlenbeck process (Sec. 3.3)."""

import numpy as np

from src import ou_process


def _check_grid(dt: float, noise: np.ndarray) -> None:
    if dt <= 0:
        raise ValueError("dt must be positive")
    if noise.ndim != 2 or noise.size == 0:
        raise ValueError("noise must be a non-empty (n_paths, n_steps) array")


def exact_step_coefficients(c: float, sigma: float, dt: float) -> tuple[float, float]:
    """Mean factor exp(-c dt) and one-step standard deviation of eq. (35)."""
    return float(np.exp(-c * dt)), float(ou_process.std(dt, c, sigma))


def exact_paths(
    noise: np.ndarray, c: float, sigma: float, b: float, x0: float, dt: float
) -> np.ndarray:
    """Exact scheme (35), valid for either sign of c.

    Args:
        noise: (n_paths, n_steps) standard normal variates.

    Returns:
        (n_paths, n_steps + 1) trajectories starting at x0.
    """
    _check_grid(dt, noise)
    factor, step_std = exact_step_coefficients(c, sigma, dt)
    paths = np.empty((noise.shape[0], noise.shape[1] + 1))
    paths[:, 0] = x0
    for k in range(noise.shape[1]):
        paths[:, k + 1] = b + (paths[:, k] - b) * factor + step_std * noise[:, k]
    return paths


def euler_maruyama_paths(
    noise: np.ndarray, c: float, sigma: float, b: float, x0: float, dt: float
) -> np.ndarray:
    """Euler-Maruyama scheme (34): x_{k+1} = x_k + c (b - x_k) dt + sigma sqrt(dt) xi_k.

    Args and return value as in :func:`exact_paths`.
    """
    _check_grid(dt, noise)
    paths = np.empty((noise.shape[0], noise.shape[1] + 1))
    paths[:, 0] = x0
    for k in range(noise.shape[1]):
        x = paths[:, k]
        paths[:, k + 1] = x + c * (b - x) * dt + sigma * np.sqrt(dt) * noise[:, k]
    return paths


def exact_ensemble_moments(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    c: float,
    sigma: float,
    b: float,
    x0: float,
    dt: float,
) -> dict[str, np.ndarray]:
    """Ensemble mean and unbiased variance of the exact scheme at each grid time.

    Only the current state of the ensemble is held in memory.

    Returns:
        ``times``, ``mean`` and ``var``, each of length n_steps + 1.
    """
    if n_paths < 2 or n_steps < 1 or dt <= 0:
        raise ValueError("need n_paths >= 2, n_steps >= 1 and dt > 0")
    factor, step_std = exact_step_coefficients(c, sigma, dt)
    state = np.full(n_paths, x0, dtype=float)
    means = np.empty(n_steps + 1)
    variances = np.empty(n_steps + 1)
    means[0], variances[0] = x0, 0.0
    for k in range(1, n_steps + 1):
        state = b + (state - b) * factor + step_std * rng.standard_normal(n_paths)
        means[k] = state.mean()
        variances[k] = state.var(ddof=1)
    return {"times": dt * np.arange(n_steps + 1), "mean": means, "var": variances}
