"""Closed-form quantities of the extended Ornstein-Uhlenbeck process.

dx_t = c (b - x_t) dt + sigma dW_t with c of either sign (eq. 8).
"""

import numpy as np
from numpy.typing import ArrayLike

from src import config


def is_critical(c: float) -> bool:
    """True when c is treated as zero (scaled Brownian motion, eq. 23)."""
    return abs(c) <= config.C_ZERO_TOL


def mean(t: ArrayLike, c: float, b: float, x0: float) -> np.ndarray:
    """E[x_t] = b + (x0 - b) exp(-c t) (eq. 19)."""
    return b + (x0 - b) * np.exp(-c * np.asarray(t, dtype=float))


def variance(t: ArrayLike, c: float, sigma: float) -> np.ndarray:
    """Var(x_t) = sigma^2 int_0^t exp(-2 c u) du (eqs. 20-21).

    ``expm1`` avoids cancellation for small |c| t and keeps the result
    non-negative for either sign of c.
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    t = np.asarray(t, dtype=float)
    if np.any(t < 0):
        raise ValueError("t must be non-negative")
    if is_critical(c):
        return sigma**2 * t
    return sigma**2 * -np.expm1(-2.0 * c * t) / (2.0 * c)


def std(t: ArrayLike, c: float, sigma: float) -> np.ndarray:
    """Standard deviation sqrt(Var(x_t))."""
    return np.sqrt(variance(t, c, sigma))


def mean_displacement(t: ArrayLike, c: float, b: float, x0: float) -> np.ndarray:
    """E[x_t - x0] = (b - x0)(1 - exp(-c t)) (eq. 22)."""
    return (b - x0) * -np.expm1(-c * np.asarray(t, dtype=float))


def abs_mean_displacement(t: ArrayLike, c: float, b: float, x0: float) -> np.ndarray:
    """Absolute mean displacement |E[x_t - x0]| (Sec. 3.2)."""
    return np.abs(mean_displacement(t, c, b, x0))


def dispersion(t: ArrayLike, c: float, sigma: float, b: float, x0: float) -> np.ndarray:
    """D(t) = sqrt(Var(x_t)) / |E[x_t]| (eq. 24); inf where the mean is zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return std(t, c, sigma) / np.abs(mean(t, c, b, x0))


def asymptotic_dispersion(c: float, sigma: float, b: float, x0: float) -> float:
    """Limit of D(t) (Sec. 3.1): sigma / (|b| sqrt(2c)) if c > 0 and
    sigma / (|x0 - b| sqrt(-2c)) if c < 0; inf when the mean in the
    denominator vanishes or c = 0.
    """
    if is_critical(c):
        return float("inf")
    location = abs(b) if c > 0 else abs(x0 - b)
    if location == 0:
        return float("inf")
    return float(sigma / (location * np.sqrt(2.0 * abs(c))))
