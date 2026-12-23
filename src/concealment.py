"""Theorems 1-3 (Sec. 3.2): guaranteed bounds and actual crossing times."""

from collections.abc import Callable

import numpy as np
from scipy.optimize import brentq

from src import ou_process


def _root_after(func: Callable[[float], float], start: float) -> float:
    """Root of ``func`` to the right of ``start``, where func(start) < 0."""
    if not func(start) < 0:
        raise ValueError("the function must be negative at the start of the bracket")
    upper = 2.0 * max(start, 1.0)
    while func(upper) <= 0:
        upper *= 2.0
    return float(brentq(func, start, upper, xtol=1e-12))


def displacement_bound(c: float, c_tilde: float) -> float:
    """Theorem 1 lower bound ln(c / c~) / (c~ + c) for 0 < c~ < c."""
    if not 0 < c_tilde < c:
        raise ValueError("Theorem 1 requires 0 < c_tilde < c")
    return float(np.log(c / c_tilde) / (c_tilde + c))


def displacement_crossing_time(c: float, c_tilde: float) -> float:
    """Time t > 0 at which the displacements of the processes with rates c and
    -c_tilde coincide, i.e. the positive root of
    f(t) = exp(c~ t) + exp(-c t) - 2 (proof of Theorem 1). It does not depend
    on x0 - b, which cancels from the condition.
    """
    bound = displacement_bound(c, c_tilde)

    def f(t: float) -> float:
        with np.errstate(over="ignore"):
            return float(np.expm1(c_tilde * t) + np.expm1(-c * t))

    return _root_after(f, bound)


def displacement_difference(
    t: np.ndarray | float, c: float, c_tilde: float, b: float, x0: float
) -> np.ndarray:
    """g(t) of eq. (26): displacement of the unstable minus that of the stable process."""
    return ou_process.abs_mean_displacement(t, -c_tilde, b, x0) - ou_process.abs_mean_displacement(
        t, c, b, x0
    )


def displacement_crossing_from_curves(c: float, c_tilde: float, b: float, x0: float) -> float:
    """Crossing time located on the displacement curves themselves, for x0 != b."""
    if x0 == b:
        raise ValueError("both displacements vanish identically when x0 == b")

    def g(t: float) -> float:
        with np.errstate(over="ignore"):
            return float(displacement_difference(t, c, c_tilde, b, x0))

    return _root_after(g, displacement_bound(c, c_tilde))


def variance_difference(
    t: np.ndarray | float, c: float, sigma: float, c_hat: float, sigma_hat: float
) -> np.ndarray:
    """f(t) = Var(x^_t) - Var(x_t), eq. (31)."""
    return ou_process.variance(t, c_hat, sigma_hat) - ou_process.variance(t, c, sigma)


def variance_bound(c: float, sigma: float, c_hat: float, sigma_hat: float) -> float:
    """Theorem 3 lower bound (ln sigma - ln sigma_hat) / (c - c_hat)."""
    if not (c_hat < 0 < c and 0 < sigma_hat < sigma):
        raise ValueError("the bound requires c_hat < 0 < c and 0 < sigma_hat < sigma")
    return float((np.log(sigma) - np.log(sigma_hat)) / (c - c_hat))


def variance_crossing_time(c: float, sigma: float, c_hat: float, sigma_hat: float) -> float:
    """Time at which the variance of the unstable, lower-volatility process
    overtakes that of the stable one. f decreases up to the Theorem 3 bound and
    increases afterwards, so the root is unique and lies beyond the bound.
    """
    bound = variance_bound(c, sigma, c_hat, sigma_hat)

    def f(t: float) -> float:
        with np.errstate(over="ignore"):
            return float(variance_difference(t, c, sigma, c_hat, sigma_hat))

    return _root_after(f, bound)


def envelope_exit_time(
    stable: tuple[float, float],
    unstable: tuple[float, float],
    b: float,
    x0: float,
    n_sd: float,
) -> float:
    """First time the unstable envelope mean +/- n_sd std leaves the stable one.

    Args:
        stable: (c, sigma) of the stable process.
        unstable: (c, sigma) of the unstable process, with lower volatility.
    """

    def excess(t: float) -> float:
        centre_s = ou_process.mean(t, stable[0], b, x0)
        centre_u = ou_process.mean(t, unstable[0], b, x0)
        half_s = n_sd * ou_process.std(t, *stable)
        half_u = n_sd * ou_process.std(t, *unstable)
        return float(abs(centre_u - centre_s) - (half_s - half_u))

    return _root_after(excess, 1e-3)
