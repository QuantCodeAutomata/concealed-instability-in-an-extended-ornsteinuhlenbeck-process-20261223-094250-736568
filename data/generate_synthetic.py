"""Seeded standard normal variates driving every simulation."""

from collections.abc import Sequence

import numpy as np


def pcg64_generator(seed: int | Sequence[int]) -> np.random.Generator:
    """NumPy's default generator (PCG64), used for Figures 2 and 3 (Sec. 3.3).

    Args:
        seed: integer or sequence of integers fed to ``numpy.random.SeedSequence``.
    """
    return np.random.default_rng(seed)


def pcg64_noise(seed: int | Sequence[int], n_paths: int, n_steps: int) -> np.ndarray:
    """Matrix (n_paths, n_steps) of N(0, 1) variates from PCG64."""
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be positive")
    return pcg64_generator(seed).standard_normal((n_paths, n_steps))


def common_noise(seed: int, n_paths: int, n_draws: int, n_steps: int) -> np.ndarray:
    """Common noise sample of Figure 1: the first ``n_steps`` columns of an
    (n_paths, n_draws) draw from ``numpy.random.RandomState(seed)``.

    The paper states "NumPy generator with seed 0" (Sec. 3.3); this stream and
    layout reproduce the ensemble means visible in Figure 1.
    """
    if not 1 <= n_steps <= n_draws:
        raise ValueError("need 1 <= n_steps <= n_draws")
    return np.random.RandomState(seed).standard_normal((n_paths, n_draws))[:, :n_steps]
