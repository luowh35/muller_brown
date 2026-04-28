"""Muller-Brown potential utilities.

The code is written so that the same energy function can use JAX when it is
installed and fall back to NumPy otherwise. flowMC requires the JAX path, while
the plotting and random-walk baseline can run with NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

try:
    import jax
    import jax.numpy as jnp

    JAX_AVAILABLE = True
except ModuleNotFoundError:
    jax = None
    import numpy as jnp  # type: ignore[no-redef]

    JAX_AVAILABLE = False


DOMAIN_X = (-1.7, 1.2)
DOMAIN_Y = (-0.4, 2.1)

# Standard Muller-Brown parameters.
_A = jnp.asarray([-200.0, -100.0, -170.0, 15.0])
_a = jnp.asarray([-1.0, -1.0, -6.5, 0.7])
_b = jnp.asarray([0.0, 0.0, 11.0, 0.6])
_c = jnp.asarray([-10.0, -10.0, -6.5, 0.7])
_x0 = jnp.asarray([1.0, 0.0, -0.5, -1.0])
_y0 = jnp.asarray([0.0, 0.5, 1.5, 1.0])


@dataclass(frozen=True)
class Basin:
    name: str
    center: tuple[float, float]
    radius: float


BASINS = (
    Basin("reactant", (-0.558, 1.442), 0.18),
    Basin("intermediate", (0.623, 0.028), 0.18),
    Basin("product", (-0.050, 0.467), 0.18),
)


def muller_brown_energy(x):
    """Return U(x) for x with shape (..., 2)."""
    x_arr = jnp.asarray(x)
    dx = x_arr[..., 0][..., None] - _x0
    dy = x_arr[..., 1][..., None] - _y0
    exponent = _a * dx**2 + _b * dx * dy + _c * dy**2
    return jnp.sum(_A * jnp.exp(exponent), axis=-1)


def clipped_energy(x, clip_min: float = -200.0, clip_max: float = 80.0):
    """Clipped potential for plotting only."""
    return jnp.clip(muller_brown_energy(x), clip_min, clip_max)


def log_prob(x, data: dict):
    """Boltzmann log density, up to an additive constant."""
    beta = data.get("beta", 0.05)
    return -beta * muller_brown_energy(x)


def in_domain(x: np.ndarray) -> bool:
    """Check whether a 2D point is inside the plotting/sampling box."""
    return (
        DOMAIN_X[0] <= x[0] <= DOMAIN_X[1]
        and DOMAIN_Y[0] <= x[1] <= DOMAIN_Y[1]
    )


def make_grid(nx: int = 220, ny: int = 220):
    """Return mesh grid and flattened points for evaluating the potential."""
    xs = np.linspace(*DOMAIN_X, nx)
    ys = np.linspace(*DOMAIN_Y, ny)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    return xx, yy, points


def energy_grad_numpy(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Finite-difference gradient for the NumPy-only baseline."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        shift = np.zeros_like(x)
        shift[i] = eps
        grad[i] = (
            float(muller_brown_energy(x + shift))
            - float(muller_brown_energy(x - shift))
        ) / (2.0 * eps)
    return grad


if JAX_AVAILABLE:
    energy_grad: Callable = jax.grad(lambda z: muller_brown_energy(z))
else:
    energy_grad = energy_grad_numpy


def classify_points(samples: np.ndarray) -> dict[str, float]:
    """Compute simple basin and transition-region fractions."""
    samples = np.asarray(samples)
    if samples.size == 0:
        return {}

    result: dict[str, float] = {}
    assigned = np.zeros(samples.shape[0], dtype=bool)
    for basin in BASINS:
        center = np.asarray(basin.center)
        dist = np.linalg.norm(samples - center, axis=1)
        mask = dist < basin.radius
        assigned |= mask
        result[f"frac_{basin.name}"] = float(np.mean(mask))

    # A deliberately simple transition-region proxy for this toy model.
    # It identifies points in the corridor between the three minima.
    x = samples[:, 0]
    y = samples[:, 1]
    transition = (x > -0.45) & (x < 0.35) & (y > 0.55) & (y < 1.25)
    result["frac_transition_proxy"] = float(np.mean(transition))
    result["frac_outside_named_basins"] = float(np.mean(~assigned))
    return result


def reaction_coordinate(samples: np.ndarray) -> np.ndarray:
    """Simple reactant-to-product coordinate based on distances to basins."""
    samples = np.asarray(samples)
    reactant = np.asarray(BASINS[0].center)
    product = np.asarray(BASINS[2].center)
    d_reactant = np.linalg.norm(samples - reactant, axis=-1)
    d_product = np.linalg.norm(samples - product, axis=-1)
    return d_reactant - d_product


def basin_labels(samples: np.ndarray) -> np.ndarray:
    """Assign basin ids to samples, using -1 for points outside named basins."""
    samples = np.asarray(samples)
    labels = np.full(samples.shape[0], -1, dtype=int)
    for basin_id, basin in enumerate(BASINS):
        center = np.asarray(basin.center)
        dist = np.linalg.norm(samples - center, axis=1)
        labels[dist < basin.radius] = basin_id
    return labels


def count_basin_transitions(samples: np.ndarray) -> int:
    """Count changes between named basins, ignoring outside-basin points."""
    labels = basin_labels(samples)
    labels = labels[labels >= 0]
    if labels.size < 2:
        return 0
    changed = labels[1:] != labels[:-1]
    return int(np.sum(changed))


def lag_autocorrelation(values: np.ndarray, lag: int) -> float:
    """Autocorrelation at a fixed lag for a scalar series."""
    values = np.asarray(values, dtype=float)
    if lag <= 0 or values.size <= lag:
        return float("nan")
    centered = values - np.mean(values)
    denom = float(np.dot(centered, centered))
    if denom == 0.0:
        return float("nan")
    numer = float(np.dot(centered[:-lag], centered[lag:]))
    return numer / denom
