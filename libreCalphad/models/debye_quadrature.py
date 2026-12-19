"""Finite Debye spectrum shared by the Cp evaluator and Gibbs builder."""

from collections.abc import Mapping
from functools import lru_cache
from numbers import Integral, Real

import numpy as np
from scipy.special import roots_jacobi


@lru_cache(maxsize=64)
def _rule(order):
    # x=(1+z)/2 transforms 3*x**2 dx into 3*(1+z)**2 dz / 8.
    z, weights = roots_jacobi(order, 0, 2)
    return tuple((z+1)/2), tuple(3*weights/8)


def _validate(theta, order):
    if (isinstance(order, bool) or not isinstance(order, Integral)
            or not 1 <= order <= 64):
        raise ValueError("debye_quadrature.order must be a fixed integer from 1 to 64.")
    if (isinstance(theta, bool) or not isinstance(theta, Real)
            or not np.isfinite(theta) or theta <= 0):
        raise ValueError("debye_quadrature.theta must be finite and positive.")


def debye_quadrature_modes(theta: float, order: int) -> dict[str, list[float]]:
    """Return thermal Einstein temperatures (K) and normalized mode weights."""
    _validate(theta, order)
    nodes, weights = _rule(int(order))
    modes = [float(theta*x) for x in nodes]
    if modes[0] <= 0:
        raise ValueError("Unrepresentable debye_quadrature mode temperature.")
    return {"theta": modes, "weights": list(map(float, weights))}


def quadrature_block(models):
    """Validate the single lattice and return its temperature and fixed order."""
    if {"einstein", "debye", "holzapfel", "weighted_einstein", "acoustic_einstein"} & models.keys():
        raise ValueError("Cannot specify multiple lattice models with debye_quadrature.")
    block = models["debye_quadrature"]
    if not isinstance(block, Mapping) or set(block) != {"theta", "order"}:
        raise ValueError("debye_quadrature requires only theta and order.")
    theta = block["theta"]
    if isinstance(theta, (list, tuple)):
        if not theta:
            raise ValueError("debye_quadrature requires a theta value.")
        theta = theta[0]
    _validate(theta, block["order"])
    return theta, block["order"]
