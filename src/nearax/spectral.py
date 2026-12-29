"""Spectral operations on uniform periodic grids."""

from math import comb
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ArrayLike = Any


def periodic_grid(n: int, *, period: ArrayLike = 2 * jnp.pi) -> jax.Array:
    """Return ``n`` uniform points on ``[0, period)``."""

    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("A periodic grid requires an integer n >= 2.")
    return jnp.arange(n) * (jnp.asarray(period) / n)


def differentiation_matrix(n: int, *, period: ArrayLike = 2 * jnp.pi) -> jax.Array:
    """Return the first-derivative Fourier collocation matrix.

    The even and odd formulas follow the trigonometric differentiation
    matrices of Weideman and Reddy. Rows act on values sampled by
    :func:`periodic_grid`.
    """

    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("A differentiation matrix requires an integer n >= 2.")

    index = jnp.arange(n)
    difference = index[:, None] - index[None, :]
    angle = jnp.pi * difference / n
    sign = jnp.where(jnp.mod(difference, 2) == 0, 1.0, -1.0)
    off_diagonal = difference != 0
    if n % 2 == 0:
        entries = 0.5 * sign / jnp.tan(angle)
    else:
        entries = 0.5 * sign / jnp.sin(angle)
    dimensionless = jnp.where(off_diagonal, entries, 0.0)
    return dimensionless * (2 * jnp.pi / jnp.asarray(period))


def differentiate(values: ArrayLike, *, period: ArrayLike = 2 * jnp.pi) -> jax.Array:
    """Differentiate values along their final periodic axis."""

    values = jnp.asarray(values)
    matrix = differentiation_matrix(values.shape[-1], period=period)
    return jnp.einsum("jk,...k->...j", matrix, values)


def periodic_integral(values: ArrayLike, *, period: ArrayLike = 2 * jnp.pi) -> jax.Array:
    """Integrate uniform periodic samples along their final axis."""

    return jnp.asarray(period) * jnp.mean(jnp.asarray(values), axis=-1)


def periodic_antiderivative(values: ArrayLike, *, period: ArrayLike = 2 * jnp.pi) -> jax.Array:
    """Spectral antiderivative of uniform periodic samples, zero at the first node.

    The result ``F`` satisfies ``F[0] = 0`` and ``F' = values`` for the
    trigonometric interpolant, so ``F(x + period) - F(x)`` equals
    :func:`periodic_integral` exactly. An even-length Nyquist mode integrates
    to ``sin`` and vanishes at every node, so it is dropped.
    """

    values = jnp.asarray(values)
    if values.ndim != 1:
        raise ValueError("periodic_antiderivative accepts one-dimensional samples.")
    n = values.shape[-1]
    period = jnp.asarray(period)
    frequency, coefficients = fourier_coefficients(values)
    wavenumber = 2 * jnp.pi * frequency / period
    oscillating = frequency != 0
    if n % 2 == 0:
        oscillating = oscillating & (jnp.abs(frequency) != n // 2)
    safe_wavenumber = jnp.where(oscillating, wavenumber, 1.0)
    antiderivative_coefficients = jnp.where(oscillating, coefficients / (1j * safe_wavenumber), 0.0)
    oscillation = jnp.fft.ifft(antiderivative_coefficients) * n
    grid = periodic_grid(n, period=period)
    return coefficients[0].real * grid + jnp.real(
        oscillation - jnp.sum(antiderivative_coefficients)
    )


def fourier_coefficients(values: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Return integer frequencies and complex Fourier coefficients."""

    values = jnp.asarray(values)
    n = values.shape[-1]
    frequency = jnp.fft.fftfreq(n, d=1 / n)
    coefficients = jnp.fft.fft(values, axis=-1) / n
    return frequency, coefficients


def fourier_interpolate(
    values: ArrayLike, x: ArrayLike, *, period: ArrayLike = 2 * jnp.pi
) -> jax.Array:
    """Evaluate the trigonometric interpolant of one-dimensional real samples."""

    values = jnp.asarray(values)
    if values.ndim != 1:
        raise ValueError("fourier_interpolate currently accepts one-dimensional samples.")

    frequency, coefficients = fourier_coefficients(values)
    x = jnp.asarray(x)
    angle = 2 * jnp.pi * x / jnp.asarray(period)
    phase = jnp.exp(1j * angle[..., None] * frequency)
    if values.size % 2 == 0:
        nyquist = values.size // 2
        phase = phase.at[..., nyquist].set(jnp.cos(nyquist * angle))
    result = jnp.sum(coefficients * phase, axis=-1)
    if jnp.issubdtype(values.dtype, jnp.floating):
        return jnp.real(result)
    return result


def _untwist(s: jax.Array, c: jax.Array, phase: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Rotate a sine/cosine pair by the harmonic's signed helical phase."""
    sine, cosine = jnp.sin(phase), jnp.cos(phase)
    return s * cosine + c * sine, -s * sine + c * cosine


def _cardinal_b7(distance: jax.Array) -> jax.Array:
    """Centered cardinal B-spline of degree seven supported on ``[-4, 4]``."""

    reach = 4 - jnp.abs(distance)
    return sum((-1) ** j * comb(8, j) * jnp.clip(reach - j, 0) ** 7 for j in range(4))


def even_periodic_spline(values: ArrayLike, x: ArrayLike) -> jax.Array:
    """Even periodic degree-7 B-spline through ``values`` at ``x = 0, 1, ..., n - 1``.

    The half-period is ``n - 1`` and the full period is ``2 * (n - 1)``.
    Accepts scalar, 1D, or arbitrary-shape ``x`` and reduces coordinates modulo
    the full period before evaluation.
    """

    values = jnp.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("even_periodic_spline requires a 1D array of at least two knot values.")
    x_arr = jnp.asarray(x, dtype=values.dtype)
    period = float(2 * (values.size - 1))
    knots = np.arange(values.size, dtype=float)
    images = period * np.arange(-4, 5, dtype=float)
    centers = np.concatenate([knots[:, None] + images, images - knots[:, None]], axis=1)

    def basis(points: ArrayLike) -> jax.Array:
        pts = jnp.asarray(points, dtype=values.dtype)
        return _cardinal_b7(pts[:, None, None] - centers).sum(-1)

    coeffs = jnp.linalg.solve(basis(knots), values)
    flat = jnp.mod(jnp.reshape(x_arr, (-1,)), period)
    return jnp.reshape(basis(flat) @ coeffs, x_arr.shape)


def odd_periodic_spline(values: ArrayLike, x: ArrayLike) -> jax.Array:
    """Odd periodic degree-7 B-spline through ``values`` at ``x = 1, ..., m``.

    Vanishes identically at ``x = 0`` and ``x = m + 1`` (half-period ``m + 1``,
    full period ``2 * (m + 1)``). Accepts scalar, 1D, or arbitrary-shape ``x``
    and reduces coordinates modulo the full period before evaluation.
    """

    values = jnp.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("odd_periodic_spline requires a 1D array of at least one knot value.")
    x_arr = jnp.asarray(x, dtype=values.dtype)
    m = values.size
    period = float(2 * (m + 1))
    knots = np.arange(1, m + 1, dtype=float)
    images = period * np.arange(-4, 5, dtype=float)
    pos_centers = knots[:, None] + images
    neg_centers = images - knots[:, None]

    def basis(points: ArrayLike) -> jax.Array:
        pts = jnp.asarray(points, dtype=values.dtype)
        return _cardinal_b7(pts[:, None, None] - pos_centers).sum(-1) - _cardinal_b7(
            pts[:, None, None] - neg_centers
        ).sum(-1)

    coeffs = jnp.linalg.solve(basis(knots), values)
    flat = jnp.mod(jnp.reshape(x_arr, (-1,)), period)
    return jnp.reshape(basis(flat) @ coeffs, x_arr.shape)
