"""Small immutable result and diagnostic models."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp

from nearax.geometry import Axis, is_array_like
from nearax.spectral import even_periodic_spline

if TYPE_CHECKING:
    from nearax.geometry import AxisGeometry


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RootSolveReport:
    """Convergence evidence for a nonlinear root solve.

    ``jacobian_condition_estimate`` is a Hager-Higham estimate (lower bound) of
    the 1-norm condition number of the final Jacobian; ``jacobian_condition_number``
    is the exact 2-norm condition number, or ``None`` unless requested with
    ``RootSolveOptions(exact_condition_number=True)`` or ``solve(diagnostics=True)``.
    ``line_search_failed`` means no step length decreased the residual; the best
    iterate is returned.
    """

    initial_residual_norm: jax.Array
    residual_norm: jax.Array
    tolerance: jax.Array
    step_norm: jax.Array
    iterations: jax.Array
    backtracking_steps: jax.Array
    jacobian_condition_estimate: jax.Array
    converged: jax.Array
    finite: jax.Array
    stagnated: jax.Array
    line_search_failed: jax.Array
    jacobian_condition_number: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinearSolveReport:
    """Residual and conditioning evidence for a dense linear solve.

    ``condition_estimate`` estimates the 1-norm condition number from the LU
    factors; ``condition_number`` is the exact 2-norm value, or ``None`` unless
    requested (``solve(diagnostics=True)``). For well-conditioned 64-bit solves
    with ``residual_tolerance > 0``, ``converged`` may be ``True`` with
    ``relative_residual_norm`` above ``residual_tolerance`` (up to
    ``10 * residual_tolerance``) when the operator-scaled roundoff allowance
    applies; the report does not separately record which limit accepted the solve.
    """

    residual_norm: jax.Array
    relative_residual_norm: jax.Array
    condition_estimate: jax.Array
    finite: jax.Array
    converged: jax.Array
    well_conditioned: jax.Array
    condition_number: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MercierDiagnostics:
    """Leading near-axis magnetic-well and Mercier contributions."""

    d2_volume_d_psi2: jax.Array
    DGeod_times_r2: jax.Array
    DWell_times_r2: jax.Array
    DMerc_times_r2: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FieldJet:
    """Total on-axis magnetic field through two Cartesian derivatives.

    ``gradient`` and ``hessian`` use field-component-first ordering:
    ``gradient[n, i, j] = d B_i / d x_j`` and
    ``hessian[n, i, j, k] = d² B_i / (d x_j d x_k)``.
    """

    field: jax.Array
    gradient: jax.Array
    hessian: jax.Array
    hessian_frenet: jax.Array
    coordinate_jacobian: jax.Array
    inverse_coordinate_jacobian: jax.Array
    coordinate_hessian: jax.Array
    minimum_absolute_coordinate_jacobian: jax.Array
    maximum_field_error: jax.Array
    maximum_gradient_error: jax.Array
    maximum_divergence: jax.Array
    maximum_derivative_asymmetry: jax.Array
    maximum_divergence_gradient: jax.Array
    grad_grad_B_inverse_scale_length_vs_varphi: jax.Array
    L_grad_grad_B: jax.Array
    grad_grad_B_inverse_scale_length: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QiSecondOrderDiagnostics:
    """Second-order QI omnigenity and stellarator-symmetry diagnostics.

    ``B2c_qi_deviation`` (and its max) together with ``turning_point_residual``
    measure second-order quasi-isodynamic omnigenity. ``B20_even_symmetry_error``
    and ``B2s_qi_odd_symmetry_error`` are stellarator-symmetry and spectral
    resolution checks (identically zero in the continuum limit for any
    stellarator-symmetric ``Qic`` input).
    """

    B2c_qi: jax.Array
    B2s_qi: jax.Array
    B2c_qi_target: jax.Array
    B2c_qi_deviation: jax.Array
    B2c_qi_deviation_max: jax.Array
    turning_point_values: jax.Array
    turning_point_residual: jax.Array
    B20_even_symmetry_error: jax.Array
    B20_even_symmetry_error_max: jax.Array
    B2s_qi_odd_symmetry_error: jax.Array
    B2s_qi_odd_symmetry_error_max: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SingularityDiagnostics:
    """First loss of regularity in the quadratic near-axis coordinate map."""

    r_singularity: jax.Array
    r_singularity_vs_varphi: jax.Array
    inv_r_singularity_vs_varphi: jax.Array
    theta_singularity_vs_varphi: jax.Array
    residual_norm_vs_varphi: jax.Array
    maximum_residual_norm: jax.Array
    g0: jax.Array
    g1c: jax.Array
    g1s: jax.Array
    g20: jax.Array
    g2s: jax.Array
    g2c: jax.Array
    angular_resolution: int = field(metadata={"static": True})
    newton_iterations: int = field(metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NearAxisInputs:
    """Normalized immutable inputs to a near-axis solve."""

    axis: Axis
    etabar: jax.Array
    B0: jax.Array = 1.0
    sigma0: jax.Array = 0.0
    I2: jax.Array = 0.0
    p2: jax.Array = 0.0
    B2c: jax.Array = 0.0
    B2s: jax.Array = 0.0
    nphi: int = field(default=61, metadata={"static": True})
    order: int = field(default=1, metadata={"static": True})
    sG: int = field(default=1, metadata={"static": True})
    spsi: int = field(default=1, metadata={"static": True})

    def __post_init__(self) -> None:
        if not isinstance(self.nphi, int) or isinstance(self.nphi, bool) or self.nphi < 3:
            raise ValueError("nphi must be an integer >= 3.")
        if self.order not in (1, 2, 3):
            raise ValueError("order must be 1, 2, or 3.")
        if self.sG not in (-1, 1):
            raise ValueError("sG must be +1 or -1.")
        if self.spsi not in (-1, 1):
            raise ValueError("spsi must be +1 or -1.")
        names = ("etabar", "B0", "sigma0", "I2", "p2", "B2c", "B2s")
        if not all(is_array_like(getattr(self, name)) for name in names):
            return  # placeholder leaves, e.g. during jax.jit(...).lower
        for name in names:
            value = jnp.asarray(getattr(self, name))
            if value.ndim:
                raise ValueError(f"{name} must be a scalar.")
            object.__setattr__(self, name, value)


QI_LABELS = "buffer non-zone non-zone-smoother non-zone-fourier simple-fourier fourier".split()


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QiInputs:
    """Normalized inputs to a quasi-isodynamic solve; see :func:`nearax.Qic`."""

    axis: Axis
    B0_vals: jax.Array
    d_svals: jax.Array
    d_over_curvature: jax.Array
    delta: jax.Array
    sigma0: jax.Array
    I2: jax.Array
    omn_method: str = field(metadata={"static": True})
    k_buffer: int = field(metadata={"static": True})
    nphi: int = field(metadata={"static": True})
    sG: int = field(metadata={"static": True})
    spsi: int = field(metadata={"static": True})
    label_svals: jax.Array = field(default_factory=lambda: jnp.zeros(1))
    p_buffer: int = field(default=2, metadata={"static": True})
    d_over_curvature_spline: jax.Array = field(default_factory=lambda: jnp.zeros(0))
    k_second_order_SS: jax.Array = field(default_factory=lambda: jnp.asarray(0.0))
    p2: jax.Array = field(default_factory=lambda: jnp.asarray(0.0))
    B0_spline: jax.Array = field(default_factory=lambda: jnp.zeros(0))
    X2c_vals: jax.Array = field(default_factory=lambda: jnp.zeros(1))
    X2s_vals: jax.Array = field(default_factory=lambda: jnp.zeros(1))
    X2c_spline: jax.Array = field(default_factory=lambda: jnp.zeros(0))
    X2s_spline: jax.Array = field(default_factory=lambda: jnp.zeros(0))
    order: int = field(default=1, metadata={"static": True})
    B2s: ClassVar[float] = 0.0

    def __post_init__(self) -> None:
        if self.sG not in (-1, 1) or self.spsi not in (-1, 1):
            raise ValueError("sG and spsi must be +1 or -1.")
        if self.order not in (1, 2, 3):
            raise ValueError("order must be 1, 2, or 3.")
        if self.omn_method not in QI_LABELS:
            raise ValueError(f"omn_method must be one of {', '.join(QI_LABELS)}.")
        for name in ("k_buffer", "p_buffer"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.omn_method == "non-zone-smoother" and self.k_buffer == self.p_buffer:
            raise ValueError("k_buffer and p_buffer must differ for 'non-zone-smoother'.")

    @property
    def B0(self) -> jax.Array:
        """Constant reference field: the toroidal flux is ``spsi * B0 * r**2 / 2``."""
        mean = self.B0_vals[0]
        if (n := self.B0_spline.size) > 0:
            # Exact period average of an even periodic B-spline on uniform half-period knots.
            spline_mean = (
                0.5 * self.B0_spline[0] + jnp.sum(self.B0_spline[1:-1]) + 0.5 * self.B0_spline[-1]
            ) / (n - 1)
            mean = mean + spline_mean
        return mean

    def field_strength(self, varphi: jax.Array) -> jax.Array:
        """On-axis field strength at Boozer toroidal angles ``varphi``."""
        modes = self.axis.nfp * jnp.arange(self.B0_vals.size)
        value = jnp.cos(varphi[:, None] * modes) @ self.B0_vals
        if (n := self.B0_spline.size) > 0:
            knot = jnp.pi / self.axis.nfp / (n - 1)
            value = value + even_periodic_spline(self.B0_spline, varphi / knot)
        return value


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QiFirstOrder:
    """Sampled quasi-isodynamic field: ``|B| = B0 (1 + r d cos(vartheta - alpha))``.

    ``vartheta`` is the helical angle in which the shape coefficients are periodic,
    ``d_bar = d / curvature`` and ``window = 1 - (d alpha / d varphi) / iotaN``.
    """

    B0: jax.Array
    d: jax.Array
    d_bar: jax.Array
    alpha: jax.Array
    window: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SecondOrderData:
    """Complete second-order coefficient solution and direct diagnostics."""

    linear_report: LinearSolveReport
    V1: jax.Array
    V2: jax.Array
    V3: jax.Array
    X20: jax.Array
    X2s: jax.Array
    X2c: jax.Array
    Y20: jax.Array
    Y2s: jax.Array
    Y2c: jax.Array
    Z20: jax.Array
    Z2s: jax.Array
    Z2c: jax.Array
    beta_0: jax.Array
    beta_1c: jax.Array
    beta_1s: jax.Array
    B20: jax.Array
    B2c: jax.Array
    B2s: jax.Array
    B20_mean: jax.Array
    B20_anomaly: jax.Array
    B20_residual: jax.Array
    B20_variation: jax.Array
    G2: jax.Array
    N_helicity: jax.Array
    d_curvature_d_varphi: jax.Array
    d_torsion_d_varphi: jax.Array
    d_X20_d_varphi: jax.Array
    d_X2s_d_varphi: jax.Array
    d_X2c_d_varphi: jax.Array
    d_Y20_d_varphi: jax.Array
    d_Y2s_d_varphi: jax.Array
    d_Y2c_d_varphi: jax.Array
    d_Z20_d_varphi: jax.Array
    d_Z2s_d_varphi: jax.Array
    d_Z2c_d_varphi: jax.Array
    d2_X1c_d_varphi2: jax.Array
    d2_Y1c_d_varphi2: jax.Array
    d2_Y1s_d_varphi2: jax.Array
    X20_untwisted: jax.Array
    X2s_untwisted: jax.Array
    X2c_untwisted: jax.Array
    Y20_untwisted: jax.Array
    Y2s_untwisted: jax.Array
    Y2c_untwisted: jax.Array
    Z20_untwisted: jax.Array
    Z2s_untwisted: jax.Array
    Z2c_untwisted: jax.Array
    beta_1_report: LinearSolveReport | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ThirdOrderData:
    """Third-order flux-constraint surface corrections."""

    flux_constraint_coefficient: jax.Array
    B0_order_a_squared_to_cancel: jax.Array
    flux_constraint_residual: jax.Array
    consistency_error: jax.Array
    X3s1: jax.Array
    X3c1: jax.Array
    Y3s1: jax.Array
    Y3c1: jax.Array
    Z3s1: jax.Array
    Z3c1: jax.Array
    X3s3: jax.Array
    X3c3: jax.Array
    Y3s3: jax.Array
    Y3c3: jax.Array
    Z3s3: jax.Array
    Z3c3: jax.Array
    d_X3c1_d_varphi: jax.Array
    d_Y3s1_d_varphi: jax.Array
    d_Y3c1_d_varphi: jax.Array
    X3s1_untwisted: jax.Array
    X3c1_untwisted: jax.Array
    Y3s1_untwisted: jax.Array
    Y3c1_untwisted: jax.Array
    Z3s1_untwisted: jax.Array
    Z3c1_untwisted: jax.Array
    X3s3_untwisted: jax.Array
    X3c3_untwisted: jax.Array
    Y3s3_untwisted: jax.Array
    Y3c3_untwisted: jax.Array
    Z3s3_untwisted: jax.Array
    Z3c3_untwisted: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NearAxisSolution:
    """Canonical immutable near-axis solution.

    Sampled vector arrays use a leading ``nphi`` axis. Vector components are
    Cartesian unless a field name explicitly contains ``cylindrical``.

    Attribute access: first-order quantities are fields. Second- and
    third-order coefficients (``X20``, ``B20``, ``X3c1``, ...) are read from
    :attr:`second_order` / :attr:`third_order` under their own names. The
    on-axis diagnostics (Mercier terms, the total field jet ``grad_grad_B_axis``
    and the singular radius ``r_singularity``) are stored in :attr:`mercier`,
    :attr:`field_jet` and :attr:`singularity` only when requested with
    ``solve(..., diagnostics=True)`` or :meth:`with_diagnostics`; otherwise
    their attributes are computed on access, so a plain solve does not pay
    for them.
    """

    inputs: NearAxisInputs | QiInputs
    geometry: AxisGeometry
    root_report: RootSolveReport
    sigma: jax.Array
    iota: jax.Array
    iotaN: jax.Array
    helicity: jax.Array
    G0: jax.Array
    X1s: jax.Array
    X1c: jax.Array
    Y1s: jax.Array
    Y1c: jax.Array
    X1s_untwisted: jax.Array
    X1c_untwisted: jax.Array
    Y1s_untwisted: jax.Array
    Y1c_untwisted: jax.Array
    elongation: jax.Array
    mean_elongation: jax.Array
    B_axis_cylindrical: jax.Array
    B_axis: jax.Array
    grad_B_axis_cylindrical: jax.Array
    grad_B_axis: jax.Array
    L_grad_B: jax.Array
    second_order: SecondOrderData | None = None
    mercier: MercierDiagnostics | None = None
    field_jet: FieldJet | None = None
    singularity: SingularityDiagnostics | None = None
    third_order: ThirdOrderData | None = None
    qi: QiFirstOrder | None = None

    _SECOND_ORDER_NAMES: ClassVar[frozenset[str]] = frozenset(
        field.name for field in SecondOrderData.__dataclass_fields__.values()
    )
    _THIRD_ORDER_NAMES: ClassVar[frozenset[str]] = frozenset(
        field.name for field in ThirdOrderData.__dataclass_fields__.values()
    )
    _MERCIER_NAMES: ClassVar[frozenset[str]] = frozenset(
        field.name for field in MercierDiagnostics.__dataclass_fields__.values()
    )
    _FIELD_JET_NAMES: ClassVar[frozenset[str]] = frozenset(
        {
            "grad_grad_B_axis",
            "grad_grad_B",
            "L_grad_grad_B",
            "grad_grad_B_inverse_scale_length_vs_varphi",
            "grad_grad_B_inverse_scale_length",
        }
    )
    _SINGULARITY_NAMES: ClassVar[frozenset[str]] = frozenset(
        {
            "r_singularity",
            "r_singularity_vs_varphi",
            "inv_r_singularity_vs_varphi",
            "r_singularity_basic_vs_varphi",
            "r_singularity_theta_vs_varphi",
            "r_singularity_residual_sqnorm",
        }
    )

    def __getattr__(self, name: str):
        if name in ("rc", "zs", "rs", "zc", "nfp", "nfourier"):
            return getattr(self.axis, name)
        if name in QiFirstOrder.__dataclass_fields__ and self.qi is not None:
            return getattr(self.qi, name)
        if name in ("B2c", "B2s"):
            second_order = object.__getattribute__(self, "second_order")
            if second_order is not None:
                return getattr(second_order, name)
        if name in ("etabar", "sigma0", "B0", "I2", "sG", "spsi", "nphi", "B2s", "B2c", "p2"):
            return getattr(self.inputs, name)
        if name in ("d_d_phi", "d_d_varphi", "d_l_d_phi"):
            return getattr(self.geometry, name)
        if name in self._SECOND_ORDER_NAMES:
            second_order = object.__getattribute__(self, "second_order")
            if second_order is None:
                raise AttributeError(f"First-order solution has no {name!r} quantity.")
            return getattr(second_order, name)
        if name in self._THIRD_ORDER_NAMES:
            third_order = object.__getattribute__(self, "third_order")
            if third_order is None:
                raise AttributeError(f"Lower-order solution has no {name!r} quantity.")
            return getattr(third_order, name)
        if name in self._MERCIER_NAMES:
            return getattr(self._require_mercier(), name)
        if name in self._FIELD_JET_NAMES:
            raise AttributeError("First-order solution has no second-derivative field jet.")
        if name in self._SINGULARITY_NAMES:
            raise AttributeError("First-order solution has no singular-radius diagnostics.")
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}.")

    def _diagnostic(self, slot: str, message: str):
        value = object.__getattribute__(self, slot)
        if value is not None:
            return value
        if object.__getattribute__(self, "second_order") is None:
            raise AttributeError(message)
        from nearax import diagnostics

        compute = {
            "mercier": diagnostics.mercier_diagnostics,
            "field_jet": diagnostics.total_field_jet,
            "singularity": diagnostics.singularity_diagnostics,
        }[slot]
        return compute(self)

    def _require_mercier(self) -> MercierDiagnostics:
        return self._diagnostic("mercier", "First-order solution has no Mercier diagnostics.")

    def _require_field_jet(self) -> FieldJet:
        return self._diagnostic(
            "field_jet", "First-order solution has no second-derivative field jet."
        )

    def _require_singularity(self) -> SingularityDiagnostics:
        return self._diagnostic(
            "singularity", "First-order solution has no singular-radius diagnostics."
        )

    def with_diagnostics(self) -> NearAxisSolution:
        """Return a copy with Mercier, field-jet and singularity diagnostics stored.

        Requires a second-order solution. Useful before returning a solution from
        ``jax.jit`` or ``vmap`` so the diagnostics are part of the pytree.
        """

        return replace(
            self,
            mercier=self._require_mercier() if self.qi is None else None,
            field_jet=self._require_field_jet(),
            singularity=self._require_singularity(),
        )

    @property
    def axis(self) -> Axis:
        return self.inputs.axis

    @property
    def phi(self) -> jax.Array:
        return self.geometry.samples.phi

    @property
    def varphi(self) -> jax.Array:
        return self.geometry.varphi

    @property
    def R0(self) -> jax.Array:
        return self.geometry.samples.R

    @property
    def Z0(self) -> jax.Array:
        return self.geometry.samples.Z

    @property
    def order(self) -> str:
        return f"r{self.inputs.order}"

    @property
    def R0p(self) -> jax.Array:
        return self.geometry.samples.d_R_d_phi

    @property
    def Z0p(self) -> jax.Array:
        return self.geometry.samples.d_Z_d_phi

    @property
    def d_l_d_varphi(self) -> jax.Array:
        return self.geometry.abs_G0_over_B0

    @property
    def inv_L_grad_B(self) -> jax.Array:
        return 1 / self.L_grad_B

    @property
    def lasym(self) -> jax.Array:
        asymmetric_b2s = (
            self.inputs.B2s != 0 if self.qi is None and self.inputs.order > 1 else False
        )
        return jnp.any(self.rs != 0) | jnp.any(self.zc != 0) | (self.sigma0 != 0) | asymmetric_b2s

    @property
    def curvature(self) -> jax.Array:
        return self.geometry.curvature

    @property
    def torsion(self) -> jax.Array:
        return self.geometry.torsion

    @property
    def axis_length(self) -> jax.Array:
        return self.geometry.axis_length

    @property
    def d2_volume_d_psi2(self) -> jax.Array:
        return self._require_mercier().d2_volume_d_psi2

    @property
    def DGeod_times_r2(self) -> jax.Array:
        return self._require_mercier().DGeod_times_r2

    @property
    def DWell_times_r2(self) -> jax.Array:
        return self._require_mercier().DWell_times_r2

    @property
    def DMerc_times_r2(self) -> jax.Array:
        return self._require_mercier().DMerc_times_r2

    @property
    def grad_grad_B_axis(self) -> jax.Array:
        """Cartesian Hessian in ``(sample, field, derivative, derivative)`` order."""

        return self._require_field_jet().hessian

    @property
    def grad_grad_B(self) -> jax.Array:
        """pyQSC-compatible Frenet Hessian in ``(sample, d, d, field)`` order."""

        return self._require_field_jet().hessian_frenet

    @property
    def L_grad_grad_B(self) -> jax.Array:
        return self._require_field_jet().L_grad_grad_B

    @property
    def grad_grad_B_inverse_scale_length_vs_varphi(self) -> jax.Array:
        return self._require_field_jet().grad_grad_B_inverse_scale_length_vs_varphi

    @property
    def grad_grad_B_inverse_scale_length(self) -> jax.Array:
        return self._require_field_jet().grad_grad_B_inverse_scale_length

    @property
    def r_singularity(self) -> jax.Array:
        return self._require_singularity().r_singularity

    @property
    def r_singularity_vs_varphi(self) -> jax.Array:
        return self._require_singularity().r_singularity_vs_varphi

    @property
    def inv_r_singularity_vs_varphi(self) -> jax.Array:
        return self._require_singularity().inv_r_singularity_vs_varphi

    @property
    def r_singularity_basic_vs_varphi(self) -> jax.Array:
        return self._require_singularity().r_singularity_vs_varphi

    @property
    def r_singularity_theta_vs_varphi(self) -> jax.Array:
        return self._require_singularity().theta_singularity_vs_varphi

    @property
    def r_singularity_residual_sqnorm(self) -> jax.Array:
        return self._require_singularity().residual_norm_vs_varphi ** 2
