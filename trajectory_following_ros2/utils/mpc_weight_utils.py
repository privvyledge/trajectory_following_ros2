"""MPC cost-weight helpers: input interpretation/validation and Bryson's rule.

Every backend takes its cost weights (``Q``, ``R``, ``Rd``, ``Qf``) through
:func:`weight_matrix`, so a weight means the same thing whichever solver consumes it
and however it was supplied (ROS parameter, YAML, constructor argument, runtime
``set_weights``).
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np

# Relative tolerances for the symmetry and positive-semidefiniteness checks.
SYMMETRY_RTOL = 1e-9
PSD_RTOL = 1e-9


@dataclass
class WeightInfo:
    """How :func:`weight_matrix` interpreted one weight, for logging."""

    name: str
    source: str                       # 'diagonal' | 'full' | 'matrix'
    off_diagonal: bool = False
    symmetrized: bool = False
    projected: bool = False
    clipped_eigenvalues: List[float] = field(default_factory=list)
    frobenius_change: float = 0.0
    messages: List[str] = field(default_factory=list)

    @property
    def is_warning(self) -> bool:
        return self.off_diagonal or self.symmetrized or self.projected

    def summary(self) -> str:
        return '; '.join(self.messages)


def weight_matrix(value, n, name='W', psd_projection=False, psd_floor=0.0):
    """Interpret a cost weight as a symmetric positive-semidefinite ``n x n`` matrix.

    Accepted forms:

    * ``n`` numbers (flat, ``(n, 1)`` or ``(1, n)``): the diagonal of a diagonal matrix.
    * ``n * n`` numbers (flat, ``(n*n, 1)`` or ``(1, n*n)``): a full matrix, row-major.
    * an ``(n, n)`` array: used as is.

    An asymmetric matrix is replaced by its symmetric part ``(W + W.T) / 2``: only that
    part contributes to ``e.T @ W @ e``, so this changes nothing about the cost.

    A matrix with a negative eigenvalue makes the MPC cost indefinite (non-convex,
    possibly unbounded below) and is rejected with ``ValueError``, unless
    ``psd_projection`` is set. Then it is replaced by its nearest positive-semidefinite
    matrix in the Frobenius norm (Higham, 1988): eigendecompose the symmetric part and
    clip the eigenvalues at ``psd_floor``. A matrix that is already positive
    semidefinite is never modified, even if some eigenvalues are below ``psd_floor``
    (a zero weight is a legitimate choice).

    Returns ``(matrix, WeightInfo)``. Raises ``ValueError`` for an unrecognised shape,
    non-finite entries, a negative ``psd_floor`` or (without projection) an indefinite
    matrix.
    """
    a = np.asarray(value, dtype=float)
    vector_like = a.ndim == 1 or (a.ndim == 2 and 1 in a.shape)
    if a.ndim == 2 and a.shape == (n, n) and n > 1:
        m, source = a.copy(), 'matrix'
        desc = f'{n}x{n} matrix'
    elif vector_like and a.size == n:
        m, source = np.diag(a.ravel()), 'diagonal'
        desc = f'{n} values -> diagonal {n}x{n}'
    elif vector_like and a.size == n * n:
        m, source = a.ravel().reshape(n, n), 'full'
        desc = f'{n * n} values -> full {n}x{n} (row-major)'
    else:
        raise ValueError(
            f'{name}: expected {n} values (the diagonal), {n * n} values (a full {n}x{n} '
            f'matrix, row-major) or an {n}x{n} array; got shape {a.shape}.')
    if not np.all(np.isfinite(m)):
        raise ValueError(f'{name}: non-finite entries in {m.tolist()}.')
    if psd_floor < 0.0:
        raise ValueError(f'{name}: psd_floor must be >= 0, got {psd_floor}.')

    info = WeightInfo(name=name, source=source)
    info.messages.append(f'{name}: {desc}')
    scale = max(1.0, float(np.max(np.abs(m))))

    asym = float(np.max(np.abs(m - m.T)))
    if asym > SYMMETRY_RTOL * scale:
        m = 0.5 * (m + m.T)
        info.symmetrized = True
        info.messages.append(
            f'not symmetric (max |W - W^T| = {asym:.3g}); using (W + W^T)/2, the only '
            f'part that affects the cost')

    off = m - np.diag(np.diag(m))
    if np.any(off != 0.0):
        info.off_diagonal = True
        info.messages.append(
            f'non-zero off-diagonal entries (max |W_ij| = {np.max(np.abs(off)):.3g}): the '
            f'cost couples these error components')

    if source == 'diagonal':
        eig_min = float(np.min(np.diag(m)))
        neg = eig_min < -PSD_RTOL * scale
    else:
        w, V = np.linalg.eigh(m)
        eig_min = float(w[0])
        neg = eig_min < -PSD_RTOL * scale
    if neg:
        if not psd_projection:
            raise ValueError(
                f'{name} is not positive semidefinite (min eigenvalue {eig_min:.4g}), which '
                f'makes the MPC cost indefinite. Fix the weights, or enable '
                f'weight_psd_projection to use the nearest PSD matrix instead.')
        if source == 'diagonal':
            w, V = np.diag(m).copy(), np.eye(n)
        clipped = w < psd_floor
        p = (V * np.maximum(w, psd_floor)) @ V.T
        p = 0.5 * (p + p.T)
        info.projected = True
        info.clipped_eigenvalues = [float(x) for x in w[clipped]]
        info.frobenius_change = float(np.linalg.norm(p - m))
        dirs = ', '.join(np.array2string(V[:, i], precision=3) for i in np.where(clipped)[0])
        info.messages.append(
            f'not PSD; projected to the nearest PSD matrix (eigenvalues '
            f'{np.round(w[clipped], 4).tolist()} raised to {psd_floor}, along '
            f'eigenvector(s) {dirs}; ||P - W||_F = {info.frobenius_change:.4g})')
        m = p
    return m, info


def weight_param_vector(m):
    """Flatten a weight matrix for a CasADi/acados parameter (column-major).

    Column-major matches ``casadi.reshape``; the matrices are symmetric anyway.
    """
    return np.asarray(m, dtype=float).flatten(order='F')


def weight_factor(m):
    """Return ``L`` with ``m == L @ L.T`` for a symmetric positive-semidefinite weight.

    Uses the eigen square root rather than Cholesky so singular weights (a zero
    terminal cost, a rank-deficient coupling) factor too. A diagonal weight gives the
    diagonal ``sqrt`` exactly.
    """
    m = np.asarray(m, dtype=float)
    if is_diagonal(m):
        return np.diag(np.sqrt(np.clip(np.diag(m), 0.0, None)))
    lam, v = np.linalg.eigh(0.5 * (m + m.T))
    return v * np.sqrt(np.clip(lam, 0.0, None))


def weight_split(m):
    """Split a positive-semidefinite weight as ``m == diag(d) + L @ L.T``.

    ``d`` keeps the largest uniform share of the diagonal that leaves the remainder
    positive semidefinite: ``d = c * diag(m)`` with ``c`` the smallest eigenvalue of the
    correlation matrix ``diag(m)^-1/2 m diag(m)^-1/2`` (``c = 1`` for a diagonal weight,
    so ``L = 0``). Returns ``(d, L)``.
    """
    m = np.asarray(m, dtype=float)
    m = 0.5 * (m + m.T)
    dg = np.clip(np.diag(m), 0.0, None)
    pos = dg > 0.0
    c = 1.0
    if pos.any():
        s = 1.0 / np.sqrt(dg[pos])
        corr = m[np.ix_(pos, pos)] * np.outer(s, s)
        c = float(np.clip(np.linalg.eigvalsh(corr)[0], 0.0, 1.0))
    d = c * dg
    return d, weight_factor(m - np.diag(d))


def is_diagonal(m):
    """True when a weight matrix has no non-zero off-diagonal entry."""
    m = np.asarray(m, dtype=float)
    return not np.any(m - np.diag(np.diag(m)))


def log_weight_info(logger, info):
    """Log a :class:`WeightInfo` at INFO, or WARN when it changed or coupled anything.

    Works with an rclpy logger (``warn``) and a ``logging.Logger`` (``warning``).
    """
    if logger is None:
        return
    if info.is_warning:
        (getattr(logger, 'warning', None) or logger.warn)(info.summary())
    else:
        logger.info(info.summary())


def bryson_weights(
    max_state_errors: dict,
    max_inputs: dict,
    max_input_rates: dict = None,
) -> tuple:
    """Diagonal Q, R (and optionally Rd) via Bryson's rule: weight_ii = 1 / e_max_i².

    Args:
        max_state_errors: {'x', 'y', 'v', 'psi'} — max acceptable state error (m, m, m/s, rad).
        max_inputs: {'a', 'delta'} — max acceptable input magnitude (m/s², rad).
        max_input_rates: optional {'jerk', 'steer_rate'} — max acceptable input rate (m/s³, rad/s).

    Returns:
        (Q, R, Rd) where Q is (4×4), R is (2×2), Rd is (2×2) or None.

    Raises:
        ValueError: if any bound is zero, negative or not finite (a zero bound would
            divide by zero, a NaN would give NaN weights).
    """
    groups = [('max_state_errors', max_state_errors), ('max_inputs', max_inputs)]
    if max_input_rates is not None:
        groups.append(('max_input_rates', max_input_rates))
    for group, bounds in groups:
        for key, value in bounds.items():
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(f"Bryson's rule needs a finite bound > 0; "
                                 f"got {group}['{key}'] = {value}.")
    Q = np.diag([
        1.0 / max_state_errors['x'] ** 2,
        1.0 / max_state_errors['y'] ** 2,
        1.0 / max_state_errors['v'] ** 2,
        1.0 / max_state_errors['psi'] ** 2,
    ])
    R = np.diag([
        1.0 / max_inputs['a'] ** 2,
        1.0 / max_inputs['delta'] ** 2,
    ])
    Rd = None
    if max_input_rates is not None:
        Rd = np.diag([
            1.0 / max_input_rates['jerk'] ** 2,
            1.0 / max_input_rates['steer_rate'] ** 2,
        ])
    return Q, R, Rd
