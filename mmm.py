from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MMMConfig:
    lambda_tau: float = 10.0
    epsilon: float = 1e-5
    variance_floor: float = 1e-10
    minimum_overlap: int = 1


def _prepare(x, mask):
    x = np.asarray(x, dtype=float)
    mask = ~np.isnan(x) if mask is None else np.asarray(mask, dtype=bool)
    if mask.shape != x.shape:
        raise ValueError("Mask and operand must have the same shape")
    return np.where(mask, np.nan_to_num(x, nan=0.0), 0.0), mask


def _moments(x, mask, axis, floor):
    count = mask.sum(axis=axis)
    total = np.where(mask, x, 0.0).sum(axis=axis)
    values = x[mask]
    global_mean = float(values.mean()) if values.size else 0.0
    global_var = float(values.var()) if values.size else 1.0
    mean = np.divide(total, count, out=np.full_like(total, global_mean, dtype=float), where=count > 0)
    centered = x - np.expand_dims(mean, axis=axis)
    sq = np.where(mask, centered * centered, 0.0).sum(axis=axis)
    var = np.divide(sq, count, out=np.full_like(sq, global_var, dtype=float), where=count > 0)
    return mean.astype(float), np.maximum(var, floor).astype(float)


def _loglik(t, m, var_prod, quad, cross):
    det = var_prod - t * t
    valid = det > 0.0
    safe = np.where(valid, det, 1.0)
    value = -0.5 * m * np.log(safe) - 0.5 * (quad - 2.0 * t * cross) / safe
    return np.where(valid, value, -np.inf)


def _covariance_ml(overlap, var_a, var_b, sumsq_a, sumsq_b, cross, epsilon, minimum_overlap):
    m = np.asarray(overlap, dtype=float)
    va, vb = np.asarray(var_a, dtype=float), np.asarray(var_b, dtype=float)
    var_prod = va * vb
    quad = vb * sumsq_a + va * sumsq_b
    valid = (m >= minimum_overlap) & (var_prod > 0.0)
    m_safe = np.where(valid, m, 1.0)
    a2 = -cross / m_safe
    a1 = (quad - m * var_prod) / m_safe
    a0 = -(cross * var_prod) / m_safe
    p = a1 - a2 * a2 / 3.0
    q = 2.0 * a2**3 / 27.0 - a2 * a1 / 3.0 + a0
    disc = (q / 2.0) ** 2 + (p / 3.0) ** 3
    shift = -a2 / 3.0
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    root1 = np.cbrt(-q / 2.0 + sqrt_disc) + np.cbrt(-q / 2.0 - sqrt_disc) + shift
    radius3 = 2.0 * np.sqrt(np.maximum(-p / 3.0, 0.0))
    denom = 2.0 * np.sqrt(np.maximum(-(p / 3.0) ** 3, 0.0))
    cos_arg = np.divide(-q, denom, out=np.ones_like(q), where=denom > 1e-30)
    theta = np.arccos(np.clip(cos_arg, -1.0, 1.0))
    three_real = disc < 0.0
    roots = [np.where(three_real, radius3 * np.cos((theta + 2.0 * np.pi * k) / 3.0) + shift, root1) for k in range(3)]
    radius = (1.0 - epsilon) * np.sqrt(np.maximum(var_prod, 0.0))
    candidates = [np.zeros_like(m), -radius, radius, *roots]
    bounded, scores = [], []
    for candidate in candidates:
        inside = valid & np.isfinite(candidate) & (candidate >= -radius) & (candidate <= radius)
        value = np.where(inside, candidate, 0.0)
        bounded.append(value)
        scores.append(np.where(inside, _loglik(value, m, var_prod, quad, cross), -np.inf))
    stacked_values = np.stack(bounded, axis=0)
    best = np.argmax(np.stack(scores, axis=0), axis=0)
    tau = np.take_along_axis(stacked_values, best[None, ...], axis=0)[0]
    return np.where(valid, tau, 0.0)


def mmm_multiply(a, b, mask_a=None, mask_b=None, config=None):
    cfg = config or MMMConfig()
    a, mask_a = _prepare(a, mask_a)
    b, mask_b = _prepare(b, mask_b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible matrix shapes: {a.shape} and {b.shape}")

    mean_a, var_a = _moments(a, mask_a, axis=1, floor=cfg.variance_floor)
    mean_b, var_b = _moments(b, mask_b, axis=0, floor=cfg.variance_floor)
    ma, mb = mask_a.astype(float), mask_b.astype(float)
    nma, nmb = 1.0 - ma, 1.0 - mb
    centered_a = (a - mean_a[:, None]) * ma
    centered_b = (b - mean_b[None, :]) * mb
    overlap = ma @ mb
    sumsq_a = (centered_a * centered_a) @ mb
    sumsq_b = ma @ (centered_b * centered_b)
    cross = centered_a @ centered_b
    va, vb = var_a[:, None], var_b[None, :]
    tau_ml = _covariance_ml(overlap, va, vb, sumsq_a, sumsq_b, cross, cfg.epsilon, cfg.minimum_overlap)
    shrink = np.divide(overlap, overlap + cfg.lambda_tau, out=np.zeros_like(overlap), where=overlap > 0)
    radius = (1.0 - cfg.epsilon) * np.sqrt(np.maximum(va * vb, 0.0))
    tau = np.clip(shrink * tau_ml, -radius, radius)

    complete = a @ b
    x_only_sum = a @ nmb
    x_only_quad = (a * (a - mean_a[:, None])) @ nmb
    y_only_sum = nma @ b
    y_only_quad = nma @ (b * (b - mean_b[None, :]))
    neither = nma @ nmb
    slope_y_x = np.divide(tau, va, out=np.zeros_like(tau), where=va > cfg.variance_floor)
    slope_x_y = np.divide(tau, vb, out=np.zeros_like(tau), where=vb > cfg.variance_floor)
    return complete + mean_b[None, :] * x_only_sum + slope_y_x * x_only_quad + mean_a[:, None] * y_only_sum + slope_x_y * y_only_quad + neither * (mean_a[:, None] * mean_b[None, :] + tau)
