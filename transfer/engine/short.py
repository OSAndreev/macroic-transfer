"""T415. Family-excluded inference with separate three- and four-decision corrections."""

import numpy as np
import torch

from .policy import features42, solve_core
from .projection import project


# t460.py · direct
def direct(obs, params):
    theta, w, s, r, W, coef = params
    assert set(obs) == {"x", "prev", "valid", "mask", "na", "env"} and (not obs["env"].any())
    z = t207_obs(obs)
    q = t92_core(obs, theta, w)
    z["Z"] = q["Z"]
    b = q["no42"] + t195_delta(q["X"], w, s, r)
    return policies(z, q["zero"], q["no42"], b, W, coef)


# t207.py · obs
def t207_obs(g):
    n = int(g["na"][0])
    return dict(a=g["prev"][:, :, :n].astype(float), x=g["x"].astype(float), m=g["mask"][:, :, :n])


# t92.py · core
@torch.no_grad()
def t92_core(obs, theta, w):
    C, X, a, m, Z = t85_design(obs, theta, True)
    return dict(a=a, m=m, Z=Z[..., :2], no42=C[0], zero=C[1], X=X, rich=C[0] + X @ w)


# t85.py · design
def t85_design(obs, theta, extra=False):
    coef = {"serial": theta}
    if extra:
        coef["zero"] = np.zeros_like(theta)
    C, D, A, Z = solve_core(obs, coef)
    na = int(obs["na"][0])
    x = obs["x"].astype(float)
    a = obs["prev"][:, :, :na].astype(float)
    m = obs["mask"][:, :, :na]
    X = features42(x, a, m, C[0])
    np.testing.assert_allclose(X[..., :12], D[0], rtol=0.0, atol=1e-10)
    return (C, X, a, m, Z)


# t195.py · delta
def t195_delta(X, w, s, r):
    return s * r * t149_response(X, w[None])[..., 0]


# t149.py · response
def t149_response(X, W):
    d = X @ W.T
    n = (X**2).mean(-1)[..., None] * (W**2).sum(1)
    return d * t109_ratio(d**2, n)


# t109.py · ratio
def t109_ratio(a, b):
    return np.divide(a, a + b, out=np.zeros_like(a), where=a + b > 0)


# t457.py · policies
def policies(z, zero, response, b, W, coef):
    a, x, m = (z[k] for k in ("a", "x", "m"))
    p = [adjust_early(a, x, m, y) for y in (zero, response, b)]
    p += [
        adjust_early(a, x, m, b, W),
        adjust_feedback(a, x, m, b, W, coef * [1.0, 1.0, 1.0, 0.0]),
        adjust_feedback(a, x, m, b, W, coef),
    ]
    return project(np.stack(p), a, z["Z"])


# early_transfer.py · adjust
def adjust_early(previous, states, available, baseline, weights=None, amplitude=0.5):
    """Return one adjusted forecast array of shape (windows, rows, action columns).

    Pass weights=None for the shared analytic two-action rule alone.
    Pass a (2,18) weight matrix from a model trained without the recipient family
    to also adjust the predictions at three and four known actions.
    """
    a = np.asarray(previous, dtype=np.float64)
    x = np.asarray(states, dtype=np.float64)
    ok = np.asarray(available, dtype=bool)
    result = np.array(baseline, dtype=np.float64, copy=True)
    if (
        a.ndim != 3
        or x.ndim != 3
        or a.shape != ok.shape
        or (a.shape != result.shape)
        or (a.shape[:2] != x.shape[:2])
    ):
        raise ValueError("Expected aligned arrays with one row per forecast time")
    if a.shape[1] < 3:
        return result
    if not ok[:, 1:].all():
        raise ValueError("Only the first previous action can be missing")
    missing = ~ok[:, 0]
    if missing.any():
        i, j = np.nonzero(missing)
        smooth = state_coherence(x[:, :3])[i]
        result[i, 2, j] += two_actions(a[i, 1, j], a[i, 2, j], result[i, 2, j], smooth, amplitude)
    if weights is not None:
        for known in (3, 4):
            for delay in (0, 1):
                t = known - 1 + delay
                if t >= a.shape[1]:
                    continue
                i, j = np.nonzero(missing == bool(delay))
                u = a[i, t - 1, j] - a[i, t - 2, j]
                v = a[i, t, j] - a[i, t - 1, j]
                result[i, t, j] += harmonic_change(u, v, weights, known)
    return result


# early_transfer.py · harmonic_change
def harmonic_change(u, v, weights, known):
    """One position's readout. The factor 1/(known-2) is part of the feature map."""
    if known not in (3, 4):
        raise ValueError("The angular response applies at three or four known actions")
    coeff = np.asarray(weights, dtype=np.float64).reshape(2, 9, 2)[known - 3]
    angle = np.arctan2(v, u)[..., None] * np.arange(1, 18, 2)
    response = np.cos(angle) @ coeff[:, 0] + np.sin(angle) @ coeff[:, 1]
    return np.hypot(u, v) * response / (known - 2)


# early_transfer.py · state_coherence
def state_coherence(three_states):
    """Mean fraction of two successive changes along the equal-change direction."""
    x = np.asarray(three_states, dtype=np.float64)
    if x.ndim < 2 or x.shape[-2] != 3:
        raise ValueError("Expected three state rows along the penultimate axis")
    u = x[..., 1, :] - x[..., 0, :]
    v = x[..., 2, :] - x[..., 1, :]
    power = u * u + v * v
    active = power > 0
    score = np.divide((u + v) ** 2, 2 * power, where=active, out=np.zeros_like(power))
    return np.clip(score.sum(-1) / np.maximum(1, active.sum(-1)), 0.0, 1.0)


# early_feedback.py · adjust
def adjust_feedback(previous, states, available, baseline, weights, transfer):
    a = np.asarray(previous, dtype=np.float64)
    x = np.asarray(states, dtype=np.float64)
    mask = np.asarray(available, dtype=bool)
    A, B, C, k = np.asarray(transfer, dtype=np.float64).reshape(4)
    peer = adjust_early(a, x, mask, baseline, weights)
    out = peer.copy()
    for delay in (0, 1):
        t = delay + 2
        if t >= a.shape[1]:
            continue
        i = np.flatnonzero(mask[:, 0, 0] == (delay == 0))
        u = a[i, t - 1] - a[i, t - 2]
        v = a[i, t] - a[i, t - 1]
        z = state_coherence(x[i, t - 2 : t + 1])[:, None] ** 4
        out[i, t] += A * (u + v) * (1 - z) + (B + C * z) * (v - u)
        if t + 1 >= a.shape[1]:
            continue
        old = a[i, t] - peer[i, t - 1]
        new = a[i, t + 1] - peer[i, t]
        power = old**2 + new**2
        gain = np.divide(old**2 - new**2, power, where=power > 0, out=np.zeros_like(power))
        out[i, t + 1] += k * new * gain
    return out


# early_transfer.py · two_actions
def two_actions(first, last, baseline, coherence, amplitude=0.5):
    """The last action change times the sensitivity of a bounded slope."""
    d = np.asarray(last, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    r = np.asarray(baseline, dtype=np.float64) - last
    slope = np.divide(r, d, where=d != 0, out=np.zeros_like(d))
    return amplitude * np.asarray(coherence) ** 4 * d * np.maximum(0.0, 1.0 - slope * slope)


# t460.py · crop
def crop(obs, ix, ends, L):
    assert set(obs) == {"x", "prev", "valid", "mask", "na", "env"} and (not obs["env"].any())
    col = ends[:, None] + np.arange(1 - L, 1)
    assert col.min() >= 0 and col.max() < 50
    part = {k: v[ix[:, None], col] if v.ndim > 1 else v[ix] for k, v in obs.items()}
    assert part["valid"].all() and part["mask"][:, :, : int(part["na"][0])].all()
    return part
