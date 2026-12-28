"""Lagged forecast errors, state motion and the fixed feature basis."""

from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .stats import causal_features

# Fixed coordinate basis of the original 42 features, including eigenvector signs.
with np.load(Path(__file__).with_name("basis.npz")) as _b:
    H_BASIS, R_BASIS = _b["H"], _b["R"]
PRECISION = 5.01
RIDGE_MOVE_FLOOR = 1e-10


# fog1120.py · initialize
def fog1120_initialize(x, a, m, B):
    C = B.copy()
    for k, z, _ in fog1118_features(x[:, :3], a[:, :3], m[:, :3], B[:, :, :3]):
        if k == "both":
            C[:, :, :3] += z
            return C
    raise RuntimeError


# fog1118.py · features
def fog1118_features(x, a, m, B):
    prev = lag(x)
    v = prev - lag(prev)
    w = x - prev
    r = np.divide(w, v, out=np.zeros_like(w), where=v != 0)
    nz = (v != 0) | (w != 0)
    n = nz.sum(-1, keepdims=True)
    lo = np.where(nz, r, 1.0).min(-1, keepdims=True)
    hi = np.where(nz, r, 0.0).max(-1, keepdims=True)
    valid = (v != 0) | ~nz
    ok = valid.all(-1, keepdims=True) & (lo >= 0) & (hi <= 1) & (n > 0)
    active = m & lag(m)
    avail = active & (np.arange(a.shape[1])[None, :, None] >= 2) & ok
    start = avail & ~lag(active)
    late = avail & lag(active)
    u = a - lag(a)
    f = B - a
    l = lo - (hi - lo)
    h = hi + (hi - lo)
    multi = n >= 2
    stable = multi & (l >= 0) & (h <= 1)
    speed = multi & (l > 0.5)
    both = stable & speed

    def project(p, q):
        return np.maximum(np.minimum(p * u, q * u), np.minimum(np.maximum(p * u, q * u), f)) - f

    z = project(l, h)
    yield ("box", project(0.0, 1.0) * start, start)
    yield ("oldbox", project(-1.0, 0.0) * start, start)
    yield ("cone", project(lo, hi) * start, start)
    test = (
        (np.minimum(u * l, u * h) >= np.minimum(-u, 0))
        & (np.maximum(u * l, u * h) <= np.maximum(-u, 0))
    ).all(-1, keepdims=True)
    for k, d in [
        ("oldstable", start & multi & test),
        ("robust", start & multi),
        ("speed", start & speed),
        ("stable", start & stable),
        ("both", start & both),
        ("late_stable", late & stable),
        ("late_both", late & both),
    ]:
        yield (k, z * d, d)
    yield ("reverse", -z * stable * start, stable & start)


# fog672.py · covars
def fog672_covars(a, b, m):
    active = m & lag(m)
    center = divide((a * m).cumsum(-2), m.cumsum(-2))
    g = (a - center) * active
    f = (b - a) * active
    u = (a - lag(a)) * active
    e = (a - lag(b)) * lag(active) * m
    return (g, f, u, e)


# fog672.py · div
def divide(x, y):
    return np.divide(x, y, out=np.zeros(np.broadcast_shapes(x.shape, y.shape)), where=y > 0)


# fog672.py · dot
def dot(x, y):
    return (x * y).cumsum(-2)


# fog672.py · lag
def lag(x):
    return np.concatenate([np.zeros_like(x[..., :1, :]), x[..., :-1, :]], -2)


# fog1104.py · six
def fog1104_six(a, b, m):
    h = fog894_design(a, b, m)[..., :10].swapaxes(1, 2)
    return np.concatenate([h[..., :7] @ H_BASIS, h[..., 9:10]], -1)


# fog894.py · design
def fog894_design(a, b, m):
    _, f, _, e = fog672_covars(a, b, m)
    now = f.swapaxes(-1, -2)[..., None]
    n = len(f[0])
    t = np.arange(n)
    K = R_BASIS[:, -3:]

    def hist(x):
        j = t[None, :] - t[:, None]
        G = np.where((j >= 0)[..., None], K[j], 0.0)
        return (x.swapaxes(-1, -2) @ G.reshape(n, -1)).reshape(*now.shape[:-1], 3)

    v = dot(e, e)
    rho = divide(dot(e, lag(e)), v)
    assert np.abs(rho).max() <= 1.0 + 1e-12
    features = [
        rho * e,
        e,
        lag(rho) * e,
        abs(rho) * e,
        divide(dot(e, lag(lag(e))), v) * e,
        np.roll(rho, len(a) // 2, 0) * e,
    ]
    return np.concatenate([now, hist(lag(f)), hist(e), np.stack(features, -1).swapaxes(1, 2)], -1)


# fog1174.py · energy
def fog1174_energy(x, m):
    active = m & lag(m & lag(m))
    dx = lag(np.diff(x, axis=1, prepend=x[:, :1]))
    assert np.array_equal(active, np.broadcast_to(active[:, :, :1], m.shape))
    D = dx**2 * active[:, :, :1]
    return (D, D.cumsum(1), active)


# fog1174.py · signature
def fog1174_signature(a, c, m, info):
    d, S, active = info
    _, f, _, e = fog672_covars(a, c, m)
    p = lag(f) * active
    u = p * p + e * e
    H = np.stack([u, p * p - e * e, 2 * p * e], -1)
    count = (S > 0.0).sum(2, keepdims=True)
    total = u.cumsum(1)
    weighted = np.zeros_like(H)
    for i in range(d.shape[2]):
        num = (H * d[..., i, None, None]).cumsum(1)
        weighted += divide(num, S[..., i, None, None])
    full = divide(H.cumsum(1), total[..., None])
    full[..., 0] = active
    sync = divide(weighted, (count * total)[..., None])
    return np.concatenate([full, sync], -1)


# fog1446.py · signals
def fog1446_signals(x, e, m, audit=False):
    valid = np.ones_like(m[..., :1])
    obs = valid & lag(valid)
    pair = (m & lag(m & lag(m)))[..., :1]
    S = (
        causal_features(
            torch.from_numpy(x.astype("f")), torch.from_numpy(valid), torch.from_numpy(obs)
        )[1]
        .numpy()
        .astype(float)
    )
    d = (x - lag(x)) * obs
    u = lag(d) * pair
    G = (u[..., None] * u[..., None, :]).cumsum(1)
    scale = (np.sqrt(np.diagonal(G, axis1=-2, axis2=-1)) > RIDGE_MOVE_FLOOR) / S
    c = (u[..., None] * e[..., None, :]).cumsum(1) * scale[..., None]
    q = np.clip(d * scale, -10.0, 10.0)
    k = float(np.float32(PRECISION))
    A = G * (scale[..., None] * scale[..., None, :]) + k * np.eye(G.shape[-1])
    v = np.linalg.solve(A, q[..., None])[..., 0]
    h = (v * q).sum(-1, keepdims=True)
    p = (v[..., None, :] @ c)[..., 0, :]
    prior = (q * q).sum(-1, keepdims=True) / k
    assert (h >= -1e-11).all() and (h <= prior + 1e-10).all()
    z = 1.0 + h
    if audit:
        b = np.linalg.solve(A + q[..., None] * q[..., None, :], c)
        np.testing.assert_allclose((q[..., None, :] @ b)[..., 0, :], p / z, atol=1e-10)
    return (p, p / z, p / np.sqrt(z), p * np.sqrt(z), p / (1.0 + prior), p * h / z)


# fog2775.py · conf
def fog2775_conf(x, y):
    if x.shape[-1] > 2:
        return {"crossTime": strength(x, y)}
    prior = fog2736_conf(x, y)
    raw = prior["aligned"]
    if x.shape[-1] == 1:
        return {
            k: raw
            for k in ("aligned", *("crossTime", "procrustes", "signGroup", "sameTime", "blockTime"))
        }
    energy = dot(x, x) + dot(y, y)
    a, d = np.moveaxis(divide(dot(x, y), energy), -1, 0)
    denom = energy[..., 0] * energy[..., 1]
    h = (abs(a) + abs(d)) ** 2
    b = x[..., 0] * y[..., 1]
    c = x[..., 1] * y[..., 0]

    def side(v):
        old = lag(v.cumsum(-1)[..., None])[..., 0]
        allpairs = 2 * v * old
        previous = lag(v[..., None])[..., 0]
        within = 2 * v * previous * (np.arange(v.shape[-1]) % 2)
        return divide(np.stack([allpairs, v * v, allpairs - within]).cumsum(-1), denom)

    sq = np.maximum(h, np.maximum((a + d) ** 2 + side(b - c), (a - d) ** 2 + side(b + c)))
    vals = np.where((denom > 0)[..., None], np.sqrt(np.minimum(sq, 1.0))[..., None], raw)
    assert (vals[0] <= prior["procrustes"] + 1e-10).all()
    return dict(
        aligned=raw,
        procrustes=prior["procrustes"],
        signGroup=prior["signGroup"],
        crossTime=vals[0],
        sameTime=vals[1],
        blockTime=vals[2],
    )


# fog2736.py · conf
def fog2736_conf(x, y):
    raw = fog2736_standard(x, y)
    assert x.shape[-1] in (1, 2)
    if x.shape[-1] == 1:
        return {
            k: raw
            for k in ("aligned", *("procrustes", "commonSign", "signGroup", "exchange", "rotation"))
        }
    energy = dot(x, x) + dot(y, y)
    norm = np.sqrt(energy)
    diag = divide(dot(x, y), energy)
    cross = divide(dot(x, y[..., ::-1]), norm * norm[..., ::-1])
    a, d = (diag[..., 0:1], diag[..., 1:2])
    b, c = (cross[..., 0:1], cross[..., 1:2])
    so = np.hypot(a + d, b - c)
    ref = np.hypot(a - d, b + c)
    ok = (energy > 0).all(-1, keepdims=True)
    stats = (np.maximum(so, ref), abs(a + d), abs(a) + abs(d), abs(b) + abs(c), so)
    ans = {
        k: np.where(ok, v, raw)
        for k, v in zip(("procrustes", "commonSign", "signGroup", "exchange", "rotation"), stats)
    }
    assert (ans["procrustes"] + 1e-12 >= ans["signGroup"]).all()
    return dict(aligned=raw, **ans)


# fog2736.py · standard
def fog2736_standard(x, y):
    return abs(divide(2 * dot(x, y), dot(x, x) + dot(y, y)))


# T42 resume. General cross-time rule for more than two action components.
def strength(x, y, audit=False):
    energy = (x * x + y * y).cumsum(1)
    diag = divide((x * y).cumsum(1), energy)
    if x.shape[-1] == 1:
        return 2 * abs(diag)
    gain = np.zeros_like(x[..., 0])
    for i, j in combinations(range(x.shape[-1]), 2):
        a, b = diag[..., i], diag[..., j]
        best = abs(a) + abs(b)
        den = energy[..., i] * energy[..., j]
        for sign in (-1, 1):
            v = x[..., i] * y[..., j] - sign * x[..., j] * y[..., i]
            old = np.zeros_like(v)
            old[:, 1:] = v[:, :-1].cumsum(1)
            square = (a + sign * b) ** 2 + divide(2 * (old * v).cumsum(1), den)
            improvement = np.sqrt(square.clip(0)) - best
            gain = np.maximum(gain, np.where(den > 0, improvement, 0.0))
    scale = divide(2 * (abs(diag).sum(-1) + gain), (energy > 0).sum(-1))
    return np.minimum(scale, 1.0)[..., None] * (energy > 0)
