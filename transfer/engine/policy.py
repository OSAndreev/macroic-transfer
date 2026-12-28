"""T41/T42. In-context prediction, features for transfer and fitting moments."""

import numpy as np
import torch

from .features import (
    fog672_covars,
    fog1104_six,
    fog1120_initialize,
    fog1174_energy,
    fog1174_signature,
    fog1446_signals,
    fog2775_conf,
    lag,
)
from .local import LocalResolver, adjust
from .projection import boxes, project
from .stats import examples

FIELDS = ("env", "x", "prev", "valid", "mask", "na")
ALPHA32 = float(torch.tensor(np.log(3.0), dtype=torch.float32).sigmoid())


def unitnet():
    return LocalResolver().eval()


# t41.py · design
def design(obs, theta):
    assert set(obs) == set(FIELDS)
    na = int(obs["na"][0])
    a = obs["prev"][:, :, :na].astype(float)
    m = obs["mask"][:, :, :na]
    x = obs["x"].astype(float)
    coef = {"energy": np.zeros(4), "serial": theta}
    for ix, (C, D, A, Z) in core_batches(obs, coef):
        X = [features42(x[ix], a[ix], m[ix], c) for c in C]
        for j in (0, 1):
            np.testing.assert_allclose(X[j][..., :12], D[j], atol=1e-10)
        yield (ix, C, X, a[ix], Z)


# t41.py · observations
def observations(g):
    obs = {k: g[k] for k in FIELDS}
    assert np.all(obs["na"] == obs["na"][0])
    assert len(set(obs["env"])) == 1
    obs["env"] = np.zeros(len(obs["env"]), dtype=int)
    return obs


# t41.py · predict
def predict(obs, theta, W):
    assert theta.shape == (4,) and W.shape == (2, 42)
    out = []
    for ix, C, X, a, Z in design(obs, theta):
        vals = [C[1] + X[1] @ W[1], C[0] + X[0] @ W[0], C[1], C[0]]
        out.append(project(np.stack(vals), a, Z))
    p = np.concatenate(out, axis=1)
    assert np.isfinite(p).all()
    return p


# t30.py · core_batches
def core_batches(g, coef):
    for ids in np.array_split(np.arange(len(g["env"])), max(1, int(np.ceil(len(g["env"]) / 192)))):
        yield (ids, solve_core(subset(g, ids), coef))


# t30.py · div
def t30_div(x, y):
    return torch.where(y > 0, x / y, 0.0)


# t30.py · online
def feedback(a, m, b, d):
    closed = m & t30_previous(m) & t30_previous(t30_previous(m))
    e = (a - t30_previous(b)) * closed
    v = t30_previous(d) * closed
    s = t30_div(2 * e * v, e.square() + v.square())
    n = closed.cumsum(1)
    pair = closed & t30_previous(closed)
    rho = t30_div(
        2 * (s * t30_previous(s) * pair).cumsum(1),
        ((s.square() + t30_previous(s).square()) * pair).cumsum(1),
    )
    return torch.stack([torch.ones_like(s), t30_div(s.cumsum(1), n), s, rho * s], -1)


# t30.py · previous
def t30_previous(x):
    return torch.nn.functional.pad(x[:, :-1], (1, 0))


# t30.py · rows
def rows(g, verify=False):
    net = unitnet()
    for _, idx, j, vals in examples(g, False):
        a = torch.from_numpy(g["prev"][idx, :, j])
        m = torch.from_numpy(g["mask"][idx, :, j])
        shift, d = derivative(net, vals)
        b = a + shift.view_as(a)
        d = d.view_as(a).double()
        x = feedback(a.double(), m, b.double(), d)
        if verify:
            t30_audit(a[:3].double(), m[:3], b[:3].double(), d[:3], x[:3])
        yield (net, idx, j, vals, a, m, b, d, x)


# t30.py · solve_core
def solve_core(g, coef):
    na = int(g["na"][0])
    x = torch.from_numpy(g["x"])
    a = torch.from_numpy(g["prev"][:, :, :na])
    m = torch.from_numpy(g["mask"][:, :, :na])
    w = torch.from_numpy(np.stack(list(coef.values())))
    amps = np.zeros((len(coef), *a.shape))
    pred = [a.clone() for _ in coef]
    for net, idx, j, vals, act, ok, b, d, h in rows(g):
        for k, r in enumerate(w):
            shift = 0.25 * (h @ r).clamp(-1.0, 1.0)
            strength = torch.where(shift == 0.0, ALPHA32, (0.75 + shift).float())
            amps[k, idx, :, j] = shift.numpy()
            if not r.any():
                p = b
            else:
                p = act + response(net, vals, strength.flatten()).view_as(act)
            pred[k][idx, :, j] = p
    B = torch.stack([adjust(a, y, m[..., :1], x) for y in pred]).double().numpy()
    x = x.double().numpy()
    a = a.double().numpy()
    m = m.numpy()
    C = fog1120_initialize(x, a, m, B)
    D = []
    for c in C:
        k, z = t23_state(a, c, m)
        basis = fog1104_six(a, c, m) * (k > 0)[..., None]
        D.append(np.concatenate([basis, basis * z[..., None]], axis=-1))
    return (C, np.stack(D), amps, boxes(x, a, m))


# common.py · subset
def subset(v, idx):
    return {k: x[idx] for k, x in v.items()}


# sensitivity.py · derivative
def derivative(net, vals):
    with torch.enable_grad():
        alpha = torch.full_like(
            vals[0][:, 0, 0],
            ALPHA32 if vals[0].dtype == torch.float32 else 0.75,
            requires_grad=True,
        )
        b = response(net, vals, alpha)
        (d,) = torch.autograd.grad(b.sum(), alpha)
    assert torch.isfinite(b).all() and torch.isfinite(d).all()
    return (b.detach(), d.detach())


# sensitivity.py · response
def response(net, values, alpha):
    g, b, q, f, u = values
    scaled = f.clone()
    scaled[..., 0, 6] = f[..., 0, 6] * alpha
    return net(g, b, q, scaled) * u[:, 0]


# t23.py · state
def t23_state(a, c, m):

    def prev(x):
        return np.concatenate([np.zeros_like(x[:, :1]), x[:, :-1]], 1)

    active = m & prev(m) & prev(prev(m))
    P = ((prev(c - a) * active) ** 2).cumsum(1)
    E = (((a - prev(c)) * active) ** 2).cumsum(1)
    return (active.cumsum(1), np.divide(P - E, P + E, out=np.zeros_like(P), where=P + E > 0))


# t32.py · full
def features42(x, a, m, c):
    info = fog1174_energy(x, m)
    h = fog1174_signature(a, c, m, info)
    hist = fog1104_six(a, c, m)
    F = (h[..., None] * hist[..., None, :]).reshape(*c.shape, 36)
    e = fog672_covars(a, c, m)[-1]
    preds = fog1446_signals(x, e, m)[0]
    g = fog2775_conf(lag(lag(preds) * m), e)
    return np.concatenate([F, h * (g["crossTime"] * preds)[..., None]], -1)


# t48.py · inputs
def inputs(g):
    v = {k: g[k] for k in ("x", "prev", "valid", "mask", "na")}
    v["env"] = np.zeros(len(v["na"]), int)
    return v


# t41.py · moments
def moments(g, theta):
    na = int(g["na"][0])
    m = g["mask"][:, :, :na]
    y = g["target"][:, :, :na].astype(float)
    scale = (np.array([v0[m0].var() for v0, m0 in zip(y.T, m.T)]) + 1e-12) * m.sum((0, 1))
    den = np.full(2, 1e-06 * na)
    L = np.zeros((2, 42))
    Q = np.zeros((2, 42, 42))
    for ix, C, features, a, Z in design(observations(g), theta):
        u = (m[ix] / scale).ravel()
        for j in [0, 1]:
            res = (C[j] - y[ix]).ravel()
            X = features[j].reshape(-1, 42)
            L[j] += 2 * (u * res) @ X
            Q[j] += X.T * u @ X
            den[j] += u * res @ res
    return (L / den[:, None], Q / den[:, None, None])


# t30.py · audit
def t30_audit(a, m, b, d, x):
    check = lambda r, t: torch.testing.assert_close(r, t, atol=1e-10, rtol=1e-09)
    check(x, feedback(-3 * a, m, -3 * b, -3 * d))
    assert x.abs().max() <= 1.0 + 1e-10
    for t in (3, 15, 37, 49):
        check(x[:, :t], feedback(a[:, :t], m[:, :t], b[:, :t], d[:, :t]))
        for j in range(min(3, len(a))):
            start = int(not m[j, 0]) + 1
            q = d[j, start:t]
            err = a[j, start + 1 : t + 1] - b[j, start:t]
            s = t30_div(2 * q * err, q * q + err * err)
            rho = t30_div(2 * s[:-1] @ s[1:], s[:-1] @ s[:-1] + s[1:] @ s[1:])
            check(x[j, t], torch.stack([s.new_tensor(1.0), s.mean(), s[-1], rho * s[-1]]))
