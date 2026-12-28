"""Local Ridge solve and calibration including the multivariate action extension."""

import torch

from . import multivariate
from .stats import lag


# fog267.py · transform
def transform(S, M, k, name):
    r = k[..., None, None]
    A, E, O = M.unbind(-3)
    if name.endswith("exact"):
        r = r / (1 - r / 2)
    mid = A + E / 2 - S / 4
    center = S + r.square() * mid
    if name.startswith("backmid"):
        return center - r * E
    if name.startswith("foremid"):
        return center + r * E
    return center


# fog106.py · effect
def fog106_effect(d, L, C, kind):
    h = d / (d + L * (-C).exp())
    if kind == "power":
        return L * (-C * h.square()).exp()
    if kind == "release":
        return L * (-C * h * (2 - h)).exp()
    change = h - d / (d + L)
    path = fog104_effect(d, L, C, "path")
    if kind == "pathpower":
        return path * change.exp()
    if kind == "pathrelease":
        return path * (-change).exp()
    raise ValueError(kind)


# fog104.py · effect
def fog104_effect(d, L, C, kind):
    if kind == "flow":
        return fog104_flow(d, L, C)
    if kind == "path":
        return L * (d + L) / (d * C.exp() + L)
    if kind == "start":
        return L * torch.exp(-C * d / (d + L))
    if kind == "end":
        return L * torch.exp(-C * d / (d + L * (-C).exp()))
    raise ValueError(kind)


# fog560.py · adjust
def adjust(a, b, mask, x):
    if b.size(-1) == 1:
        return fog375_adjust(a, b, mask, x)
    ok = mask[..., :1]
    return fog560_calibrate(a, fog560_project(a, b, ok), ok)


# fog560.py · calibrate
def fog560_calibrate(a, b, mask, *, memory=True):
    if a.size(-1) != 2 or not memory:
        return multivariate.calibrate(a, b, mask, memory=memory)
    a, b = (a.double(), b.double())
    p = b.size(-1)
    assert p > 1 and mask.size(-1) == 1 and mask[:, 1:].all()
    active = mask & fog560_previous(mask)
    t = active.cumsum(1).double()
    e = (a - fog560_previous(b)) * (active & fog560_previous(active))
    f = (b - a) * active
    rho = fog560_previous(
        fog560_div((f * fog560_previous(f)).cumsum(1).abs(), f.square().cumsum(1))
    )
    n = fog560_previous(t)
    q = fog560_trace(f, rho * n / (n + 2))
    v = fog560_previous(q)
    m = fog560_scale(e, t, 48.0 + mask[:, :1].double())
    x = fog560_div(t, q.square().cumsum(1)).sqrt()
    Y = fog560_div(e.square().cumsum(1), t).sqrt()
    y = fog560_div(torch.ones_like(Y), Y)
    i, j = torch.triu_indices(2, 2, 1, device=a.device)
    motion = (a - fog560_previous(a)) * (active & fog560_previous(active))
    D, C, price = fog560_coupling(q, e, fog560_previous(f), i, j, motion)
    cov = fog560_div(
        motion.prod(-1, keepdim=True).cumsum(1),
        motion.square().cumsum(1).prod(-1, keepdim=True).sqrt(),
    )
    G = v.square().cumsum(1) * x.square()
    U = q * x
    energy = G.sum(-1, keepdim=True) + 2 * U.square().sum(-1, keepdim=True)
    M = 2 * v.prod(-1, keepdim=True).cumsum(1) * x.prod(-1, keepdim=True)
    M = M - 4 * U.prod(-1, keepdim=True) + 4 * fog560_div(t, m) * (t >= 2) * cov
    N = G.diff(dim=-1) + 2 * U.square().diff(dim=-1)
    u = ((v * e).cumsum(1) * x * y).sum(-1, keepdim=True)
    cross = (v.flip(-1) * e).cumsum(1) * x.flip(-1) * y
    w = -cross.diff(dim=-1)
    z = cross.sum(-1, keepdim=True)

    def penalty(c):
        return 4 * torch.where(t >= 2, (t + c * t.square() / (2 * m + 1)) / m, 1.0)

    A = energy + penalty(price)
    H = D / (penalty(1.0) + D * energy)
    g = (z - M * u / A - N * H * w) / (energy + penalty(C) - M.square() / A - N.square() * H)
    h = (u - M * g) / A
    skew = (w - N * g) * H
    rotated = torch.stack([U[..., 1], -U[..., 0]], -1)
    return b + Y * (g * U.flip(-1) - h * U - skew * rotated)


# fog560.py · coupling
def fog560_coupling(q, e, v, i, j, u):
    energy = v.square().cumsum(1)
    den = energy[..., i] * energy[..., j]
    R = fog560_div((v[..., i] * v[..., j]).cumsum(1).square(), den)
    D = (1 - R).clamp(0, 1) * (den > 0)

    def overlap(u, w):
        mag = (u * w).abs().cumsum(1)
        return fog560_div(mag.square(), u.square().cumsum(1) * w.square().cumsum(1)).clamp(0, 1)

    alignment = fog560_div((v * u).cumsum(1).relu(), (energy * u.square().cumsum(1)).sqrt()).clamp(
        0, 1
    )
    confidence = 1 - (1 - alignment[..., i]) * (1 - alignment[..., j])
    marg = q.square().cumsum(1) * e.square().cumsum(1)
    w = (q * e).abs().sqrt()
    mass = fog560_div(
        (w[..., i] * w[..., j]).cumsum(1).square(), (marg[..., i] * marg[..., j]).sqrt()
    ).clamp(0, 1)
    cross = (overlap(q[..., i], e[..., j]) + overlap(q[..., j], e[..., i])) / 2
    A = 1 - (R.clamp(0, 1) * confidence * (1 - cross)).mean(-1, keepdim=True)
    return (D, 1 - D * (1 - mass), A)


# fog560.py · div
def fog560_div(x, y):
    return torch.where(y > 0, x / y, 0.0)


# fog560.py · inertia
def fog560_inertia(f, active):
    pair = active & fog560_previous(active)
    past = fog560_previous(f)
    den = ((f.square() + past.square()) * pair).cumsum(1)
    num = 2 * (f * past * pair).cumsum(1)
    return fog560_previous(fog560_div(num, den)).clamp(-1, 1)


# fog560.py · previous
def fog560_previous(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)


# fog560.py · project
def fog560_project(a, b, mask):
    p = a.size(-1)
    if p != 2:
        return multivariate.project(a, b, mask)
    a, raw = (a.double(), b.double())
    assert mask.size(-1) == 1 and mask[:, 1:].all()
    active = mask & fog560_previous(mask)
    pair = active & fog560_previous(active)
    n = pair.cumsum(1).double()
    u = (a - fog560_previous(a)) * active
    e = (a - fog560_previous(raw)) * active

    def energy(x):
        return ((x.square() + fog560_previous(x).square()) * pair).cumsum(1)

    Y = fog560_div(energy(u), 2 * n).sqrt()
    X = fog560_div(energy(e), 2 * n).sqrt()
    W = fog560_div(energy(e), energy(e) + energy(u - e))
    change = (raw - fog560_previous(raw)) * pair
    rho = fog560_inertia(change, pair).relu()
    z = change + rho * fog560_previous(change)
    surprise = e + fog560_inertia(e, active).relu() * fog560_previous(e)
    x = fog560_div(z, Y)
    rv = z.square().cumsum(1)
    remote = (z.abs().cumsum(1).square() - rv - 2 * (z * fog560_previous(z)).abs().cumsum(1)).relu()
    bv = torch.pi / 2 * fog560_div(n * remote, (n - 1) * (n - 2))
    share = fog560_div((rv - bv).relu(), rv) * (n > 2)
    power = fog560_div(n * z.square(), rv)
    i, j = torch.triu_indices(p, p, 1, device=a.device)
    q = (share[..., i] * share[..., j]).sqrt()
    R = (power[..., i] + power[..., j]) / 2
    w = fog560_div(2 * R, R + (1 - q))
    V = 48.0 + mask[:, :1].double() + ((n + 1) * (1 - q)).square() / (2 * p + 1)

    def term(i, j):
        return fog560_div(
            (u[..., i] * fog560_previous(surprise)[..., j] * pair).cumsum(1), Y[..., i] * Y[..., j]
        )

    moment = term(i, j) + term(j, i) + x[..., i] * x[..., j]
    use = X * Y > 0
    factor = (use[..., i] & use[..., j]) * (w / (2 * V)).sqrt()
    A = x.flip(-1) * factor * W.sqrt()
    step = A * (moment * factor) / (1 + A.square().sum(-1, keepdim=True))
    return (raw - Y * W.sqrt() * step).to(b.dtype)


# fog560.py · scale
def fog560_scale(e, t, H):
    p = e.size(-1)
    i, j = torch.triu_indices(p, p, 1, device=e.device)
    n = (t - 1).clamp_min(0)
    A = e.square().cumsum(1)
    den = A[..., i] * A[..., j]
    R = fog560_div((e[..., i] * e[..., j]).cumsum(1).square(), den).clamp(0, 1)
    logbf = 0.5 * ((n - 1) * H.log1p() - n * torch.log1p(H * (1 - R)))
    m = 2 * (logbf * ((den > 0) & (n > 1))).sigmoid().mean(-1, keepdim=True)
    return m


# fog560.py · trace
def fog560_trace(f, rho):
    q = [f[:, 0]]
    for i in range(1, f.size(1)):
        q.append(f[:, i] + rho[:, i] * q[-1])
    return torch.stack(q, 1)


# fog375.py · adjust
def fog375_adjust(a, b, mask, x):
    ok = mask[..., :1]
    return b.double() + fog375_delta(a, b, ok, (x.double() - lag(x.double())) * (ok & lag(ok)))


# fog375.py · delta
def fog375_delta(a, b, mask, z, extra=False):
    a, b, z = (a.double(), b.double(), z.double())
    ok = mask[..., :1]
    if a.size(-1) > 1:
        raise ValueError("Scalar correction requires one action")
    f, _, e, t, V, data = fog320_features(a, b, ok)
    H = 49.0 - (~ok[:, :1]).double()
    n = (t - 1).clamp_min(0)
    N = n.square() / 3
    d = (a - lag(a)) * (t > 0)
    x = torch.cat([z, d], -1)
    v = lag(x)
    A = v.square().cumsum(1)
    B = (x.square() * (t > 1)).cumsum(1)
    U = (v * x).cumsum(1)
    norm = A + B

    def total(g):
        return fog331_divide(g, norm).sum(-1, keepdim=True)

    L, R, S = map(total, (A, B, U))
    r = fog331_divide(S, L).clamp(-1, 1)
    c = fog331_divide(2 * r * S - r * r * L, R).clamp(0, 1) * (norm[..., :-1] > 0).any(
        -1, keepdim=True
    )
    u = lag(f)
    h = lag(d)
    F = u.square().cumsum(1)
    D = h.square().cumsum(1)
    M = (u * h).cumsum(1)
    Y = (u * e).cumsum(1)
    G = (F - 2 * r * M + r * r * D).clamp_min(0)
    Q = f - r * d
    J = (1 - c) * H + c * N
    X = F + (2 * n + N) * fog331_divide(data["F"], t)
    intercept = f * fog331_divide(Y, X)
    slope = fog331_divide(F - r * M, X)
    y = Y - r * (h * e).cumsum(1)
    den = c * G + J * fog331_divide(G + Q.square(), t)
    coef = fog331_divide(c * (y - slope * Y), den - c * (F - r * M) * slope)
    part = (Q - slope * f) * coef
    if extra:
        return (intercept + part, intercept - part, Q * fog331_divide(c * y, den))
    return intercept + part


# fog320.py · features
def fog320_features(a, ref, ok):
    seen = ok & lag(ok)
    done = seen & lag(seen)
    f = (ref - a) * seen
    d = (a - lag(a)) * done
    e = (a - lag(ref)) * done
    n = seen.cumsum(1).double()
    V = 49.0 - (~ok[:, :1]).double() + n.square() / 3
    ff = f.square().cumsum(1)
    scales = dict(F=ff, D=d.square().cumsum(1) + f.square(), Q=ff + e.square().cumsum(1))
    return (f, d, e, n, V, scales)


# fog331.py · divide
def fog331_divide(x, y):
    return torch.where(y > 0, x / y, 0.0)


# fog104.py · flow
def fog104_flow(d, L, C):

    def update(t):
        discount = -(-t).expm1()
        return t + (d * (C - t) - L * discount) / (d + L * (-t).exp())

    with torch.no_grad():
        t = torch.zeros_like(d)
        for _ in range(9):
            t = update(t)
    return L * (-update(t)).exp()


class LocalResolver(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("params", torch.tensor([0.0, 0.0, -2.0]))
        self.register_buffer("raw", torch.tensor(100.0))
        self.kind = "pathrelease"
        self.rule = "backmidexact"

    # fog106.py · penalty
    def penalty(self, d, f):
        n = (3 * f[..., 0, 4:5]).expm1().round()
        p = (2 * f[..., 0, 5:6]).expm1().round()
        fit = torch.where(n > p, (n * f[..., 0, 7:8] - p) / (n - p).clamp_min(1), 0.0).clamp(
            1e-08, 1
        )
        gain, power, weak = 6 * self.params.sigmoid()
        z = fit.pow(0.25 + power)
        return fog106_effect(
            d, 5.01 * torch.exp(weak * n / (n + p + 1) * (1 - z)), gain * z, self.kind
        )

    # fog267.py · forward
    def forward(self, g, b, q, f):
        d, v = torch.linalg.eigh((g + g.mT) * 0.5)
        d = d.clamp_min(0)
        project = lambda w: (w.unsqueeze(-2) @ v).squeeze(-2)
        penalty = self.penalty(d, f)
        beta = (v @ (project(b) / (d + penalty)).unsqueeze(-1)).squeeze(-1)
        p = q.size(-1)
        diff = beta - f[..., 78]
        A = f[..., 81 : 81 + p]
        J = f[..., 0, 79]
        excess = (diff * (A @ diff.unsqueeze(-1)).squeeze(-1)).sum(-1)
        cost = torch.where(J > 0, excess.clamp_min(0) / J.clamp_min(1e-30), 0.0)
        k = self.raw.sigmoid() * f[..., 0, 6] * f[..., 0, 75] / (1 + f[..., 0, 76] * cost)
        M = f[..., 109:].unflatten(-1, (3, -1))[..., : p + 1].transpose(-3, -2)
        S = torch.cat([g, b[..., None]], -1)
        updated = transform(S.double(), M.double(), k.double(), self.rule)
        R = v.double() * penalty.double().unsqueeze(-2) @ v.double().mT
        slope = (
            torch.linalg.solve(updated[..., :p] + R, updated[..., p, None]).squeeze(-1).to(q.dtype)
        )
        m = (q * slope).sum(-1) - k * (f[..., 0, 74] - (f[..., 73] * slope).sum(-1))
        err = f[..., 0, 98] - (f[..., 97] * slope).sum(-1)
        return (m.clamp(-10, 10) + f[..., 0, 102] * err).clamp(-10, 10)
