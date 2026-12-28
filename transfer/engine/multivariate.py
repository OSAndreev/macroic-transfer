"""Causal calibration with separate reciprocal and skew components."""

from math import sqrt

import torch


def previous(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)


def project(a, b, mask):
    p = a.size(-1)
    if p == 1:
        return b
    a, raw = a.double(), b.double()
    assert mask.size(-1) == 1 and mask[:, 1:].all()
    active = mask & previous(mask)
    pair = active & previous(active)
    n = pair.cumsum(1).double()
    u = (a - previous(a)) * active
    e = (a - previous(raw)) * active

    def energy(x):
        return ((x.square() + previous(x).square()) * pair).cumsum(1)

    Y = div(energy(u), 2 * n).sqrt()
    X = div(energy(e), 2 * n).sqrt()
    W = div(energy(e), energy(e) + energy(u - e))
    change = (raw - previous(raw)) * pair
    rho = inertia(change, pair).relu()
    z = change + rho * previous(change)
    surprise = e + inertia(e, active).relu() * previous(e)
    x = div(z, Y)
    rv = z.square().cumsum(1)
    remote = (z.abs().cumsum(1).square() - rv - 2 * (z * previous(z)).abs().cumsum(1)).relu()
    bv = torch.pi / 2 * div(n * remote, (n - 1) * (n - 2))
    share = div((rv - bv).relu(), rv) * (n > 2)
    power = div(n * z.square(), rv)
    i, j = torch.triu_indices(p, p, 1, device=a.device)
    q = (share[..., i] * share[..., j]).sqrt()
    R = (power[..., i] + power[..., j]) / 2
    w = div(2 * R, R + (1 - q))
    V = 48.0 + mask[:, :1].double() + ((n + 1) * (1 - q)).square() / (2 * p + 1)

    def term(i, j):
        return div((u[..., i] * previous(surprise)[..., j] * pair).cumsum(1), Y[..., i] * Y[..., j])

    moment = term(i, j) + term(j, i) + x[..., i] * x[..., j]
    use = X * Y > 0
    factor = (use[..., i] & use[..., j]) * (w / (2 * V)).sqrt()
    eye = torch.eye(p, dtype=a.dtype, device=a.device)
    B = x[..., j, None] * eye[i] + x[..., i, None] * eye[j]
    A = B * factor[..., None] * W.sqrt()[..., None, :]
    step = torch.linalg.solve(eye + A.mT @ A, A.mT @ (moment * factor)[..., None]).squeeze(-1)
    return (raw - Y * W.sqrt() * step).to(b.dtype)


def div(x, y):
    return torch.where(y > 0, x / y, 0.0)


def inertia(f, active):
    pair = active & previous(active)
    past = previous(f)
    den = ((f.square() + past.square()) * pair).cumsum(1)
    num = 2 * (f * past * pair).cumsum(1)
    return previous(div(num, den)).clamp(-1, 1)


def trace(f, rho):
    q = [f[:, 0]]
    for i in range(1, f.size(1)):
        q.append(f[:, i] + rho[:, i] * q[-1])
    return torch.stack(q, 1)


def scale(e, t, H):
    p = e.size(-1)
    i, j = torch.triu_indices(p, p, 1, device=e.device)
    n = (t - 1).clamp_min(0)
    A = e.square().cumsum(1)
    den = A[..., i] * A[..., j]
    R = div((e[..., i] * e[..., j]).cumsum(1).square(), den).clamp(0, 1)
    logbf = 0.5 * ((n - 1) * H.log1p() - n * torch.log1p(H * (1 - R)))
    m = 2 * (logbf * ((den > 0) & (n > 1))).sigmoid().mean(-1, keepdim=True)
    return m


def coupling(q, e, v, i, j, u):
    energy = v.square().cumsum(1)
    den = energy[..., i] * energy[..., j]
    R = div((v[..., i] * v[..., j]).cumsum(1).square(), den)
    D = (1 - R).clamp(0, 1) * (den > 0)

    def overlap(u, w):
        mag = (u * w).abs().cumsum(1)
        return div(mag.square(), u.square().cumsum(1) * w.square().cumsum(1)).clamp(0, 1)

    alignment = div((v * u).cumsum(1).relu(), (energy * u.square().cumsum(1)).sqrt()).clamp(0, 1)
    confidence = 1 - (1 - alignment[..., i]) * (1 - alignment[..., j])
    marg = q.square().cumsum(1) * e.square().cumsum(1)
    w = (q * e).abs().sqrt()
    mass = div(
        (w[..., i] * w[..., j]).cumsum(1).square(), (marg[..., i] * marg[..., j]).sqrt()
    ).clamp(0, 1)
    cross = (overlap(q[..., i], e[..., j]) + overlap(q[..., j], e[..., i])) / 2
    A = 1 - (R.clamp(0, 1) * confidence * (1 - cross)).mean(-1, keepdim=True)
    return D, 1 - D * (1 - mass), A


def calibrate(a, b, mask, *, memory=True):
    a, b = a.double(), b.double()
    p = b.size(-1)
    assert p > 1 and mask.size(-1) == 1 and mask[:, 1:].all()
    active = mask & previous(mask)
    t = active.cumsum(1).double()
    e = (a - previous(b)) * (active & previous(active))
    f = (b - a) * active
    rho = previous(div((f * previous(f)).cumsum(1).abs(), f.square().cumsum(1)))
    n = previous(t)
    q = trace(f, rho * n / (n + 2)) if memory else f
    v = previous(q)
    m = scale(e, t, 48.0 + mask[:, :1].double())
    x = div(t, q.square().cumsum(1)).sqrt()
    Y = div(e.square().cumsum(1), t).sqrt()
    y = div(torch.ones_like(Y), Y)
    G = (v[..., None] * v[..., None, :]).cumsum(1) * x[..., None] * x[..., None, :]
    S = (e[..., None] * v[..., None, :]).cumsum(1) * y[..., None] * x[..., None, :]
    eye = torch.eye(p, dtype=torch.double, device=a.device)
    i, j = torch.triu_indices(p, p, 1, device=a.device)
    pairs = eye[i, :, None] * eye[j, None, :]
    W = torch.cat(
        [eye[None] / sqrt(p), (pairs + pairs.mT) / sqrt(2.0), (pairs - pairs.mT) / sqrt(2.0)]
    )
    u = (a - previous(a)) * (active & previous(active))
    D, price, diag = coupling(q, e, previous(f), i, j, u)
    if not memory:
        D = torch.zeros_like(D)
        price = torch.ones_like(price)
        diag = torch.ones_like(diag)
    ones = torch.ones_like(D)
    root = torch.cat([torch.ones_like(t), ones, D.sqrt()], -1)
    cost = torch.cat([diag, price, ones], -1) * t.square()
    V = torch.where(t >= 2, (t + cost / (2 * m + 1)) / m, 1.0)
    if memory:
        # Keep each prior variance unchanged while replacing the diagonal input covariance.
        uinv = div(t, u.square().cumsum(1)).sqrt()
        path = (u[..., None] * u[..., None, :]).cumsum(1) * uinv[..., None] * uinv[..., None, :]
        off = path * (1 - eye)
        G = G + torch.where(t >= 2, p / m, 0.0)[..., None] * off
    P = torch.einsum("ntij,kdi,ldj->ntkl", G, W, W) * root[..., None, :] * root[
        ..., None
    ] + torch.diag_embed(p * V)
    if memory:
        J = (W - W.diagonal(dim1=-1, dim2=-2).sum(-1)[:, None, None] * eye) / (p - 1)
        rows = torch.einsum("ntj,kij->ntik", q * x, J) * root[..., None, :]
        P = P + p * (rows.mT @ rows)
    rhs = torch.einsum("ntij,kij->ntk", S, W) * root
    beta = torch.linalg.solve(P, rhs[..., None]) * root[..., None]
    N = (W.mT - W.diagonal(dim1=-1, dim2=-2).sum(-1)[:, None, None] * eye) / (p - 1)
    return b + Y * (torch.einsum("ntj,kij->ntik", q * x, N) @ beta).squeeze(-1)
