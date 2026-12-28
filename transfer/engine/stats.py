"""Prefix statistics, causal normalization and shrinkage inputs. Only the active rule is retained."""

import math
from types import SimpleNamespace

import numpy as np
import torch

nodes, weights = np.polynomial.legendre.leggauss(24)
QUADRATURE = SimpleNamespace(
    k=torch.tensor((1 + nodes) / 2, dtype=torch.float64),
    lw=torch.tensor(np.log(weights / 2), dtype=torch.float64),
)
UNIT_LEVEL_FLOOR = 0.001
INDICES = {"last1": 10, "first1": 11, "last2": 12, "first2": 13}


# fog257.py · causal_stats
def fog257_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog233_causal_stats(x, a, valid, ok, j, memory)
    dx = valid & lag(valid)
    pair = ok & lag(ok) & lag(dx)
    _, unit = causal_features(x, valid, dx)
    D = lib_models_transformer__first_difference(x.double()) * dx
    Y = lib_models_transformer__first_difference(a[..., j : j + 1].double()) * pair
    w = fog257_features(D, Y, dx, pair, unit.double(), u.double())
    return (g, b, q, torch.cat([f, w.float().unsqueeze(-2).expand(*q.shape, 8)], -1), u)


# fog257.py · features
def fog257_features(D, Y, valid, pair, units, u):

    def terms(z, ok, v):
        prev = lag(z)
        edge = ok & lag(ok)
        return tuple(
            (
                _segment_sum(t * edge, ok) / v.square()
                for t in (prev.square() + z.square(), (prev - z).square(), (prev + z).square())
            )
        )

    ex, ax, _ = terms(D, valid, units)
    ey, ay, ry = terms(Y, pair, u)
    X = lag(D) / units
    Q = D / units
    s = (2 * (X * Q).sum(-1)).clamp_min(0) / (X.square() + Q.square()).sum(-1).clamp_min(1e-100)
    den = torch.cat([ex, ey], -1)
    normal = fog252_robust(torch.cat([ax, ay], -1), den)
    inputs = fog252_robust(ax, ex)
    reverse = fog252_robust(torch.cat([ax, ry], -1), den)
    return torch.cat([normal, inputs, reverse, -normal], -1) * s[..., None] * valid * pair


# fog177.py · precision
def fog177_precision(n, k):
    rho = 1 - k
    h = (n + 1) * k + 2 * rho
    v = torch.stack([t.expand_as(h) for t in (rho, k.square(), k * rho, -k * rho.square() / h)], -1)
    return v / (1 - k / 2)[..., None]


# fog177.py · systems
def fog177_systems(stats, n, units, coeff):
    mask = stats[..., 0, :, :].diagonal(dim1=-1, dim2=-2) > 1e-20
    mask[..., -1] = True
    mult = fog84_outer(mask / units.clamp_min(1e-30))
    c = (stats[..., 0, :, :] * mult)[..., :-1, :-1].diagonal(dim1=-1, dim2=-2).sum(
        -1
    ) / n.clamp_min(1)
    d = stats.size(-1)
    M = (coeff @ stats.flatten(-2)).unflatten(-1, (d, d)) * mult.unsqueeze(-3)
    A = M[..., :-1, :-1] + torch.where(c > 0, c, 1.0)[..., None, None, None] * torch.eye(
        d - 1, dtype=M.dtype
    )
    rhs = M[..., :-1, -1]
    mu = torch.linalg.solve(A, rhs[..., None]).squeeze(-1)
    J = M[..., -1, -1] - (mu * rhs).sum(-1)
    good = (c > 0) & (n >= 2)
    return (
        torch.where(good[..., None, None, None], A, 0.0),
        mu,
        torch.where(good[..., None], J, 0.0),
    )


# fog91.py · uncertainty
def fog91_uncertainty(g, z, n):
    c = g.double().diagonal(dim1=-2, dim2=-1).sum(-1) / n.clamp_min(1)
    eye = torch.eye(g.size(-1), dtype=torch.double)
    penalty = torch.where(c > 0, c, 1.0)
    direction = torch.linalg.solve(g.double() + penalty[..., None, None] * eye, z.double())
    ell = (direction * z).sum(-2).clamp_min(0)
    return torch.where(c[..., None] > 0, ell, 0.0)


# fog41.py · causal_stats
def fog41_causal_stats(x, a, valid, ok, j, memory):
    assert not memory
    g, b, q, f, u = fog22_stats(x, a, valid, ok, j, memory)
    dxok = valid & lag(valid)
    pair = ok & lag(ok) & lag(dxok)
    aligned = ok & lag(valid)
    past = a[..., j : j + 1].double()
    _, unit = causal_features(x, valid, dxok)
    delta = lib_models_transformer__first_difference(past) * pair
    fixed = torch.linalg.solve(g + 5.01 * torch.eye(g.size(-1)), b.unsqueeze(-1))
    forecast = (q * fixed.squeeze(-1)).sum(-1, keepdim=True).clamp(-10, 10) * u
    errors = delta - lag(forecast.double()) * pair
    f[..., 0] = fog41_deviation(lag(x), aligned) / unit.double()
    f[..., 1] = fog41_deviation(past, aligned) / u.double()
    f[..., 2] = fog41_speed(errors)
    f[..., 3] = fog41_speed(delta)
    f[..., 6] = (pair.cumsum(1) > 0) * aligned
    return (g, b, q, f, u)


# fog41.py · deviation
def fog41_deviation(z, mask):
    z = z.double()
    return (z - (z * mask).cumsum(1) / mask.cumsum(1).clamp_min(1)) * mask


# fog41.py · speed
def fog41_speed(e):
    return (-2 * (e * lag(e)).cumsum(1) / e.square().cumsum(1).clamp_min(1e-30)).clamp(0, 1)


# fog22.py · examples
def examples(data, memory):
    for name in sorted(set(data["env"])):
        ii = np.flatnonzero(data["env"] == name)
        na = int(data["na"][ii[0]])
        xx = data["x"][ii]
        used = np.flatnonzero((xx != 0).any((0, 1)))
        if not len(used):
            used = [0]
        for j in range(na):
            for idx in np.array_split(ii, max(1, len(ii) // 256)):
                inputs = tuple(
                    (
                        torch.from_numpy(t)
                        for t in (
                            data["x"][idx][..., used],
                            data["prev"][idx, :, :na],
                            data["valid"][idx],
                            data["mask"][idx, :, :1],
                        )
                    )
                )
                vals = causal_stats(*inputs, j, memory)
                yield (name, idx, j, tuple((t.flatten(0, 1) for t in vals)))


# fog22.py · lag
def lag(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)


# fog22.py · stats
def fog22_stats(x, a, valid, ok, j, memory):
    dxok = valid & lag(valid)
    daok = ok & lag(ok)
    _, su = causal_features(x, valid, dxok)
    _, au = causal_features(a, ok, daok)
    ds = lib_models_transformer__first_difference(x.double()) * dxok
    da = lib_models_transformer__first_difference(a.double()) * daok
    pair = daok & lag(dxok)
    q = ds
    units = su.double()
    types = torch.zeros(ds.size(-1), dtype=torch.long)
    if memory:
        q = torch.cat((ds, da[..., j : j + 1] if memory == "own" else da), -1)
        units = torch.cat(
            (units, au[..., j : j + 1].double() if memory == "own" else au.double()), -1
        )
        types = torch.cat(
            (
                types,
                torch.ones(1, dtype=torch.long)
                if memory == "own"
                else 1 + (torch.arange(a.size(-1)) != j).long(),
            )
        )
    past = lag(q) * pair
    y = da[..., j : j + 1] * pair
    g = (past.unsqueeze(-1) * past.unsqueeze(-2)).cumsum(1)
    diag = g.diagonal(dim1=-2, dim2=-1)
    active = diag > 1e-20
    b = (past * y).cumsum(1)
    v = y.square().cumsum(1)
    n = pair.cumsum(1).double()
    denom = diag.sqrt().clamp_min(1e-15)
    target = v.sqrt().clamp_min(1e-15)
    corr = (b / denom / target).clamp(-1, 1)
    ar = (past * lag(past)).cumsum(1) / diag.clamp_min(1e-30)
    ar_y = (y * lag(y)).cumsum(1) / v.clamp_min(1e-30)
    query = (q / units).clamp(-10, 10) * active
    scale = au[..., j : j + 1].double()
    gram = (
        g / units.unsqueeze(-1) / units.unsqueeze(-2) * active.unsqueeze(-1) * active.unsqueeze(-2)
    )
    cross = b / units / scale * active
    cc = g / denom.unsqueeze(-1) / denom.unsqueeze(-2)
    cc = cc * active.unsqueeze(-1) * active.unsqueeze(-2)
    red = (cc.square().sum(-1) - 1).clamp_min(0)
    beta = torch.linalg.solve(
        cc + 0.01 * torch.eye(q.size(-1)), (corr * active).unsqueeze(-1)
    ).squeeze(-1)
    fit = (corr * beta).sum(-1, keepdim=True).clamp(0, 1)
    k = active.sum(-1, keepdim=True)
    typed = types.expand_as(q)
    features = torch.stack(
        torch.broadcast_tensors(
            corr.abs(),
            (corr.abs() * n.sqrt()).clamp_max(6) / 3,
            ar,
            ar_y,
            (n + 1).log() / 3,
            k.log1p() / 2,
            red.log1p(),
            fit,
            -torch.log(1.001 - fit) / 4,
            query.abs().log1p(),
            (diag / units.square() / (n + 1)).sqrt(),
            (typed == 1).double(),
            (typed == 2).double(),
            beta.abs().log1p(),
            (corr * query * y / scale).clamp(-4, 4),
        ),
        -1,
    )
    return tuple((t.float() for t in (gram, cross, query, features, scale)))


# fog262.py · causal_stats
def causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog257_causal_stats(x, a, valid, ok, j, memory)
    dx = valid & lag(valid)
    pair = ok & lag(ok) & lag(dx)
    _, unit = causal_features(x, valid, dx)
    D = lag(lib_models_transformer__first_difference(x.double())) * pair
    Y = lib_models_transformer__first_difference(a[..., j : j + 1].double()) * pair
    z = torch.cat([f[..., 73], f[..., 0, 74:75]], -1).double()
    M = fog262_moments(torch.cat([D, Y], -1), pair, torch.cat([unit, u], -1).double(), z)
    active = torch.cat([g.diagonal(dim1=-1, dim2=-2) > 0, torch.ones_like(pair)], -1)
    M = M * fog84_outer(active.double()).unsqueeze(-3)
    block = M[..., :-1, :].transpose(-3, -2)
    extra = torch.nn.functional.pad(block, (0, max(0, 16 - q.size(-1)))).flatten(-2)
    return (g, b, q, torch.cat([f[..., :109], extra.float()], -1), u)


# fog262.py · moments
def fog262_moments(steps, pair, scale, z):
    n, M = fog84_prefix_stats(steps, pair)

    end = _segment_sum(steps * pair, pair) / scale
    start = z - end
    init = fog84_outer(start)
    diff = fog84_outer(z) - init
    sums = _segment_sum(end * scale, pair) / scale
    avg = start + sums / (n + 1)[..., None]
    before = (
        M[..., 1, :, :] / fog84_outer(scale)
        + (n + 1)[..., None, None] * fog84_outer(avg)
        - fog84_outer(z)
    )
    return torch.stack([before, diff, init], -3)


# fog233.py · causal_stats
def fog233_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog199_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    _, ux = causal_features(x, valid, valid & lag(valid))
    X = lag(lib_models_transformer__first_difference(x.double())) * pair
    y = lib_models_transformer__first_difference(a[..., j : j + 1].double()) * pair
    active = g.diagonal(dim1=-1, dim2=-2) > 0

    def secant(z, t):
        return [z / ux.double() * active, (t / u.double()).expand_as(q)]

    add = torch.stack([*secant(X, y), *secant(lag(X) * pair, lag(y) * pair)], -1)
    return (g, b, q, torch.cat([f[..., :97], add.float()], -1), u)


# fog199.py · causal_stats
def fog199_causal_stats(x, a, valid, ok, j, memory):
    base = fog150_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    _, ux = causal_features(x, valid, valid & lag(valid))
    steps = torch.cat(
        [
            lag(lib_models_transformer__first_difference(x.double())),
            lib_models_transformer__first_difference(a[..., j : j + 1].double()),
        ],
        -1,
    )
    n, mom = fog84_prefix_stats(steps, pair)
    k, prob, L = fog199_evidence(steps, pair, ux, n, mom)
    K = prob @ k * (n >= 2)
    rate = K * L.sigmoid()
    g, b, q, f, u = fog160_append(base, steps, pair, ux, rate[..., None])
    price = fog184_price_rates(n, k, lag(prob))[..., 1:2] * pair
    coeff = fog177_precision(n[..., None], price)
    units = torch.cat([ux, u], -1).double()
    A, mu, J = fog177_systems(mom, n, units, coeff)
    levels = (
        fog75_centered(steps, pair, steps.new_tensor([0.0, 1.0]).expand(*pair.shape[:-1], 2))
        / units[..., None]
    )
    extras = torch.cat(
        [
            levels[..., :-1, :],
            levels[..., -1:, :].expand(*q.shape, 2),
            (lag(torch.stack([K, L], -1)) * pair).unsqueeze(-2).expand(*q.shape, 2),
            (n + 1)[..., None, None].expand(*q.shape, 1),
        ],
        -1,
    )
    cols = torch.stack(
        [price.expand_as(q), mu[..., 0, :], J[..., 0, None].expand_as(q), torch.zeros_like(q)], -1
    )
    matrix = torch.nn.functional.pad(A[..., 0, :, :], (0, max(0, 16 - q.size(-1))))
    return (g, b, q, torch.cat([f, cols.float(), matrix.float(), extras.float()], -1), u)


# fog199.py · evidence
def fog199_evidence(steps, pair, ux, n, mom):
    unit = lag(ux).double()
    diag = mom[..., 0, :-1, :-1].diagonal(dim1=-1, dim2=-2)
    c = (diag / unit.square().clamp_min(1e-30)).sum(-1) / n.clamp_min(1)
    scale = unit * torch.where(c > 0, c / 5.01, 1.0).sqrt().unsqueeze(-1)
    v, lw = (QUADRATURE.k, QUADRATURE.lw)
    k = v.square()
    logw = (lw - v * math.log(2)).log_softmax(-1)
    z = fog84_evidence(n, mom, scale, torch.cat([v.new_zeros(1), k])) + logw
    ar = fog160_ar_ll(n, fog160_ar_stats(steps, pair), scale, torch.cat([v.new_zeros(1), k / 2]))
    L = z.logsumexp(-1) - (ar + logw).logsumexp(-1)
    return (k, z.softmax(-1), L)


# fog150.py · causal_stats
def fog150_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog144_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    _, ux = causal_features(x, valid, valid & lag(valid))
    X = lag(lib_models_transformer__first_difference(x.double()))
    y = lib_models_transformer__first_difference(a[..., j : j + 1].double())
    terms = fog150_evidence(X, y, pair, torch.cat([ux, u], -1).double())
    scores = torch.stack([z for arm in terms for z in arm[:2]], -1)
    return (g, b, q, torch.cat([f, scores.float().unsqueeze(-2).expand(*q.shape, 4)], -1), u)


# fog150.py · compare
def fog150_compare(M, left, n, h):
    G = M[..., :-1, :-1]
    denom = n.clamp_min(1)
    c = G.diagonal(dim1=-1, dim2=-2).sum(-1) / denom
    gain, _ = fog150_reduction(G, M[..., :-1, -1], c)
    S = M[..., -1, -1] - gain
    extra = -gain
    df = 0.0
    for block, length in [(left, h), (M - left, n - h)]:
        rel = length / denom
        z, m = fog150_reduction(block[..., :-1, :-1], block[..., :-1, -1], c * rel)
        extra = extra + z
        df = df + (1 - rel) * m
    H = torch.where((S > 0) & (n >= 2) & (c > 0), extra / S.clamp_min(1e-30), 0.0).clamp(0, 1)
    adj = ((n * H - df) / (n - df).clamp_min(1e-12)).clamp(0, 1)
    return (H, adj, df)


# fog150.py · evidence
def fog150_evidence(X, y, pair, units):
    v = torch.cat([X, y], -1) * pair
    outer = v.unsqueeze(-1) * v.unsqueeze(-2)
    raw = outer.cumsum(1)
    n = pair[..., 0].long().cumsum(1)
    h = n // 2
    t = torch.searchsorted(n.contiguous(), h.contiguous())
    first = raw.gather(1, t[..., None, None].expand_as(raw)) * (h > 0)[..., None, None]
    alt = (outer * (n % 2 == 0)[..., None, None]).cumsum(1)
    scale = units.unsqueeze(-1) * units.unsqueeze(-2)
    M = raw / scale
    active = raw.diagonal(dim1=-2, dim2=-1) > 1e-20
    active[..., -1] = True
    mask = active.unsqueeze(-1) & active.unsqueeze(-2)
    return [
        fog150_compare(M * mask, L / scale * mask, n.double(), h.double()) for L in (first, alt)
    ]


# fog150.py · reduction
def fog150_reduction(A, rhs, lam):
    p = A.size(-1)
    eye = torch.eye(p, dtype=A.dtype)
    sol = torch.linalg.solve(
        A + torch.where(lam > 0, lam, 1.0)[..., None, None] * eye,
        torch.cat([rhs[..., None], A], -1),
    )
    return ((rhs * sol[..., 0]).sum(-1), sol[..., 1:].diagonal(dim1=-1, dim2=-2).sum(-1))


# fog144.py · causal_stats
def fog144_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog142_causal_stats(x, a, valid, ok, j, memory)
    n = (3 * f[..., 0, 4]).expm1().round()
    ell = fog91_uncertainty(g, f[..., 57:58], n)
    trust = (1 - 2 * f[..., 0, 59:60].double() * ell).clamp(0, 1)
    return (g, b, q, torch.cat([f, trust.float().unsqueeze(-2).expand(*q.shape, 1)], -1), u)


# fog142.py · causal_stats
def fog142_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog124_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    y = lib_models_transformer__first_difference(a[..., j : j + 1].double()) * pair
    n = pair.cumsum(1).double().clamp_min(1)
    c = g.double().diagonal(dim1=-1, dim2=-2).sum(-1, keepdim=True) / n
    p = torch.where(c > 0, c, 1.0)
    mu = torch.linalg.solve(
        g.double() + p.unsqueeze(-1) * torch.eye(g.size(-1)), b.double().unsqueeze(-1)
    ).squeeze(-1)
    energy = y.square().cumsum(1) / u.double().square().clamp_min(1e-30)
    s2 = (energy - (b.double() * mu).sum(-1, keepdim=True)) / n
    assert (s2 >= -1e-05 * energy).all()
    inv = torch.where(s2 > 0, s2.clamp_min(1e-30).reciprocal(), 0.0)
    info = torch.stack([mu.float(), inv.float().expand_as(b)], -1)
    return (g, b, q, torch.cat([f, info], -1), u)


# fog124.py · causal_stats
def fog124_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog77_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    _, ux = causal_features(x, valid, valid & lag(valid))
    steps = torch.cat(
        [
            lag(lib_models_transformer__first_difference(x.double())),
            lib_models_transformer__first_difference(a[..., j : j + 1].double()),
        ],
        -1,
    )
    n, stats = fog84_prefix_stats(steps, pair)
    unit = lag(ux).double()
    diag = stats[..., 0, :-1, :-1].diagonal(dim1=-1, dim2=-2)
    c = (diag / unit.square().clamp_min(1e-30)).sum(-1) / n.clamp_min(1)
    scale = unit * torch.where(c > 0, c / 5.01, 1.0).sqrt().unsqueeze(-1)
    v = QUADRATURE.k
    ll = fog84_evidence(n, stats, scale, torch.cat([v.new_zeros(1), v.square()]))
    r = lag(fog124_posterior(ll, n, v, QUADRATURE.lw)) * pair
    levels = fog75_centered(steps, pair, r) / torch.cat([ux, u], -1).double().unsqueeze(-1)
    z = levels[..., :-1, :].float()
    dev = levels[..., -1:, :].float().expand_as(z)
    ell = fog91_uncertainty(g, z, (3 * f[..., 0, 4]).expm1().round())
    rr = r.float().double()
    speed = (rr / (1 + 2 * rr * ell)).float().unsqueeze(-2).expand_as(z)
    prefix = f.new_zeros((*q.shape, 11))
    return (g, b, q, torch.cat([f, prefix, torch.stack([z, dev, speed], -1).flatten(-2)], -1), u)


# fog124.py · divergence
def fog124_divergence(k, n):
    return -(n - 1) * torch.log1p(-k / 2) - torch.log1p((n - 1) * k / 2)


# fog124.py · measures
def fog124_measures(u, n):
    k = u.square()
    D = fog124_divergence(k, n)
    maxD = fog124_divergence(torch.ones_like(k), n)
    finite = (D / maxD).sqrt()
    grad = n * (n - 1) * k / ((2 - k) * (2 + (n - 1) * k))
    jf = u * grad / (D * maxD).sqrt()
    limit = (-torch.log1p(-k / 2) / math.log(2)).sqrt()
    jl = u / ((2 - k) * math.log(2) * limit)
    d = torch.stack(torch.broadcast_tensors(u, limit, finite), -2)
    jac = torch.stack(torch.broadcast_tensors(torch.ones_like(u), jl, jf), -2)
    return torch.cat([jac, jac * (2 * math.log(2)) * torch.exp(-math.log(2) * d)], -2)


# fog124.py · posterior
def fog124_posterior(ll, n, u, lw):
    logw = fog124_measures(u, n.clamp_min(2)[..., None]).log() + lw
    z = ll.unsqueeze(-2) + logw.log_softmax(-1)
    return z.softmax(-1) @ u.square() * z.logsumexp(-1).sigmoid() * (n >= 2)[..., None]


# fog77.py · causal_stats
def fog77_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog75_causal_stats(x, a, valid, ok, j, memory)
    rates = fog77_corrections(g, f[..., 26], f[..., 0], f[..., 0, 32].double()).float()
    return (g, b, q, torch.cat([f, rates.unsqueeze(-2).expand(*q.shape, 4)], -1), u)


# fog77.py · corrections
def fog77_corrections(g, weighted, ordinary, rate):
    z = torch.stack([weighted, ordinary], -1).double()
    a = g.double() + 5.01 * torch.eye(g.shape[-1], dtype=torch.double)
    w = torch.linalg.solve(a, z)
    post = (w * z).sum(-2)
    sample = (w * (g.double() @ w)).sum(-2)
    uncertainty = torch.cat([post, sample], -1).clamp_min(0)
    return rate[..., None] / (1 + 2 * rate[..., None] * uncertainty)


# fog75.py · causal_stats
def fog75_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog51_causal_stats(x, a, valid, ok, j, memory)
    stats = f[..., 0, 20:25]
    z = fog51_loglike(stats, QUADRATURE.k) + QUADRATURE.lw
    mean = z.softmax(-1) @ QUADRATURE.k * (stats[..., 0] >= 2)
    null = mean * z.logsumexp(-1).sigmoid()
    pair = ok & lag(ok) & lag(valid & lag(valid))
    _, ux = causal_features(x, valid, valid & lag(valid))
    steps = torch.cat(
        (
            lag(lib_models_transformer__first_difference(x.double())),
            lib_models_transformer__first_difference(a[..., j : j + 1].double()),
        ),
        -1,
    )
    rates = torch.stack([mean, null, torch.zeros_like(mean)], -1)
    level = fog75_centered(steps, pair, rates) / torch.cat([ux, u], -1).double().unsqueeze(-1)
    extra = torch.cat(
        [
            level[..., :-1, :],
            level[..., -1:, :].expand(*q.shape, 3),
            rates[..., :2].unsqueeze(-2).expand(*q.shape, 2),
        ],
        -1,
    ).float()
    return (g, b, q, torch.cat([f, extra], -1), u)


# fog75.py · centered
def fog75_centered(steps, pair, rates):
    delta = torch.zeros_like(steps[:, 0])
    total = torch.zeros_like(delta)
    n = torch.ones_like(pair[:, 0], dtype=steps.dtype)
    rows = []
    for i in range(steps.shape[1]):
        active = pair[:, i]
        n = 1 + n * active
        delta = (delta + steps[:, i]) * active
        total = (total + delta) * active
        rows.append((n * delta - total, delta, n))
    h, d, N = [torch.stack(t, 1).unsqueeze(-1) for t in zip(*rows)]
    r = rates.unsqueeze(-2)
    return (h * r + d * (1 - r)) / (N * r + 2 * (1 - r))


# fog51.py · causal_stats
def fog51_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog48_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    fixed = torch.linalg.solve(g + 5.01 * torch.eye(g.size(-1)), b.unsqueeze(-1))
    previous = lag(((q * fixed.squeeze(-1)).sum(-1, keepdim=True).clamp(-10, 10) * u).double())
    e = (lib_models_transformer__first_difference(a[..., j : j + 1].double()) - previous) * pair
    stats = fog51_moments(e, pair)
    prev = lag(stats) * pair
    extra = torch.cat((stats, prev), -1).float().unsqueeze(-2).expand(*f.shape[:-1], -1)
    return (g, b, q, torch.cat((f, extra), -1), u)


# fog51.py · loglike
def fog51_loglike(stats, k):
    n, cov, edge, shift, active = stats.unsqueeze(-1).unbind(-2)
    rho = 1 - k
    h = (n + 1) * k + 2 * rho
    det = h / (1 + rho)
    rss = rho + k * k * cov + k * rho * (edge - rho * shift / h)
    return -0.5 * (det.log() + n * rss.clamp_min(1e-20).log()) * active


# fog51.py · moments
def fog51_moments(errors, observed):
    e = errors.double()
    state = torch.zeros_like(e[:, 0]).expand(-1, 5)
    history = []
    for j in range(e.size(1)):
        n, sq, end, sums, ss = state.unbind(-1)
        inc = e[:, j, 0]
        end = end + inc
        state = (
            torch.stack((n + 1, sq + inc.square(), end, sums + end, ss + end.square()), -1)
            * observed[:, j]
        )
        history.append(state)
    n, sq, end, sums, ss = torch.stack(history, 1).unbind(-1)
    mean = sums / (n + 1)
    scale = torch.where(sq > 0, sq, 1.0)
    cov = (ss - mean * sums).clamp_min(0) / scale
    edge = (mean.square() + (end - mean).square()) / scale
    shift = (end - 2 * mean).square() / scale
    return torch.stack((n, cov, edge, shift, (sq > 0).double()), -1)


# fog48.py · causal_stats
def fog48_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog42_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    delta = lib_models_transformer__first_difference(a[..., j : j + 1].double()) * pair
    w = torch.linalg.solve(g + 5.01 * torch.eye(g.size(-1)), b.unsqueeze(-1))
    e = delta - lag(((q * w.squeeze(-1)).sum(-1, keepdim=True).clamp(-10, 10) * u).double()) * pair
    for i, r in zip(INDICES.values(), fog48_endpoints(e, pair), strict=True):
        f[..., i] = r
    return (g, b, q, f, u)


# fog48.py · endpoints
def fog48_endpoints(e, pair):
    n = pair.cumsum(1)
    pos = torch.arange(e.shape[1]).view(1, -1, 1).expand_as(n)
    after = torch.zeros_like(n).scatter_add(1, (n - 1).clamp_min(0), (pos + 1) * pair)
    r = fog42_signed(e)
    for k in (1, 2):
        ix = after.gather(1, (n - k - 1).clamp_min(0)) - 1
        yield (r.gather(1, ix.clamp_min(0)) * (n > k))
        yield fog42_signed(e * (n > k))


# fog42.py · causal_stats
def fog42_causal_stats(x, a, valid, ok, j, memory):
    g, b, q, f, u = fog41_causal_stats(x, a, valid, ok, j, memory)
    pair = ok & lag(ok) & lag(valid & lag(valid))
    delta = lib_models_transformer__first_difference(a[..., j : j + 1].double()) * pair
    fixed = torch.linalg.solve(g + 5.01 * torch.eye(g.size(-1)), b.unsqueeze(-1))
    forecast = (q * fixed.squeeze(-1)).sum(-1, keepdim=True).clamp(-10, 10) * u
    errors = delta - lag(forecast.double()) * pair
    f[..., 8] = fog42_signed(errors)
    f[..., 9] = fog42_signed(delta)
    return (g, b, q, f, u)


# fog42.py · signed
def fog42_signed(e):
    return -2 * (e * lag(e)).cumsum(1) / e.square().cumsum(1).clamp_min(1e-30)


# lib.models.transformer.py · _first_difference
def lib_models_transformer__first_difference(x: torch.Tensor) -> torch.Tensor:
    """x_t - x_{t-1} along the sequence dim ([batch, seq, ...]), 0 at the first step."""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)


# lib.models.transformer.py · _running_stats
def lib_models_transformer__running_stats(
    x: torch.Tensor, level_ok: torch.Tensor, delta_ok: torch.Tensor
):
    """Running mean and std of the level and RMS of the first differences over positions <= t.

    x: [batch, seq, dim]; level_ok / delta_ok: [batch, seq, 1] masks of observed values / differences.
    """
    dtype = torch.float32 if x.device.type == "mps" else torch.float64
    x = x.to(dtype)
    lv, dv = (level_ok.to(dtype), delta_ok.to(dtype))
    first = level_ok.long().argmax(dim=1, keepdim=True).expand(-1, 1, x.shape[-1])
    ref = torch.gather(x, 1, first)
    y = (x - ref) * lv
    count = torch.cumsum(lv, 1)
    mean_y = torch.cumsum(y, 1) / count.clamp(min=1)
    std = (torch.cumsum(y * y, 1) / count.clamp(min=1) - mean_y**2).clamp(min=0).sqrt()
    mean = torch.where(count > 0, ref + mean_y, 0.0)
    dx = lib_models_transformer__first_difference(x) * dv
    rms = (torch.cumsum(dx * dx, 1) / torch.cumsum(dv, 1).clamp(min=1)).sqrt()
    return (mean, std, rms, dx)


# lib.models.transformer.py · causal_features
def causal_features(
    x: torch.Tensor, level_ok: torch.Tensor, delta_ok: torch.Tensor, lagged: bool = False
):
    """Scale-free channels of each variable from positions <= t: the level's running z-score, the
    first difference over the running RMS of differences and, with `lagged`, the previous difference.

    Returns channels [batch, seq, dim, C] and the unit of change [batch, seq, dim].
    """
    mean, std, rms, dx = lib_models_transformer__running_stats(x, level_ok, delta_ok)
    eps = 1e-06 * mean.abs() + 1e-12
    channels = [
        torch.where(level_ok, (x.to(mean.dtype) - mean) / (std + eps), 0.0),
        dx / (rms + eps),
    ]
    if lagged:
        channels.append(torch.cat([torch.zeros_like(dx[:, :1]), dx[:, :-1]], 1) / (rms + eps))
    unit = rms + UNIT_LEVEL_FLOOR * mean.abs() + 1e-12
    return (torch.stack(channels, -1).clamp(-10.0, 10.0).float(), unit.float())


# fog84.py · evidence
def fog84_evidence(n, stats, unit, k):
    """Integrate slope and common scale in O(p³) per node. k[0] must be 0."""
    d = stats.size(-1)
    lam = 5.01
    scale = stats[..., 0, -1, -1]
    units = torch.cat([unit.double(), scale.sqrt().unsqueeze(-1)], -1)
    units = torch.where(units > 0, units, 1.0)
    stats = stats / fog84_outer(units).unsqueeze(-3)
    good = (n >= 2) & (scale > 0)
    ll = stats.new_zeros((*n.shape, k.numel() - 1))
    y = stats[good]
    counts = n[good]
    if not len(y):
        return ll
    rho = 1 - k
    factor = (1 + rho) / 2
    reg = torch.eye(d, dtype=stats.dtype) * lam
    reg[-1, -1] = 0.0
    results = []
    for block, length in zip(y.split(1024), counts.split(1024)):
        length = length[:, None]
        h = (length + 1) * k + 2 * rho
        weights = torch.stack(
            [v.expand_as(h) for v in (rho, k.square(), k * rho, -k * rho.square() / h)], -1
        )
        gram = (weights / factor[:, None] @ block.flatten(-2)).reshape(-1, len(k), d, d)
        diag = torch.linalg.cholesky(gram + reg).diagonal(dim1=-2, dim2=-1).log()
        logdet = (h / (1 + rho)).log() + length * factor.log()
        score = -0.5 * logdet - diag[..., :-1].sum(-1) - length * diag[..., -1]
        results.append(score[:, 1:] - score[:, :1])
    ll[good] = torch.cat(results)
    return ll


# fog84.py · outer
def fog84_outer(x):
    return x.unsqueeze(-1) * x.unsqueeze(-2)


# fog84.py · prefix_stats
def fog84_prefix_stats(steps, pair):
    """Sufficient cross-products for every contiguous prefix, including the first zero level."""
    end = torch.zeros_like(steps[:, 0])
    count = torch.zeros_like(end[:, :1])
    sums, sq, ss = (end, fog84_outer(end), fog84_outer(end))
    rows = []
    for i in range(steps.size(1)):
        mask = pair[:, i]
        count = (count + 1) * mask
        end = (end + steps[:, i]) * mask
        sums = (sums + end) * mask
        ss = (ss + fog84_outer(end)) * mask[..., None]
        sq = (sq + fog84_outer(steps[:, i])) * mask[..., None]
        rows.append((count, end, sums, ss, sq))
    n, end, sums, ss, sq = [torch.stack(t, 1) for t in zip(*rows)]
    mean = sums / (1 + n)
    cov = ss - (1 + n[..., None]) * fog84_outer(mean)
    edge = fog84_outer(mean) + fog84_outer(end - mean)
    shift = fog84_outer(end - 2 * mean)
    return (n.squeeze(-1), torch.stack([sq, cov, edge, shift], -3))


# fog160.py · append
def fog160_append(base, steps, pair, ux, rate):
    g, b, q, f, u = base
    r = lag(rate) * pair
    levels = fog75_centered(steps, pair, r) / torch.cat([ux, u], -1).double().unsqueeze(-1)
    z = levels[..., :-1, :].float()
    dev = levels[..., -1:, :].float().expand_as(z)
    ell = fog91_uncertainty(g, z, (3 * f[..., 0, 4]).expm1().round())
    rr = r.float().double()
    speed = (rr / (1 + 2 * rr * ell)).float()
    trust = (1 - 2 * speed.double() * ell).clamp(0, 1).float()
    data = torch.stack(
        [z, dev, speed.unsqueeze(-2).expand_as(z), trust.unsqueeze(-2).expand_as(z)], -1
    )
    return (g, b, q, torch.cat([f, data.flatten(-2)], -1), u)


# fog160.py · ar_ll
def fog160_ar_ll(n, stats, scale, phi):
    d = stats.size(-1)
    ss = stats[..., 0, -1, -1]
    units = torch.cat([scale, ss.sqrt()[..., None]], -1)
    norm = torch.where(units > 0, units, 1.0)
    good = (n >= 2) & (ss > 0)
    out = n.new_zeros((*n.shape, len(phi) - 1))
    if not good.any():
        return out
    packed = stats[good] / fog84_outer(norm[good])[:, None]
    p = phi[:, None]
    weights = torch.cat([torch.ones_like(p), -p, p.square()], -1) / (1 - p.square())
    reg = torch.eye(d, dtype=n.dtype) * 5.01
    reg[-1, -1] = 0.0
    scores = []
    for block, m in zip(packed.split(512), n[good].split(512)):
        Q = (weights @ block.flatten(-2)).reshape(len(m), len(phi), d, d)
        L = torch.linalg.cholesky(Q + reg).diagonal(dim1=-2, dim2=-1).log()
        logdet = (m[:, None] - 1) * torch.log1p(-phi.square())
        z = -0.5 * logdet - L[..., :-1].sum(-1) - m[:, None] * L[..., -1]
        scores.append(z[:, 1:] - z[:, :1])
    out[good] = torch.cat(scores)
    return out


# fog160.py · ar_stats
def fog160_ar_stats(steps, pair):
    prev = torch.zeros_like(steps[:, 0])
    S = C = E = first = fog84_outer(prev)
    rows = []
    for i in range(steps.size(1)):
        mask = pair[:, i]
        x = steps[:, i] * mask
        xx = fog84_outer(x)
        start = mask if i == 0 else mask & ~pair[:, i - 1]
        first = torch.where(start[..., None], xx, first)
        S = (S + xx) * mask[..., None]
        C = (C + prev.unsqueeze(-1) * x.unsqueeze(-2)) * mask[..., None]
        E = (S - first - xx) * mask[..., None]
        rows.append(torch.stack([S, C + C.mT, E], -3))
        prev = x
    return torch.stack(rows, 1)


# fog184.py · price_rates
def fog184_price_rates(n, k, prob):

    def mean(w):
        a = prob * w
        return a @ k / a.sum(-1).clamp_min(1e-30)

    finite = k.square() / (2 + (n[..., None] - 1) * k)
    return torch.stack([prob @ k, mean(k), mean(finite), mean(k.square()), mean(1 - k)], -1)


# experiments.investor_task.fog_equilibrium.py · _segment_sum
def _segment_sum(v, pair):
    """Prefix sum restarting at zero after each missing edge."""
    s = v.cumsum(1)
    t = torch.arange(v.size(1), device=v.device)[None, :, None]
    last_missing = (t * ~pair).cummax(1).values
    return s - s.gather(1, last_missing.expand_as(s))


# fog252.py · robust
def fog252_robust(A, E):
    A = A.flatten(2)
    E = E.flatten(2)
    s = E.sum(-1, keepdim=True)
    t = A.sum(-1, keepdim=True)
    remain = s - E
    num = t - A
    affected = (E > 0.999999 * s) & (E > 0)
    if affected.any():
        i, j, k = affected.nonzero(as_tuple=True)
        a = A[i, j].clone()
        e = E[i, j].clone()
        z = torch.arange(len(i))
        a[z, k] = 0.0
        e[z, k] = 0.0
        num[i, j, k] = a.sum(1)
        remain[i, j, k] = e.sum(1)
    worst = torch.where(remain > 0, num / remain.clamp_min(1e-100), 2.0).amax(-1)
    return fog250_bound(torch.maximum(worst, (t / s.clamp_min(1e-100)).squeeze(-1)))


# fog250.py · bound
def fog250_bound(b):
    cutoff = b.new_tensor([1 - math.cos(k * math.pi / 48) for k in (1, 2)])
    return (1 - b[..., None] / cutoff).clamp(0, 1)
