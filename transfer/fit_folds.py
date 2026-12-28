"""Fit the three excluded-family policies from archived training statistics and check deployment weights."""

from pathlib import Path

import numpy as np
from engine.optimization import refine, solve
from scipy.cluster.hierarchy import fcluster, linkage
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


# t105.py · optimize
def optimize(l, q, w, probs, reg=1 / 32, ray=False):
    B = w[:, None] / np.linalg.norm(w) if ray else np.eye(len(w))
    x = B.T @ w
    L = l @ B
    Q = B.T @ q @ B + np.eye(len(x)) * reg
    assert np.isclose(probs.sum(), 1.0) and probs.min() > 0.0

    def gain(x):
        return -(L @ x + x @ Q @ x)

    def loss(a):
        return -probs @ np.log(a)

    for it in range(80):
        a = gain(x)
        assert a.min() > 0.0
        p = probs / a
        z = L + 2 * Q @ x
        G = p @ z
        H = 2 * np.einsum("t,tij->ij", p, Q) + z.T @ ((p / a)[:, None] * z)
        step = np.linalg.solve(H, G)
        dec = G @ step
        if dec < 1.0e-16:
            break
        scale = 1.0
        while True:
            y = x - scale * step
            if gain(y).min() > 0.0 and loss(gain(y)) - loss(a) <= -0.1 * dec * scale + 1.0e-14:
                break
            scale *= 0.5
            assert scale > 1.0e-13
        x = y
    assert dec < 1.0e-13
    p /= p.sum()
    M = np.einsum("t,tij->ij", p, Q)
    y = np.linalg.solve(M, -0.5 * (p @ L))
    tol = np.linalg.norm(y - x) / (1.0e-10 + np.linalg.norm(x))
    assert tol < 1.0e-5, tol
    return (
        B @ x,
        p,
        dict(
            iterations=it,
            dec=dec,
            relerr=tol,
            min_gain=a.min(),
            utility=-loss(a),
            effective=1 / (p @ p),
            top=p.max(),
            condition=np.linalg.cond(M),
        ),
    )


# t350.py · ward
def ward(x):
    labels = fcluster(linkage(x, method="ward"), t=2, criterion="maxclust")
    assert set(labels) == {1, 2}
    return labels == 2


# t245.py · solve
def simplex(H):
    n = len(H)
    scale = np.diag(H).max()
    M = (H + H.T) * (0.5 / scale)
    p = np.eye(n)[np.argmin(np.diag(M))]
    active = p > 0.0
    for _ in range(500):
        r = np.zeros(n)
        c = np.linalg.solve(M[active][:, active], np.ones(active.sum()))
        r[active] = c / c.sum()
        if r.min() < -1.0e-12:
            ix = r < 0.0
            a = np.min(p[ix] / (p[ix] - r[ix]))
            p += a * (r - p)
            p[p < 1.0e-12] = 0.0
            p /= p.sum()
            active = p > 0.0
        else:
            p = r.clip(min=0.0)
            p /= p.sum()
            v = M @ p
            gap = p @ v - v.min()
            if gap < 1.0e-12:
                assert np.isfinite(p).all()
                return p
            active[v.argmin()] = True
    raise RuntimeError("active set failed")


# t272.py · worst
def worst(z):
    n = z.shape[-1]
    w = np.sort(z, axis=-1)[..., ::-1]
    return (2 * w[..., : n // 2].sum(-1) + (n % 2) * w[..., n // 2]) / n


# t272.py · solve
def size_factor(l, q):
    # The upper tail is smooth between crossings. Minimize each piece on its own interval.
    assert q.min() > 0.0
    n = len(l)
    i, j = np.triu_indices(n, 1)
    if worst(l) >= 0:
        return 0.0, 0.0
    den = q[j] - q[i]
    mask = den != 0
    pos = (l[i] - l[j])[mask] / den[mask]
    z = max(0.0, max(-l / (2 * q)))
    pts = np.unique(np.r_[0.0, pos[(pos > 0) & (pos < z)], z])
    mid = (pts[:-1] + pts[1:]) / 2
    idx = np.argsort(-(l + mid[:, None] * q), axis=1)
    c = np.clip(n / 2 - np.arange(n), 0, 1) * 2 / n
    opt = np.clip(-0.5 * (l[idx] @ c) / (q[idx] @ c), pts[:-1], pts[1:])
    v = np.r_[pts, opt]
    loss = worst(v[:, None] * (l + v[:, None] * q))
    j = loss.argmin()
    return v[j], loss[j]


# t411.py · solve
def balance_families(H, g):
    def inner(t):
        A = t * H[0] + (1 - t) * H[1]
        y = t * g[0] + (1 - t) * g[1]
        b = np.linalg.lstsq(A, -y, rcond=1.0e-12)[0]
        loss = (H @ b + 2 * g) @ b
        return loss[0] - loss[1], b, loss

    left, right = 0.0, 1.0
    if inner(0.0)[0] <= 0.0:
        t = 0.0
    elif inner(1.0)[0] >= 0.0:
        t = 1.0
    else:
        for _ in range(60):
            mid = (left + right) / 2
            if inner(mid)[0] > 0:
                left = mid
            else:
                right = mid
        t = (left + right) / 2
    _, b, loss = inner(t)
    gap = max(loss) - np.dot([t, 1 - t], loss)
    assert gap < 1.0e-9 and loss.max() < 1.0e-9
    return b, inner(0.5)[1], t, loss, gap


def harmonic_weights(z):
    """T361. Estimate gradient magnitudes from peers, then calibrate on omitted sources."""
    G = z["gradients"]
    n = len(G)
    X = G.reshape(n, -1)
    C = X @ X.T
    P = np.zeros((n + 1, n))
    for j in range(n + 1):
        sel = np.arange(n) != j
        v = G[sel, :, :18].reshape(sel.sum(), -1)
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        x = np.log(np.linalg.norm(v, axis=1))
        y = []
        for h in range(len(x)):
            keep = np.arange(len(x)) != h
            others = u[keep]
            labels = ward(others)

            def cost(mask):
                m = mask.sum()
                return m / (m + 1) * ((others[mask].mean(0) - u[h]) ** 2).sum()

            take = labels if cost(labels) < cost(~labels) else ~labels
            y.append(x[keep][take].mean())
        b = np.exp(np.array(y) - np.mean(y) + x.mean() - x)
        mass = simplex(C[sel][:, sel] * np.outer(b, b)) * b
        P[j, sel] = mass / mass.sum()
    directions = -(P @ X[:, :68]).reshape(n + 1, 2, -1)
    directions /= np.linalg.norm(directions, axis=(1, 2), keepdims=True)
    x = directions[:-1] * z["scale"]
    l = (z["harmonic_linear"] * x).sum((1, 2))
    q = np.einsum("ntij,nti,ntj->n", z["harmonic_quadratic"], x, x)
    return (directions[-1] * size_factor(l, q)[0] * z["scale"])[:, :18]


def fit(d, z, f):
    src = z["source"]
    keep = d["groups"] != f
    assert len(set(src)) == len(src) and set(src) == set(d["names"][keep])
    theta = solve(d["L"][keep], d["Q"][keep], 1 / 32)[0]
    w = refine(z["linear"], z["quadratic"])
    b = optimize(z["L"], z["Q"], w, np.full(len(src), 1 / len(src)), ray=True)[0]
    s = w @ b / (w @ w)
    r = np.sqrt(z["energy"].mean(0).sum() / z["amplitude"].mean())
    W = harmonic_weights(z)
    D = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]])
    H, v = [np.stack([a[z["labels"] == j].mean(0) for j in (0, 1)]) for a in (z["G"], z["h"])]
    coef = balance_families(D.T @ H @ D, v @ D)[0]
    return dict(theta=theta, w=w, s=s, r=r, W=W, coef=coef)


def main():
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    with np.load(ROOT / "reference/t37.npz") as d:
        for f in np.unique(d["groups"]):
            with np.load(ROOT / "reference" / f"train_without_{f}.npz") as raw:
                z = dict(raw)
            result = fit(d, z, f)
            name = f"excluding_{f}.npz"
            with np.load(ROOT / "weights" / name) as ck:
                np.testing.assert_array_equal(z["source"], ck["source"])
                for k, v in result.items():
                    expected = ck[k][:3] if k == "coef" else ck[k]
                    print(f, k, "max absolute difference", np.max(np.abs(v - expected)))
                    np.testing.assert_allclose(v, expected, rtol=1.0e-6, atol=1.0e-8)
                # The fourth coefficient belongs exclusively to the archived T437 contrast.
                result["coef"] = np.r_[result["coef"], ck["coef"][3]]
            np.savez_compressed(out / name, source=z["source"], **result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
