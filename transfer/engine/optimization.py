"""Small minimax problems for the four response and 42 correction coefficients."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize

REG = 1 / 32


# t15_refine.py · refine
def refine(L, Q):
    try:
        return robust(L, Q)
    except (AssertionError, ArithmeticError):
        pass
    n = len(L)

    def state(p):
        G = np.einsum("t,tij->ij", p, Q) + REG * np.eye(42)
        beta = np.linalg.solve(G, -0.5 * (p @ L))
        v = L @ beta + beta @ Q @ beta
        return (beta, v, G)

    p = np.ones(n) / n
    scale = max(1e-10, abs(0.5 * (p @ L) @ state(p)[0]))

    def fun(p):
        w, v, _ = state(p)
        return (-0.5 * (p @ L) @ w / scale, -v / scale)

    res = minimize(
        fun,
        p,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * n,
        constraints=[dict(type="eq", fun=lambda p: p.sum() - 1, jac=lambda p: np.ones_like(p))],
        options=dict(maxiter=1200, ftol=1e-14),
    )
    p = res.x.clip(0, 1)
    p /= p.sum()
    for it in range(5000):
        w, v, G = state(p)
        gap = v.max() - p @ v
        if gap < 5e-11:
            break
        to = int(np.argmax(v))
        src = int(np.argmin(np.where(p > 0, v, np.inf)))
        assert src != to

        def step(z):
            q = p.copy()
            q[to] += z
            q[src] -= z
            return q

        def derivative(z):
            d = state(step(z))[1]
            return d[to] - d[src]

        end = p[src]
        z = end if derivative(end) >= 0 else brentq(derivative, 0.0, end, xtol=1e-16)
        p = step(z)
        p /= p.sum()
    w, v, G = state(p)
    gap = v.max() - p @ v
    assert np.linalg.norm(p @ L + 2 * G @ w) < 1e-09 and p.min() >= 0 and (abs(p.sum() - 1) < 1e-10)
    assert -1e-12 < gap < 1e-09, gap
    print("dual refinement", it, "gap", gap, flush=True)
    return w


# t06.py · robust
def robust(L, Q):
    try:
        w, p, _ = solve(L, Q, REG)
    except (ArithmeticError, AssertionError):
        from scipy.optimize import minimize

        n = len(L)

        def state(p):
            beta = np.linalg.solve(np.einsum("t,tij->ij", p, Q) + REG * np.eye(42), -0.5 * (p @ L))
            v = L @ beta + beta @ Q @ beta
            return (beta, p @ v + REG * (beta @ beta), v)

        p = np.ones(n) / n
        scale = max(1e-10, abs(state(p)[1]))

        def fun(p):
            _, val, grad = state(p)
            return (-val / scale, -grad / scale)

        res = minimize(
            fun,
            p,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * n,
            constraints=[dict(type="eq", fun=lambda p: p.sum() - 1, jac=lambda p: np.ones_like(p))],
            options=dict(maxiter=1200, ftol=1e-14),
        )
        p = res.x.clip(0, 1)
        p /= p.sum()
        w, _, v = state(p)
        print("independent solver", res.message, "gap", v.max() - p @ v, flush=True)
    v = L @ w + w @ Q @ w
    grad = p @ L + 2 * (np.einsum("t,tij->ij", p, Q) + REG * np.eye(42)) @ w
    assert np.linalg.norm(grad) < 1e-09 and p.min() >= 0 and (abs(p.sum() - 1) < 1e-10)
    assert v.max() - p @ v < 1e-09, v.max() - p @ v
    return w


# fog1887.py · solve
def solve(L, Q, reg):
    n, d = L.shape
    p = np.ones(n) / n

    def state(z):
        A = np.einsum("t,tij->ij", z, Q) + reg * np.eye(d)
        w = np.linalg.solve(A, -0.5 * (z @ L))
        return (0.5 * (z @ L) @ w, w, A)

    scale = max(abs(state(p)[0]), 1e-10)
    calls = 0
    for level in range(16):
        tau = scale * 0.1**level / n
        for step in range(55):
            calls += 1
            val, w, A = state(p)
            r = L @ w + w @ Q @ w
            gap = r.max() - p @ r
            if gap < 2e-12:
                break
            D = L + 2 * (Q @ w)
            T = np.linalg.solve(np.linalg.cholesky(A), D.T)
            H = 0.5 * T.T @ T
            R = H * p[:, None] * p[None, :] + tau * np.eye(n)
            u = p * (r - p @ r) + tau
            a, b = cho_solve(cho_factor(R), np.stack([u, p], 1)).T
            v = a - b * (p @ a / (p @ b))
            dp = p * v
            gain = u @ v
            if gain <= tau * 0.0001:
                break
            alpha = min(1.0, -0.995 / v.min()) if v.min() < 0 else 1.0
            for _ in range(60):
                z = p + alpha * dp
                z /= z.sum()
                if state(z)[0] - val + tau * np.log(z / p).sum() >= 0.01 * alpha * gain - 1e-18:
                    break
                alpha *= 0.5
            else:
                raise ArithmeticError("line search")
            p = z
        if gap < 2e-12:
            break
    lower, w, A = state(p)
    r = L @ w + w @ Q @ w
    upper = r.max() + reg * (w @ w)
    gap = upper - lower
    np.testing.assert_allclose(lower, p @ r + reg * (w @ w), atol=1e-13)
    assert (
        gap >= -1e-13
        and gap < 1e-10
        and (upper <= 1e-10)
        and (abs(p.sum() - 1) < 1e-12)
        and (min(p) >= 0)
    ), (gap, upper, calls)
    return (
        w,
        p,
        dict(lower=lower, upper=upper, gap=gap, reg=reg, norm=np.linalg.norm(w), calls=calls),
    )
