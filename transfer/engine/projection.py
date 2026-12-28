"""Bound the action change using only the prefix. Build the compact C++ kernel once per process."""

import ctypes
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .features import divide, lag


# fog1251.py · boxes
def boxes(x, a, m, method="precision"):
    X = x[..., (x != 0).any((0, 1))]
    n, T, P = a.shape
    out = np.full((n, T, P, 4), np.nan)
    if not X.shape[-1] or T < 4:
        return out

    def history(z, mask):
        dz = (z - lag(z)) * (mask & lag(mask))
        err = (fog1230_radius(z) + lag(fog1230_radius(z))) * (mask & lag(mask))

        def taps(v):
            d = [v]
            for i in range(3):
                d.append(lag(d[-1]))
            return np.stack(d[::-1], -1)

        level = taps(dz)
        rad = taps(err)
        scale = np.linalg.norm(level, axis=-1, keepdims=True)
        if method == "precision":
            scale = np.linalg.norm(rad, axis=-1, keepdims=True)
        if method == "level":
            scale = np.linalg.norm(taps(z * mask), axis=-1, keepdims=True)
        scale = np.where(scale > 0, scale, 1.0) if method != "shared" else np.ones_like(scale)
        v = level / scale
        rr = rad / scale
        count = mask.cumsum(1)

        def arr(w):
            return np.stack([w[..., :3], w[..., 1:]], -2)

        H = arr(v)
        use = (H != 0).any(-1) & (count[..., None] >= np.array([5, 4]))
        return (H * use[..., None], arr(rr) * use[..., None], use, v, rr, scale[..., 0])

    V, EV, ok, _, _, _ = history(X, np.ones_like(X, dtype=bool))
    A, EA, ac, steps, cell, unit = history(a, m)
    assert np.array_equal(m, np.broadcast_to(m[..., :1], a.shape))
    ea = fog1230_radius(a)
    for j in range(P):
        self_n = ac[:, :, j].sum(-1)
        vis_n = ok.sum((-1, -2))
        rows = (self_n > 0) & (vis_n > 0) & (self_n + vis_n >= 3)
        idx, t = np.nonzero(rows)
        if not len(idx):
            continue

        def combine(v, b):
            return np.concatenate([v[idx, t].reshape(len(idx), -1, 3), b[idx, t, j]], 1)

        table = combine(V, A)
        errors = combine(EV, EA)
        z = steps[idx, t, j, -2:]
        delta = cell[idx, t, j, -2:]
        e2 = (errors**2).sum((1, 2)) + (delta**2).sum(1)
        l, h = complete(table, z, e2)[:, :2].T
        y0 = a[idx, t, j]
        ey = ea[idx, t, j]
        scale = unit[idx, t, j]
        out[idx, t, j, 0] = (y0 - ey + l * scale).astype("f")
        out[idx, t, j, 1] = (y0 + ey + h * scale).astype("f")
    return out


# fog1230.py · radius
def fog1230_radius(x):
    z = x.astype("f")
    assert np.array_equal(x, z) and np.isfinite(z).all()
    return 0.5 * np.maximum(
        np.nextafter(z, np.float32(np.inf)).astype(float) - x,
        x - np.nextafter(z, np.float32(-np.inf)).astype(float),
    )


# fog1246.py · complete
def complete(table, z, e2, positive=False):
    cast = lambda x: np.ascontiguousarray(x, float)
    n, m, d = table.shape
    assert d == 3 and z.shape == (n, 2) and (e2.shape == (n,)) and (min(e2) > 0.0)
    ans = np.full((n, 6), np.nan)
    if kernel()(n, m, cast(table), cast(z), cast(e2), int(positive), ans) != 0:
        raise ValueError("Infeasible projection")
    return ans


# fog1246.py · kernel
@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td) / "set.dylib"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).complete
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        f = ctypes.c_int
        fn.argtypes = [f, f, arr, arr, arr, f, arr]
        fn.restype = f
        return fn


# fog1734.py · project
def project(p, a, Z):
    l, h = (Z[..., 0], Z[..., 1])
    ok = np.isfinite(l)
    q = np.where(ok & lag(ok), np.clip(p, l, h), p)
    q0, b0 = (lag(q), lag(p))
    vote = divide((q0 - b0) * (q0 - a + (b0 - a)), (q0 - a) ** 2 + (b0 - a) ** 2)
    return np.where(vote.cumsum(-2) <= 0, q, p)
