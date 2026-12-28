"""Re-estimate the 4 + 42 coefficients on 27 training economies (T30 → T37 → T41)."""

from pathlib import Path

import numpy as np
import torch
from engine.optimization import refine, solve
from engine.policy import moments, rows, subset, t30_previous
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FAMILIES = ("central_banks", "consumption_only", "rbc_households_with_labor")


def training_set():
    for family in FAMILIES:
        with np.load(ROOT / "inputs" / f"train_{family}.npz") as raw:
            data = dict(raw)
        for name in sorted(set(data["env"])):
            yield family, name, subset(data, data["env"] == name)


def feedback_terms(g):
    """Quadratic relative risk for the linearized response to the four feedback features."""
    na = int(g["na"][0])
    mask = g["mask"][:, :, :na]
    y = g["target"][:, :, :na].astype(float)
    scale = (np.array([v[m].var() for v, m in zip(y.T, mask.T)]) + 1.0e-12) * mask.sum((0, 1))
    L = np.zeros(4)
    Q = np.zeros((4, 4))
    for _, idx, j, _, _, ok, b, d, x in rows(g, True):
        u = ((ok & t30_previous(ok)).numpy() / scale[j]).ravel()
        X = (x * d.unsqueeze(-1) * 0.25).reshape(-1, 4).numpy()
        residual = (b.numpy() - y[idx, :, j]).ravel()
        L += 2 * (u * residual) @ X
        Q += (X.T * u) @ X
    assert Q[0, 0] > 0
    return L / Q[0, 0], Q / Q[0, 0]


def fit():
    names = []
    groups = []
    terms = []
    for f, e, g in training_set():
        names.append(e)
        groups.append(f)
        terms.append(feedback_terms(g))
    assert len(set(names)) == 27
    L, Q = map(np.stack, zip(*terms))
    theta = solve(L, Q, 1 / 32)[0]
    print("Response weights:", theta, flush=True)
    with np.load(ROOT / "reference/t37.npz") as z:
        np.testing.assert_array_equal(names, z["names"])
        np.testing.assert_array_equal(groups, z["groups"])
        for key, x in [("L", L), ("Q", Q)]:
            np.testing.assert_allclose(x, z[key], rtol=1.0e-4, atol=2.0e-6)
    terms = []
    for i, (_, e, g) in enumerate(training_set()):
        assert names[i] == e
        terms.append(moments(g, theta))
        print(f"{i + 1}/27 {e}", flush=True)
    L, Q = map(np.stack, zip(*terms))
    W = np.stack([refine(L[:, k], Q[:, k]) for k in (0, 1)])
    with np.load(ROOT / "reference/t41.npz") as z:
        for key, x in [("L", L), ("Q", Q)]:
            np.testing.assert_allclose(x, z[key], rtol=1.0e-4, atol=2.0e-6)
    folder = ROOT / "generated"
    folder.mkdir(exist_ok=True)
    np.savez(folder / "t42.npz", names=names, theta=theta, W=W)
    with np.load(ROOT / "weights/t42.npz") as z:
        for key, x in [("theta", theta), ("W", W)]:
            print(key, "max absolute deviation:", np.max(np.abs(x - z[key])))
            np.testing.assert_allclose(x, z[key], rtol=1.0e-4, atol=2.0e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        fit()
