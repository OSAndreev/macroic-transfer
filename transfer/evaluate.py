"""Replay all 1,600 held-out trajectories and 4,000 paired resamples (T42)."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from engine.baseline import _in_context_ridge
from engine.policy import observations, predict, subset
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
ARMS = ("rich", "r42", "adaptive0", "zero", "fixed", "oracle", "repeat")
SEED = 2026121942


def baseline(v):
    """The repository implementation uses only earlier actions. Test that the last label is irrelevant."""
    batches = []
    for i in range(0, len(v["x"]), 96):
        x, a, y, m = [torch.from_numpy(v[k][i : i + 96]) for k in ("x", "prev", "target", "mask")]
        p = _in_context_ridge(x, a, y, m[..., 0])
        revealed = torch.cat([a[:, 1:], torch.full_like(a[:, :1], 123.0)], dim=1)
        torch.testing.assert_close(
            p, _in_context_ridge(x, a, revealed, m[..., 0]), rtol=0.0, atol=0.0
        )
        batches.append(p.numpy())
    return np.concatenate(batches)


def score(y, a, m, p, rng):
    # The eight windows for one trajectory must share a single draw.
    n = len(y) // 8
    na = y.shape[-1]
    t = y - y[0, 0]
    u = np.stack([m, m * t, m * t * t, m * (y - a) ** 2], -1).reshape(8, n, 50, na, 4).sum((0, 2))
    v = (((p - y) ** 2 * m).reshape(len(p), 8, n, 50, na)).sum((1, 3))
    np.testing.assert_allclose(v[-1], u[..., 3], rtol=1.0e-10, atol=1.0e-12)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=4000)])

    def avg(a):
        return (w @ a.reshape(n, -1)).reshape(len(w), *a.shape[1:])

    count, s, q, _ = avg(u).transpose(2, 0, 1)
    scale = (q - s * s / count).clip(0) + 1.0e-12 * count
    err = (avg(v.transpose(1, 2, 0)) / scale[..., None]).mean(1)
    ratio = (err + 1.0e-6) / (err[:, [-1]] + 1.0e-6)
    return err[0], ratio[0], np.log(ratio)


def records(name):
    with open(ROOT / "results" / name) as f:
        return list(csv.DictReader(f))


def write(name, rows):
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    with open(out / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(refit):
    with np.load(ROOT / "inputs/test.npz") as z:
        v = dict(z)
    with np.load(ROOT / ("generated" if refit else "weights") / "t42.npz") as w:
        weights = dict(w)
    envs = sorted(set(v["env"]))
    assert len(envs) == 8 and len(v["env"]) == 8 * 1600
    assert len(set(weights["names"])) == 27 and set(envs).isdisjoint(weights["names"])
    for part in np.split(v["env"], 8):
        np.testing.assert_array_equal(part, np.split(v["env"], 8)[0])
    ridge = baseline(v)
    ref = {(r["env"], r["method"]): r for r in records("economies.csv")}
    rng = np.random.default_rng(SEED)
    scores = []
    draws = []
    for e in envs:
        ix = v["env"] == e
        g = subset(v, ix)
        na = int(g["na"][0])
        m = g["mask"][:, :, :na]
        y = g["target"][:, :, :na].astype(float)
        a = g["prev"][:, :, :na].astype(float)
        np.testing.assert_array_equal(a[:, 1:], y[:, :-1])
        # Do not expose targets, names or cached control forecasts to the predictor.
        proposed = predict(observations(g), weights["theta"], weights["W"])
        forecasts = np.concatenate(
            [proposed, np.stack([g["fixed"][:, :, :na], ridge[ix, :, :na], a])]
        )
        err, ratio, z = score(y, a, m, forecasts, rng)
        draws.append(z)
        for k, r in enumerate(ARMS):
            scores.append(
                dict(env=e, episodes=len(y) // 8, actions=na, method=r, nmse=err[k], ratio=ratio[k])
            )
            for name in ("nmse", "ratio"):
                np.testing.assert_allclose(
                    scores[-1][name], float(ref[e, r][name]), rtol=1.0e-5, atol=1.0e-10
                )
        print(f"{e:38s} reduction vs Ridge: {100 * (1 - ratio[0] / ratio[-2]):.4f}%", flush=True)
    write("economies.csv", scores)
    intervals = []
    for r in records("intervals.csv"):
        e, b = r["env"], r["control"]
        v = draws[envs.index(e)]
        d = v[:, 0] - v[:, ARMS.index(b)]
        change, lo, hi = 100 * np.expm1(np.r_[d[0], np.quantile(d[1:], [0.025, 0.975])])
        intervals.append(dict(env=e, control=b, pct=change, lo=lo, hi=hi))
        np.testing.assert_allclose(
            [change, lo, hi], [float(r[k]) for k in ("pct", "lo", "hi")], atol=2.0e-4, rtol=1.0e-5
        )
    assert len(intervals) == 48
    write("intervals.csv", intervals)
    z = np.stack(draws, axis=1).mean(1)
    pairs = []
    for r in records("pairs.csv"):
        a, b = r["a"], r["b"]
        d = z[:, ARMS.index(a)] - z[:, ARMS.index(b)]
        change, lo, hi = 100 * np.expm1(np.r_[d[0], np.quantile(d[1:], [0.025, 0.975])])
        pairs.append(dict(a=a, b=b, pct=change, lo=lo, hi=hi))
        np.testing.assert_allclose(
            [change, lo, hi], [float(r[k]) for k in ("pct", "lo", "hi")], atol=2.0e-4, rtol=1.0e-5
        )
        if (a, b) in [("rich", "oracle"), ("zero", "oracle"), ("rich", "zero")]:
            print(f"{a} vs {b}: {-change:.6f}% reduction, 95% CI [{-hi:.6f}, {-lo:.6f}]")
    write("pairs.csv", pairs)
    assert len(pairs) == 11 and len(scores) == 56
    print(
        "All 56 scores, 48 individual and 11 aggregate intervals match the reference within tolerance."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Use generated/t42.npz from fit.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.refit)
