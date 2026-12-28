"""Replay the family-held-out, fixed-date experiment from compressed windows and fold weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from engine.policy import inputs, subset
from engine.short import crop, direct
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PANELS = ("original", "repeat12", "later", "other_paths")
DATES = np.array([19, 29, 39, 49])
LENGTHS = (3, 4, 8, 16, "full")
ARMS = ("local", "response", "backbone", "peers", "three", "four")


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def forecast(g, params):
    """All variants receive the same prefix; re-fit from scratch at every cropped date."""
    obs = inputs(g)
    n = len(obs["na"])
    pred = []
    for length in LENGTHS:
        blocks = []
        count = n if length == "full" else n * len(DATES)
        batch = 96 if length == "full" else 256
        for start in range(0, count, batch):
            ix = np.arange(start, min(start + batch, count))
            if length == "full":
                blocks.append(direct(subset(obs, ix), params)[:, :, DATES])
            else:
                window = crop(obs, ix // len(DATES), DATES[ix % len(DATES)], length)
                blocks.append(direct(window, params)[:, :, -1])
        pred.append(np.concatenate(blocks, axis=1).reshape(len(ARMS), n, len(DATES), -1))
    out = np.stack(pred)
    # Learned short-history corrections vanish on longer prefixes.
    for j in (3, 4, 5):
        np.testing.assert_array_equal(out[2:, 2], out[2:, j])
    return out


def bootstrap(groups, index, validation):
    """Resample trajectories, keeping all starts, dates and policies paired."""
    ys = []
    loss = []
    for g, p in groups:
        na = p.shape[-1]
        y = g["target"][:, DATES, :na].astype(float)
        repeat = g["prev"][:, DATES, :na].astype(float)
        n = len(y) // 8
        ys.append(y.reshape(8, n, len(DATES), na))
        loss.append(
            np.vstack(
                [
                    ((p - y) ** 2).reshape(len(LENGTHS) * len(ARMS), 8, n, len(DATES), na),
                    ((repeat - y) ** 2).reshape(1, 8, n, len(DATES), na),
                ]
            )
        )
    Y = np.concatenate(ys)
    V = np.concatenate(loss, axis=1)
    rng = np.random.default_rng([450019, index, int(validation)])
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=1024)])
    a = Y - Y[0, 0, 0]
    count = weights.sum(1, keepdims=True) * len(Y) * len(DATES)
    s = weights @ a.sum((0, 2))
    q = weights @ (a * a).sum((0, 2))
    den = ((q - s * s / count).clip(0) + 1e-12 * count) * na
    nmse = np.einsum("dn,rna,da->dr", weights, V.sum((1, 3)), 1 / den, optimize=True) + 1e-6
    return np.log(nmse[:, :-1] / nmse[:, [-1]]).reshape(len(weights), len(LENGTHS), len(ARMS))


def evaluate(task):
    panel, e, f, allowed, index, refit = task
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        ck = load(ROOT / ("generated" if refit else "weights") / f"excluding_{f}.npz")
        assert set(ck["source"]) == set(allowed) and e not in allowed
        params = [ck[k] for k in ("theta", "w", "s", "r", "W", "coef")]
        paths = sorted(
            (ROOT / "inputs" / panel).glob(("*_" if panel != "other_paths" else "") + e + ".npz")
        )
        assert len(paths) == (2 if panel in ("repeat12", "later") else 1), paths
        records = []
        for path in paths:
            g = load(path)
            assert set(g["env"]) == {e} and len(g["na"]) % 8 == 0
            na = int(g["na"][0])
            np.testing.assert_array_equal(g["prev"][:, 1:, :na], g["target"][:, :-1, :na])
            records.append((g, forecast(g, params)))
        logs = bootstrap(records, index, panel != "other_paths")
        print(panel, e, len(g["na"]) // 8, flush=True)
        return logs


def run(name, workers, refit):
    ref = load(ROOT / "reference" / f"{name}.npz")
    labels = ref["env"].tolist()
    assert len(set(labels)) == 27 and len(set(ref["fam"])) == 3
    np.testing.assert_array_equal(ref["dates"], DATES)
    np.testing.assert_array_equal(ref["lengths"], list(map(str, LENGTHS)))
    np.testing.assert_array_equal(ref["arms"], ARMS)
    jobs = [
        (name, e, f, ref["env"][ref["fam"] != f].tolist(), sorted(labels).index(e), refit)
        for e, f in zip(labels, ref["fam"])
    ]
    if workers == 1:
        logs = np.stack(list(map(evaluate, jobs)))
    else:
        with ProcessPoolExecutor(workers) as pool:
            logs = np.stack(list(pool.map(evaluate, jobs)))
    np.testing.assert_allclose(logs, ref["logs"], atol=2e-6, rtol=2e-6)
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **{**ref, "logs": logs})
    print("Max absolute log-score difference:", abs(logs - ref["logs"]).max())
    for arm in ["three", "backbone"]:
        gain = -100 * np.expm1((logs[:, :, :, ARMS.index(arm)] - logs[:, :, :, 0]).mean(0))
        print(
            arm, "reduction vs local (%)", dict(zip(LENGTHS, gain[0].round(5).tolist())), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=(*PANELS, "all"), default="other_paths")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--refit", action="store_true", help="Use generated weights from fit_folds.py"
    )
    args = parser.parse_args()
    for name in PANELS if args.panel == "all" else [args.panel]:
        run(name, args.workers, args.refit)
