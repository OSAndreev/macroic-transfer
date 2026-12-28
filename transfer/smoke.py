"""Quick checks for baseline equivalence, disjoint splits and forecast causality."""

import ast
from pathlib import Path

import numpy as np
import torch
from engine import baseline
from engine.policy import observations, predict, subset
from engine.short import direct
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def check_baseline():
    def find(path):
        tree = ast.parse(path.read_text())
        return next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_in_context_ridge"
        )

    upstream = ROOT.parent / "lib/evaluation.py"
    assert ast.dump(find(upstream)) == ast.dump(find(ROOT / "engine/baseline.py"))
    constants = {}
    for path in (upstream, ROOT.parent / "lib/models/transformer.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ("RIDGE_PENALTY", "RIDGE_MIN_PAIRS", "RIDGE_MOVE_FLOOR", "ORACLE_CLAMP"):
                    constants[name] = ast.literal_eval(node.value)
    assert len(constants) == 4 and all(getattr(baseline, k) == v for k, v in constants.items())
    print("Ridge and four constants match the upstream implementation.")


def check_prefix(g, fn):
    obs = observations(g)
    assert "target" not in obs and "fixed" not in obs and not obs["env"].any()
    y = fn(obs)
    # Forecast at index t can use observations through t and actions through t-1.
    for t in (3, 24):
        prefix = {k: v[:, : t + 1] if v.ndim > 1 else v for k, v in obs.items()}
        np.testing.assert_allclose(fn(prefix), y[:, :, : t + 1], rtol=1.0e-6, atol=1.0e-8)


def load(path):
    with np.load(ROOT / path) as z:
        return dict(z)


def main():
    check_baseline()
    v = load("inputs/test.npz")
    w = load("weights/t42.npz")
    assert set(v["env"]).isdisjoint(w["names"])
    for e in np.unique(v["env"]):
        g = subset(v, np.flatnonzero(v["env"] == e)[:3])
        check_prefix(g, lambda obs: predict(obs, w["theta"], w["W"]))
    print("T42: checked prefixes on eight held-out models.")
    ref = load("reference/original.npz")
    for f in np.unique(ref["fam"]):
        ck = load(f"weights/excluding_{f}.npz")
        assert set(ck["source"]) == set(ref["env"][ref["fam"] != f])
        params = [ck[k] for k in ("theta", "w", "s", "r", "W", "coef")]
        e = ref["env"][ref["fam"] == f][0]
        g = subset(load(f"inputs/other_paths/{e}.npz"), np.arange(3))
        check_prefix(g, lambda obs: direct(obs, params))
    print("T415: checked three disjoint family splits and a sample of prefixes for each.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
