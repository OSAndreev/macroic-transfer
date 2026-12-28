"""Verify the individual, pooled and simultaneous results of T460 and T461."""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PANELS = ("original", "repeat12", "later", "other_paths")
LENGTHS = ("3", "4", "8", "16", "full")


def read(name):
    with (ROOT / "results" / name).open() as fp:
        return list(csv.DictReader(fp))


def effects(q):
    """Log error of control minus log error of method. Positive is an improvement."""
    local, response, base, peers, three, four = np.moveaxis(q, -1, 0)
    full = local[..., [-1]] - three[..., [-1]]
    return {
        "three_local": local - three,
        "three_vs_full_gain": local - three - full,
        "three_peers": peers - three,
        "four_three": three - four,
        "backbone_local": local - base,
        "response_local": local - response,
        "peers_backbone": base - peers,
        "local_over_full": local - local[..., [-1]],
        "three_vs_local_full": local[..., [-1]] - three,
        "three_vs_local_4": local[..., [1]] - three,
    }


def check(r, keys, values):
    expected = [float(r[k]) for k in keys]
    np.testing.assert_allclose(values, expected, rtol=1.0e-6, atol=2.0e-5, err_msg=str(r))


def summarize(panel, folder):
    with np.load(ROOT / folder / f"{panel}.npz") as raw:
        env, fam, x = raw["env"], raw["fam"], raw["logs"]
        np.testing.assert_array_equal(raw["lengths"], LENGTHS)
        np.testing.assert_array_equal(
            raw["arms"], ("local", "response", "backbone", "peers", "three", "four")
        )
        assert x.shape == (27, 1025, 5, 6)
    table = effects(x)
    tag = "461" if panel == "other_paths" else "460"
    individuals = [r for r in read(tag + "individual.csv") if r["panel"] == panel]
    assert len(individuals) == 270
    for r in individuals:
        i = env.tolist().index(r["env"])
        assert fam[i] == r["family"]
        check(r, LENGTHS, 100 * table[r["contrast"]][i, 0])
    rows = [r for r in read(tag + "summary.csv") if r["panel"] == panel]
    assert len(rows) == 200
    print(panel, "   length    reduction       95% CI          improved")
    for r in rows:
        mask = fam == r["scope"] if r["scope"] != "all" else np.ones(len(fam), bool)
        v = table[r["contrast"]][mask, :, LENGTHS.index(r["length"])]
        a = v.mean(0)
        lo, hi = np.percentile(a[1:], [2.5, 97.5])
        pct = -100 * np.expm1(-a[0])
        better = (v[:, 0] > 1.0e-6).sum()
        check(
            r,
            ("log100", "pct", "lo", "hi", "wins", "better", "worse"),
            [
                100 * a[0],
                pct,
                100 * lo,
                100 * hi,
                (a[1:] > 0).sum(),
                better,
                (v[:, 0] < -1.0e-6).sum(),
            ],
        )
        if r["scope"] == "all" and r["contrast"] == "three_local":
            low, high = -100 * np.expm1(-np.array([lo, hi]))
            print(f"{r['length']:>19} {pct:10.4f}%   [{low:7.4f}, {high:7.4f}]%    {better}/27")
    return env, fam, x


def simultaneous(data, fam):
    """Take the weakest result across panels for every paired draw, including draw 0."""
    rows = read("combined.csv")
    assert len(rows) == 192
    for r in rows:
        mask = fam == r["scope"] if r["scope"] != "all" else np.ones(len(fam), bool)
        x = data[:, mask]
        j = LENGTHS.index(r["length"])
        local = x[..., 0]
        model = x[..., 4]
        gain = local - model

        def pool(v):
            if r["stat"] == "mean":
                return v.mean(1)
            assert r["stat"] == "omit"
            return (v.sum(1) - v.max(1)) / (v.shape[1] - 1)

        win = pool(gain[..., j])
        extra = pool(gain[..., j] - gain[..., -1])
        values = dict(
            win=win,
            extra=extra,
            both=np.minimum(win, extra),
            peers=pool(x[..., j, 3] - model[..., j]),
            local_full=pool(local[..., -1] - model[..., j]),
            local_4=pool(local[..., 1] - model[..., j]),
        )
        worst = values[r["test"]].min(0)
        wins = (worst[1:] > 0).sum()
        check(
            r,
            ("wins", "point", "lo", "median", "hi"),
            [wins, 100 * worst[0], *100 * np.percentile(worst[1:], [2.5, 50, 97.5])],
        )
        if (r["scope"], r["length"], r["stat"]) == ("all", "3", "mean") and r["test"] in (
            "both",
            "local_4",
        ):
            print("Simultaneous", r["test"], f"{wins}/1024")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generated",
        action="store_true",
        help="Use history.py output instead of the archived draws.",
    )
    args = parser.parse_args()
    panels = [summarize(p, "generated" if args.generated else "reference") for p in PANELS]
    for e, f, _ in panels[1:]:
        np.testing.assert_array_equal(e, panels[0][0])
        np.testing.assert_array_equal(f, panels[0][1])
    simultaneous(np.stack([x for _, _, x in panels]), panels[0][1])
    print("Verified 1,080 individual rows, 800 pooled rows and 192 simultaneous comparisons.")
