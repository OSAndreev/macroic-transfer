"""Python 3.9+. Recalculate point estimates from saved per-economy scores."""

import csv
import json
import math
import statistics as st
from pathlib import Path

d = Path(__file__).resolve().parent


def read(n):
    with (d / n).open() as f:
        return list(csv.DictReader(f))


a = read("economies.csv")
E = sorted(set(r["env"] for r in a))
assert len(E) == 8


def gm(v):
    return st.geometric_mean(v)


m = {
    k: {r["env"]: float(r["nmse"]) + 1e-6 for r in a if r["method"] == k}
    for k in set(r["method"] for r in a)
}
g = {k: gm(v[e] / m["repeat"][e] for e in E) for k, v in m.items()}
print("Эксперимент 1 · 8 тестовых моделей · ошибка G, меньше лучше")
for k, label in [
    ("repeat", "Повтор"),
    ("oracle", "Ridge"),
    ("fixed", "FixedPrior"),
    ("zero", "T42 без общих весов"),
    ("rich", "T42 с общими весами"),
]:
    print(f"{label:<33} {g[k]:.6f}")
for k, prefix in [("base", "base"), ("vt", "vt")]:
    scores = []
    for f in sorted(d.glob(prefix + "*.csv")):
        rows = read(f.name)
        assert sorted(x["env"] for x in rows) == E
        for x in rows:
            for t, n in [("oracle", "oracle_nmse"), ("repeat", "persistence_nmse")]:
                assert abs(m[t][x["env"]] - 1e-6 - float(x[n])) < 1e-6
        scores.append(gm(float(x["ratio"]) for x in rows))
    assert len(scores) == 5
    label = "Трансформер и две Ridge" if k == "base" else "Трансформер по переменным"
    print(f"{label:<33} {st.mean(scores):.6f}")
    assert round(st.mean(scores), 6) == {"base": 0.829527, "vt": 0.698981}[k]
for r in read("pairs.csv"):
    i, j = r["a"], r["b"]
    gain = 100 * (1 - g[i] / g[j])
    assert abs(gain + float(r["pct"])) < 1e-7
    if i == "rich" and j in ("oracle", "zero"):
        print(
            "Снижение ошибки T42 относительно",
            "Ridge" if j == "oracle" else "локальной версии",
            f"{gain:.6f}%",
        )
names = [
    "Aguiar–Gopinath",
    "García-Cicco",
    "Jermann–Quadrini",
    "Kiyotaki–Moore",
    "OLG",
    "RBC с госрасходами",
    "SGU 2003",
    "SGU 2004",
]
bars = sorted(
    [(n, 1 - m["rich"][e] / m["oracle"][e]) for n, e in zip(names, E)], key=lambda x: -x[1]
)
assert min(x[1] for x in bars) > 0
for name, reduction in bars:
    print(f"  {name:<31} {reduction:8.2%}")


def pct(x):
    return -100 * math.expm1(-float(x) / 100)


summary = {}
for nr, panel in [(460, "original"), (461, "other_paths")]:
    rows = [
        r
        for r in read(str(nr) + "individual.csv")
        if r["panel"] == panel and r["contrast"] == "three_local"
    ]
    assert len(rows) == len(set(r["env"] for r in rows)) == 27
    for r in read(str(nr) + "summary.csv"):
        if r["panel"] != panel or r["contrast"] != "three_local":
            continue
        family = r["scope"]
        L = r["length"]
        vals = [float(x[L]) for x in rows if family in ("all", x["family"])]
        q = pct(st.mean(vals))
        assert abs(q - float(r["pct"])) < 1e-8
        assert sum(x > 1e-4 for x in vals) == int(r["better"])
        if family == "all" or L == "3":
            summary[f"{nr}-{family}-{L}"] = [q, pct(r["lo"]), pct(r["hi"]), int(r["better"])]
print("\nЭксперимент 2 · 27 моделей · выигрыш за счёт переноса")
print("Действия     1 430 траекторий   8 940 траекторий   Победы при повторе")
for length in ("3", "4", "8", "16", "full"):
    a = summary["460-all-" + length]
    b = summary["461-all-" + length]
    print(f"{length:<8} {a[0]:15.4f}% {b[0]:17.4f}% {b[3]:13}/27")
(d / "checked.json").write_text(
    json.dumps(dict(bars=bars, history=summary), ensure_ascii=False, indent=2)
)


def select(fn, **kw):
    return next(r for r in read(fn) if all(r[k] == v for k, v in kw.items()))


assert (
    int(select("combined.csv", scope="all", length="3", stat="mean", test="local_4")["wins"]) == 739
)
assert (
    int(select("combined.csv", scope="all", length="3", stat="mean", test="both")["wins"]) == 1024
)
for tag, z in [("mlp_local", 0.086), ("gru_local", 0.158)]:
    assert round(float(select("T02.csv", band="score", a=tag, b="strong")["pct"]), 3) == z


# Recompute the three-action ablation in the second poster panel.
def verify_three():
    saved = read("461summary.csv")
    detail = read("461individual.csv")

    def key(r, arm):
        return r["panel"] == "other_paths" and r["contrast"] == arm

    def estimate(arm):
        rows = [r for r in detail if key(r, arm)]
        assert len(rows) == len(set(r["env"] for r in rows)) == 27
        q = pct(st.mean(float(r["3"]) for r in rows))
        (row,) = [r for r in saved if key(r, arm) and r["scope"] == "all" and r["length"] == "3"]
        assert math.isclose(q, float(row["pct"]), abs_tol=1.0e-9)
        return q

    a, b = estimate("three_local"), estimate("backbone_local")
    assert round(a, 2) == 1.23 and round(b, 2) == -0.08
    print(f"Три действия, без специальных поправок для короткой истории: {b:.4f}%")


verify_three()
print("OK")
