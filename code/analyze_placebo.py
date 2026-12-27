"""Exploratory: (1) the same search with five mutations labelled as if a model had proposed them; (2) variance-adaptive interval for the attribution.
The constant of the interval comes from the pilot, not from the data that it is applied to."""
import json, math
from multiprocessing import Pool
import numpy as np
import evo

HS = ("TFIM", "MFIM", "XXZ"); M = ["qwen3:8b", "deepseek-r1:8b", "gpt-oss:20b"]; ND = 20
def one(a): return evo.run(a[0], a[1], "placebo")
def series(runs): return np.array([g.get("wins_llm", 0) / 5 - g["wins_mutation"] / g["n_mutation"] for r in runs for g in r["generations"]])
psi = lambda l: -math.log(1 - l) - l


def adaptive(X, lam, eta=0.05):
    """Interval for the average conditional mean of X in [-1,1]: self-normalised martingale bound with predictable centring."""
    Z = (X + 1) / 2; c = np.r_[0.5, (0.5 + np.cumsum(Z)[:-1]) / np.arange(2, len(Z) + 1)]; V = ((Z - c) ** 2).sum(); h = 2 * (math.log(2 / eta) + psi(lam) * V) / (lam * len(Z)); return float(X.mean()), float(h), float(V)


if __name__ == "__main__":
    with Pool(2) as p: P = p.map(one, [(h, s) for s in range(ND) for h in HS], chunksize=1)
    json.dump(P, open("../results/placebo.json", "w")); L = [json.loads(l) for l in open("../results/llm_runs.jsonl")]; PI = [json.loads(l) for l in open("../results/pilot_runs.jsonl")]
    v = np.mean([adaptive(series([r for r in PI if r["arm"] == m]), .5)[2] / (6 * 8) for m in M]); G = 60 * 19
    g = np.linspace(.01, .99, 981); lam = float(g[np.argmin([(math.log(40) + psi(x) * v * G) / x for x in g])]); O = {"lambda": lam, "variance_pilot": float(v), "models": {}}
    for m in M + ["placebo"]:
        R = sorted([r for r in L if r["arm"] == m] if m != "placebo" else P, key=lambda r: (r["seed"], r["H"])); x, h, V = adaptive(series(R), lam); O["models"][m] = {"mean": x, "interval": [x - h, x + h], "V": V, "line": {k: int(sum(r["llm_line"] for r in R if r["H"] == k)) for k in HS}, "origin": int(sum(r["origin"] == "llm" for r in R))}
        print(m, f"{100 * x:.2f} [{100 * (x - h):.2f}, {100 * (x + h):.2f}]", "final circuits with a labelled ancestor", O["models"][m]["line"], "sum", sum(O["models"][m]["line"].values()), "labelled themselves", O["models"][m]["origin"])
    # coverage of the interval in simulated adaptive sequences with small success rates
    r = np.random.default_rng(3); miss = 0
    for _ in range(4000):
        x, d, a = [], [], 0.0
        for t in range(300): pl, pm = .04 + .1 * (a > .02), .05 + .1 * (a < -.02); y = r.binomial(1, pl) * r.binomial(5, .5) / 5 - r.binomial(15, pm) / 15; x.append(y); d.append(pl * .5 - pm); a = np.mean(x[-20:])
        m, h, _ = adaptive(np.array(x), lam); miss += abs(m - np.mean(d)) > h
    O["miss"] = miss / 4000; print("lambda", lam, "error rate in simulated adaptive sequences", O["miss"]); json.dump(O, open("../results/analysis_placebo.json", "w"))
