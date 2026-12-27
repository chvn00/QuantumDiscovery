"""Search that starts from known ansatze (docs/known_ansatze_plan.md). Writes results/known.json and results/analysis_known.json."""
import json, os
from multiprocessing import Pool
import numpy as np
from scipy.stats import wilcoxon
import evo
HS = ("TFIM", "MFIM", "XXZ"); ND = 20; AR = {"nominal": "nominal", "feedback": "mutation", "oracle": "oracle"}
def one(a): return evo.run(a[0], a[1], a[2], known=True)
if __name__ == "__main__":
    if not os.path.exists("../results/known.json"):
        with Pool(2) as p: json.dump(p.map(one, [(h, s, a) for s in range(ND) for h in HS for a in AR.values()], chunksize=1), open("../results/known.json", "w"))
    K = {(r["arm"], r["H"], r["seed"]): r for r in json.load(open("../results/known.json"))}; C = {(r["arm"], r["H"], r["seed"]): r for r in json.load(open("../results/controls.json"))}; rng = np.random.default_rng(2026); IX = rng.integers(ND, size=(10000, ND)); O = {"table": {}, "primary": {}, "secondary": {}}
    e = lambda D, a, h: 100 * np.array([D[a, h, s]["err"] for s in range(ND)]); bs = lambda x: np.percentile(x[IX].mean(1), [2.5, 97.5]).tolist(); W = lambda x: 1.0 if np.allclose(x, 0, atol=1e-7) else float(wilcoxon(x).pvalue)
    for h in HS:
        for n, a in AR.items():
            v = e(K, a, h); r = [K[a, h, s] for s in range(ND)]; t = O["table"][f"{h}|{n}"] = {"err": v.mean(), "ci": bs(v), "ideal": 100 * np.mean([x["ideal"] for x in r]), "two": np.mean([x["two"] for x in r]), "par": np.mean([x["par"] for x in r]), "line": sum(x["line"] if "line" in x else x["llm_line"] for x in r), "same": sum(x["origin"] not in ("start", "mutation") for x in r)}
            print(h, n, {k: np.round(x, 2) for k, x in t.items()}, "from random start", e(C, a, h).mean().round(2), "HEA", e(C, "HEA", h).mean().round(2))
        for n, D, a in (("random start", C, "mutation"), ("HEA", C, "HEA")): x = e(K, "mutation", h) - e(D, a, h); O["primary"][f"{n}|{h}"] = {"mean": x.mean(), "ci": bs(x), "p": W(x), "better": int((x < -1e-6).sum())}
        for n, a, b in (("feedback-nominal", "mutation", "nominal"), ("oracle-feedback", "oracle", "mutation"), ("oracle-nominal", "oracle", "nominal")): x = e(K, a, h) - e(K, b, h); O["secondary"][f"{n}|{h}"] = {"mean": x.mean(), "ci": bs(x), "p": W(x), "sd": x.std(ddof=1)}
    p = np.array([v["p"] for v in O["primary"].values()]); o = np.argsort(p); a = np.maximum.accumulate([min(1, (len(p) - i) * p[j]) for i, j in enumerate(o)])
    for i, j in enumerate(o): list(O["primary"].values())[j]["holm"] = float(a[i])
    for g in ("primary", "secondary"):
        for k, v in O[g].items(): print(g, k, {x: np.round(y, 4) for x, y in v.items()})
    json.dump(O, open("../results/analysis_known.json", "w"), default=float)
