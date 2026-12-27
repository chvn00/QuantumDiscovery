"""Analysis of the second experiment, as written in docs/analysis_plan.md. Reads results/llm_runs.jsonl and controls.json, writes results/analysis_llm.json."""
import itertools, json, math, re
import numpy as np
from scipy.stats import wilcoxon
import discovery as q
import evo

rng = np.random.default_rng(2026); HS = ("TFIM", "MFIM", "XXZ"); M = ["qwen3:8b", "deepseek-r1:8b", "gpt-oss:20b"]; ARMS = ["random", "nominal", "mutation", "informed", "oracle", "HEA", "ISING", "PRODUCT"]; ND = 20
R = {(r["arm"], r["H"], r["seed"]): r for r in map(json.loads, open("../results/llm_runs.jsonl"))}; R.update({(r["arm"], r["H"], r["seed"]): r for r in json.load(open("../results/controls.json"))}); assert len(R) == 180 + 480
IX = rng.integers(ND, size=(10000, ND)); O = {}
bs = lambda x: np.percentile(np.asarray(x)[IX].mean(1), [2.5, 97.5]).tolist()          # x: one value per device
err = lambda a, h: 100 * np.array([R[a, h, s]["err"] for s in range(ND)])


def holm(p): o = np.argsort(p); a = np.maximum.accumulate([min(1, (len(p) - i) * p[j]) for i, j in enumerate(o)]); r = np.empty(len(p)); r[o] = a; return r.tolist()


def paired(x):
    x = np.asarray(x); return {"mean": float(x.mean()), "ci": bs(x), "p": 1.0 if np.allclose(x, 0, atol=1e-7) else float(wilcoxon(x).pvalue)}


# ---------- primary 1: attribution within generations
O["attribution"] = {}
for m in M:
    X = np.array([[[g.get("wins_llm", 0) / 5 - g["wins_mutation"] / g["n_mutation"] for g in R[m, h, s]["generations"]] for h in HS] for s in range(ND)])   # device, model, generation
    G = X.size; hw = math.sqrt((1 + 1 / 15) * math.log(40) / (2 * G)); g = [y for h in HS for s in range(ND) for y in R[m, h, s]["generations"]]; f = lambda k: sum(y.get(k, 0) for y in g)
    O["attribution"][m] = {"mean": float(X.mean()), "theorem": [float(X.mean() - hw), float(X.mean() + hw)], "bootstrap": bs(X.mean((1, 2))), "by_H": {h: [float(X[:, i].mean()), *bs(X[:, i].mean(1))] for i, h in enumerate(HS)},
        "early": [float(X[:, :, :6].mean()), *bs(X[:, :, :6].mean((1, 2)))], "late": [float(X[:, :, 6:].mean()), *bs(X[:, :, 6:].mean((1, 2)))], "asked": f("asked"), "returned": f("returned"), "parsed": f("parsed"), "new": f("new"), "wins_llm": f("wins_llm"), "wins_mutation": f("wins_mutation"), "n_mutation": f("n_mutation"), "G": G, "half_width": hw}
    a = O["attribution"][m]; print(m, f"advantage {100 * a['mean']:.2f} points, theorem {np.round(100 * np.array(a['theorem']), 2)}, bootstrap {np.round(100 * np.array(a['bootstrap']), 2)} | valid {a['parsed'] / a['asked']:.3f} new {a['new'] / a['asked']:.3f} | success of a new proposal {a['wins_llm'] / a['new']:.4f}, of a requested one {a['wins_llm'] / a['asked']:.4f}, of a mutation {a['wins_mutation'] / a['n_mutation']:.4f}"); print("   by H", {h: np.round(100 * np.array(v), 2).tolist() for h, v in a["by_H"].items()}, "first 6 gen", np.round(100 * np.array(a["early"]), 2), "rest", np.round(100 * np.array(a["late"]), 2))
# ---------- primary 2: final error
O["final"] = {}; ps = []
for m in M:
    for h in HS: O["final"][f"{m}|{h}"] = paired(err(m, h) - err("mutation", h)); ps.append(O["final"][f"{m}|{h}"]["p"])
for k, p in zip(O["final"], holm(ps)): O["final"][k]["holm"] = p; print("final minus mutation", k, {a: np.round(b, 3) for a, b in O["final"][k].items()})
O["final_informed"] = {f"{m}|{h}": paired(err(m, h) - err("informed", h)) for m in M for h in HS}
O["pooled"] = {m: paired(np.mean([err(m, h) - err("mutation", h) for h in HS], 0)) for m in M}; print("pooled", {m: (round(v["mean"], 3), np.round(v["ci"], 3)) for m, v in O["pooled"].items()})
for k, v in O["final_informed"].items(): print("minus informed", k, round(v["mean"], 3), np.round(v["ci"], 3), round(v["p"], 3))
# controls, planned in the first experiment
O["controls"] = {}
for a, b in (("mutation", "random"), ("mutation", "nominal"), ("mutation", "HEA"), ("mutation", "ISING"), ("informed", "mutation"), ("mutation", "oracle")):
    for h in HS: O["controls"][f"{a}-{b}|{h}"] = paired(err(a, h) - err(b, h))
for (k, v), p in zip(O["controls"].items(), holm([v["p"] for v in O["controls"].values()])): v["holm"] = p; print("control", k, round(v["mean"], 2), np.round(v["ci"], 2), "p", round(p, 4))
O["table"] = {}
for h in HS:
    for a in ARMS + M:
        r = [R[a, h, s] for s in range(ND)]; O["table"][f"{h}|{a}"] = {"err": float(err(a, h).mean()), "ci": bs(err(a, h)), "ideal": 100 * float(np.mean([x["ideal"] for x in r])), "two": float(np.mean([x["two"] for x in r])), "par": float(np.mean([x["par"] for x in r])),
            "at": {str(n): 100 * float(np.mean([next(e for u, e in x["hist"] if u >= n) for x in r])) for n in (100, 200)} if "hist" in r[0] else None}
        t = O["table"][f"{h}|{a}"]; print(h, f"{a:15s} {t['err']:6.2f} {np.round(t['ci'], 2)} ideal {t['ideal']:.2f} two {t['two']:.2f}", {k: round(v, 2) for k, v in (t["at"] or {}).items()})
O["speed"] = {f"{m}|{h}|{n}": paired([100 * (next(e for u, e in R[m, h, s]["hist"] if u >= n) - next(e for u, e in R["mutation", h, s]["hist"] if u >= n)) for s in range(ND)]) for m in M for h in HS for n in (100, 200)}
for k, v in O["speed"].items(): print("speed", k, round(v["mean"], 2), np.round(v["ci"], 2), round(v["p"], 3))
O["lineage"] = {m: {h: [int(sum(R[m, h, s]["llm_line"] for s in range(ND))), int(sum(R[m, h, s]["origin"] == "llm" for s in range(ND)))] for h in HS} for m in M}; print("final circuits with an ancestor from the model, and proposed by it", O["lineage"])
O["poor_first"] = {a: int(sum(np.argmax(R[a, h, s]["belief"]) == np.argmax(R[a, h, s]["true"]) for h in HS for s in range(ND))) for a in ["mutation", "informed"] + M}; print("poor coupler ranked first of 60", O["poor_first"])

# ---------- causal test: exchanged errors
def share(C, e): n = sum(q.n_two(c) for c in C); return None if n == 0 else sum(g[0] in ("cz", "rzz") and g[1] == e for c in C for g in c) / n


O["exchange"] = {}
for m in M:
    dev, raw, nt = [[] for _ in range(ND)], [], []
    for s in range(ND):
        for h in HS:
            for g in R[m, h, s]["generations"]:
                if "exchanged" not in g: continue
                b = np.array(g["belief"]); i, j = int(b.argmin()), int(b.argmax()); a, x = g["llm"], g["exchanged"]["llm"]; v = [share(a, j), share(x, j), share(a, i), share(x, i)]; nt.append([np.mean([q.n_two(c) for c in a]) if a else np.nan, np.mean([q.n_two(c) for c in x]) if x else np.nan])
                if None not in v: dev[s].append(((v[1] - v[0]) + (v[2] - v[3])) / 2); raw.append(v)          # shift of gates towards the coupler shown as good
    d = np.array([np.mean(x) if x else 0 for x in dev]); raw = np.array(raw); O["exchange"][m] = {"shift": float(d.mean()), "ci": bs(d), "p": float(wilcoxon(d).pvalue), "n": len(raw), "poor_as_is": float(raw[:, 0].mean()), "poor_shown_good": float(raw[:, 1].mean()), "good_as_is": float(raw[:, 2].mean()), "good_shown_poor": float(raw[:, 3].mean()), "two": np.nanmean(nt, 0).tolist()}
    print("exchange", m, {k: np.round(v, 4) for k, v in O["exchange"][m].items()})
# reference: how much gates on the poor coupler are reduced by the informed mutation is a property of its rule: share of coupler e is (1/p_e)/sum(1/p)
w = [];
for m in M:
    for s in range(ND):
        for h in HS:
            for g in R[m, h, s]["generations"]:
                if "exchanged" in g: b = 1 / np.maximum(np.array(g["belief"]), 1e-3); b /= b.sum(); w.append(b.max() - b.min())
O["informed_shift"] = float(np.mean(w)); print("shift that the informed rule would show", O["informed_shift"])
# ---------- stated idea against action
PAT = re.compile(r"(avoid|low(er|est)?[- ‑]?(noise|error)|less[- ]?nois|noisy|high[- ‑]?(noise|error)|coupler)", re.I); O["idea"] = {}
for m in M:
    y, n, fe, mo = [[] for _ in range(ND)], [[] for _ in range(ND)], 0, 0
    for s in range(ND):
        for h in HS:
            for g in R[m, h, s]["generations"]:
                b = np.array(g["belief"]); v = share(g["llm"], int(b.argmax()))
                if np.ptp(b) < 1e-9 or v is None: continue
                (y if PAT.search(g["idea"] or "") else n)[s].append(v)
    a, c = np.concatenate(y), np.concatenate(n) if any(n) else np.array([np.nan]); k = [s for s in range(ND) if y[s] and n[s]]; d = np.array([np.mean(y[s]) - np.mean(n[s]) for s in k]); b = np.percentile(d[rng.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5]).tolist() if len(d) > 3 else None
    O["idea"][m] = {"mentions": len(a), "not": len(c), "share_mention": float(a.mean()), "share_not": float(np.nanmean(c)), "difference": float(d.mean()) if len(d) else None, "ci": b}; print("idea", m, O["idea"][m])


# ---------- exact Shapley values of the couplers
def shap(r):
    H = q.hamiltonian(r["H"]); ev = np.linalg.eigvalsh(H); th = np.array(r["theta"]); p = np.array(r["true"]); v = {A: evo.noisy(r["circuit"], th, H, [p[e] if e in A else 0.0 for e in range(3)]) for k in range(4) for A in itertools.combinations(range(3), k)}
    f = [sum(math.factorial(len(A)) * math.factorial(2 - len(A)) / 6 * (v[tuple(sorted((*A, e)))] - v[A]) for k in range(3) for A in itertools.combinations([x for x in range(3) if x != e], k)) for e in range(3)]; j = int(p.argmax()); s = 100 / abs(ev[0])
    return (v[()] - ev[0]) * s, (sum(f) - f[j]) * s, f[j] * s, abs(v[(0, 1, 2)] - ev[0]) * s


O["shapley"] = {}
for h in HS:
    for a in ARMS + M: z = np.array([shap(R[a, h, s]) for s in range(ND)]); O["shapley"][f"{h}|{a}"] = z.mean(0).tolist(); assert np.allclose(z[:, 3], err(a, h), atol=1e-6); print("shapley", h, a, z.mean(0).round(2))
A = [json.loads(l) for l in open("../results/llm_answers.jsonl")]; O["seconds"] = {m: float(np.mean([x["s"] for x in A if x["key"][0] == m])) for m in M}; O["empty"] = {m: sum(x["answer"] is None for x in A if x["key"][0] == m) for m in M}; print("seconds", O["seconds"], "empty", O["empty"])
json.dump(O, open("../results/analysis_llm.json", "w"))
