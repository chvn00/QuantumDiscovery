"""Analysis of the IBM run, as written in docs/ibm_run_1_plan.md. Reads results/evo_qpu.json, writes results/analysis_ibm.json."""
import json, itertools
import numpy as np
from scipy.stats import wilcoxon, spearmanr
import discovery as q, evo
S = json.load(open("../results/evo_qpu.json")); B = {"TFIM": "XZ", "MFIM": "XZ", "XXZ": "XYZ"}; rng = np.random.default_rng(2026); BIT = np.array([[i >> k & 1 for i in range(16)] for k in range(4)]); NB = 2000; O = {}
H = {h: q.hamiltonian(h) for h in B}; E0 = {h: float(np.linalg.eigvalsh(H[h])[0]) for h in B}; CI = [(c["H"], c["arm"], c["seed"], b) for c in S["circuits"] for b in B[c["H"]]] + [("readout", "zeros", 0, "Z"), ("readout", "ones", 0, "Z")]
vec = lambda c: np.array([c.get(format(i, "04b"), 0) for i in range(16)], float)
C = [{tuple(k): vec(v) for k, v in j["counts"]} for j in S["jobs"]]; assert all(set(c) == set(CI) and all(v.sum() == S["shots"] for v in c.values()) for c in C)


def diag(h, b):  # value of the terms measured in basis b for each bit string
    d = np.zeros(16)
    for w, op in q.terms(h):
        if next(iter(op.values())) == b: d += w * np.prod([1 - 2 * BIT[k] for k in op], 0)
    return d


DG = {(h, b): diag(h, b) for h in B for b in B[h]}


def inv(c):
    z, o = c["readout", "zeros", 0, "Z"], c["readout", "ones", 0, "Z"]; I = np.array([[1.0]])
    for k in range(4): a, b = (z @ BIT[k]) / z.sum(), (o @ BIT[k]) / o.sum(); I = np.kron(np.linalg.inv(np.array([[1 - a, 1 - b], [a, b]])), I)
    return I


def score(c):  # raw and corrected relative error (%) of every circuit
    I = inv(c); return np.array([[100 * (sum(DG[z["H"], b] @ (M @ c[z["H"], z["arm"], z["seed"], b]) for b in B[z["H"]]) / S["shots"] - E0[z["H"]]) / abs(E0[z["H"]]) for M in (np.eye(16), I)] for z in S["circuits"]])


E = np.array([score(c) for c in C]); BT = np.array([np.mean([score({k: rng.multinomial(S["shots"], v / v.sum()).astype(float) for k, v in c.items()}) for c in C], 0) for _ in range(NB)]); SE = BT.std(0); X = E.mean(0); K = {(c["H"], c["arm"], c["seed"]): i for i, c in enumerate(S["circuits"])}
print("chain", S["chain"], S["cz_error"], S["readout_error"], [j["job_id"] for j in S["jobs"]], [j["billed_s"] for j in S["jobs"]])
n = len(S["circuits"]); idx = 0; TQ = []
for z in S["circuits"]: TQ.append(S["jobs"][0]["two_qubit"][idx]); idx += len(B[z["H"]])
O["circuits"] = [{**{k: z[k] for k in ("H", "arm", "seed", "two", "ideal", "predicted")}, "cz": TQ[i], "raw": X[i, 0], "cor": X[i, 1], "se": SE[i, 1], "jobs": E[:, i, 1].tolist()} for i, z in enumerate(S["circuits"])]
for r in O["circuits"]: print(f"{r['H']:5s}{r['arm']:8s}{r['seed']} gates {r['two']:2d} CZ {r['cz']:2d} ideal {100 * r['ideal']:6.2f} predicted {100 * r['predicted']:6.2f} raw {r['raw']:6.2f} corrected {r['cor']:6.2f} +- {r['se']:.2f} jobs {np.round(r['jobs'], 2)}")
P = [(h, s) for h in ("TFIM", "XXZ") for s in range(3)]; O["pairs"] = {}
for a, b in (("device", "nominal"), ("llm", "device"), ("llm", "nominal")):
    for m, l in ((1, "corrected"), (0, "raw")):
        d = np.array([X[K[h, a, s], m] - X[K[h, b, s], m] for h, s in P]); sd = np.array([BT[:, K[h, a, s], m] - BT[:, K[h, b, s], m] for h, s in P]).mean(0).std(); bs = np.percentile(d[rng.integers(6, size=(20000, 6))].mean(1), [2.5, 97.5])
        O["pairs"][f"{a}-{b}|{l}"] = {"d": d.tolist(), "mean": d.mean(), "shot_se": sd, "boot": bs.tolist(), "p": float(wilcoxon(d).pvalue)}; print(a, "-", b, l, d.round(2), "mean", d.mean().round(2), "shot se", sd.round(2), "between-seed interval", bs.round(2), "p", round(wilcoxon(d).pvalue, 3), "TFIM", d[:3].mean().round(2), "XXZ", d[3:].mean().round(2))
O["hea"] = {}
for h in ("TFIM", "XXZ"):
    for a in ("nominal", "device", "llm"):
        for m, l in ((1, "corrected"), (0, "raw")):
            i = [K[h, a, s] for s in range(3)]; j = K[h, "HEA", 0]; d = X[i, m].mean() - X[j, m]; sd = (BT[:, i, m].mean(1) - BT[:, j, m]).std(); O["hea"][f"{h}|{a}|{l}"] = [d, sd]; print(h, a, "- HEA", l, d.round(2), "+-", sd.round(2), "mean of arm", X[i, m].mean().round(2), "predicted", round(100 * np.mean([S["circuits"][k]["predicted"] for k in i]), 2))
i, j, k = (K["MFIM", a, 0] for a in ("HEA", "product", "device")); O["mfim"] = {l: [X[i, m] - X[j, m], (BT[:, i, m] - BT[:, j, m]).std()] for m, l in ((1, "corrected"), (0, "raw"))}; print("MFIM HEA - product", O["mfim"])
# where the MFIM result comes from: every basis, measured and expected with the reported noise
def expect(z, noise):
    c, th = z["circuit"], np.array(z["theta"]); return {b: evo.noisy(c, th, sum(w * q.word(op) for w, op in q.terms(z["H"]) if next(iter(op.values())) == b), np.array(S["cz_error"]) * noise) for b in B[z["H"]]}
O["basis"] = {}
for a in ("HEA", "product", "device"):
    z = S["circuits"][K["MFIM", a, 0]]; e = expect(z, 1); e0 = expect(z, 0); t = {b: [float(DG["MFIM", b] @ inv(c) @ c["MFIM", a, 0, b] / S["shots"]) for c in C] for b in "XZ"}; O["basis"][a] = {"measured": t, "expected": e, "ideal": e0}; print(a, {b: (np.round(t[b], 3).tolist(), round(e[b], 3), round(e0[b], 3)) for b in "XZ"})
    for b in "XZ":
        pr = [(inv(c) @ c["MFIM", a, 0, b]) / S["shots"] for c in C]; print("   ", b, "single-qubit values", [np.round([(1 - 2 * BIT[k]) @ p for k in range(4)], 3).tolist() for p in pr], "ideal", [round(evo.noisy(z["circuit"], np.array(z["theta"]), q.word({k: b}), np.zeros(3)), 3) for k in range(4)])
# prediction
g = np.array([r["cor"] - 100 * r["predicted"] for r in O["circuits"]]); cz = np.array(TQ); al = np.array([z["H"] != "MFIM" for z in S["circuits"]]); pr = np.array([100 * z["predicted"] for z in S["circuits"]]); nz = cz > 0
O["gap"] = {"rho_cz": spearmanr(cz, g).statistic, "p": spearmanr(cz, g).pvalue, "slope": np.polyfit(cz, g, 1).tolist(), "mean_entangled": g[nz].mean(), "rank_pred": spearmanr(pr[nz], X[nz, 1]).statistic}; print("gap", O["gap"], {h: spearmanr(pr[[z['H'] == h for z in S['circuits']]], X[[z['H'] == h for z in S['circuits']], 1]).statistic for h in ("TFIM", "XXZ")})
# effective error of the couplers: common factor on the reported errors that best explains the energies
def chi(f): return sum(((100 * (evo.noisy(z["circuit"], np.array(z["theta"]), H[z["H"]], np.minimum(f * np.array(S["cz_error"]), .3)) - E0[z["H"]]) / abs(E0[z["H"]]) - X[i, 1]) / SE[i, 1]) ** 2 for i, z in enumerate(S["circuits"]) if z["H"] != "MFIM")
F = np.arange(0, 8.01, .1); c2 = np.array([chi(f) for f in F]); O["factor"] = [float(F[c2.argmin()]), float(c2.min()), float(chi(1))]; print("factor", O["factor"], "points", int(al.sum()))
L = [json.loads(l) for l in open("../results/evo_qpu_answers.jsonl")]; print("answers", len(L), "mean s", np.mean([x["s"] for x in L]))
json.dump(O, open("../results/analysis_ibm.json", "w"), default=float)
