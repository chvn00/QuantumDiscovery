"""Analysis of the second IBM run, as written in docs/ibm_run_2_plan.md. Reads results/known_qpu.json, writes results/analysis_ibm2.json."""
import itertools, json, math
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr
import discovery as q, evo
S = json.load(open("../results/known_qpu.json")); BS = {"TFIM": "XZ", "MFIM": "XZ", "XXZ": "XYZ"}; BIT = np.array([[i >> k & 1 for i in range(16)] for k in range(4)]); rng = np.random.default_rng(2026); O = {}; Z = S["circuits"]; n = len(Z); P = np.array(S["cz_error"])
H = {h: q.hamiltonian(h) for h in BS}; E0 = {h: float(np.linalg.eigvalsh(H[h])[0]) for h in BS}; vec = lambda c: np.array([c.get(format(i, "04b"), 0) for i in range(16)], float)


def diag(h, b):
    d = np.zeros(16)
    for w, op in q.terms(h):
        if next(iter(op.values())) == b: d += w * np.prod([1 - 2 * BIT[k] for k in op], 0)
    return d


DG = {(h, b): diag(h, b) for h in BS for b in BS[h]}; J = []
for j in S["jobs"]:
    d = {}
    for (h, a, s, b, f, k), v in j["counts"]: assert sum(v.values()) == S["shots"]; d[h, a, s, b, f] = d.get((h, a, s, b, f), 0) + vec(v)
    J.append(d)
assert all(set(d) == set(J[0]) for d in J)


def score(d, corr=True):  # symmetrised, direct, flipped
    I = np.array([[1.0]]); z, o = d["readout", "zeros", 0, "Z", 0], d["readout", "ones", 0, "Z", 0]
    for k in range(4): x, y = (z @ BIT[k]) / z.sum(), (o @ BIT[k]) / o.sum(); I = np.kron(np.linalg.inv(np.array([[1 - x, 1 - y], [x, y]])), I)
    I = I if corr else np.eye(16); out = np.zeros((n, 3))
    for i, c in enumerate(Z):
        e = []
        for f in (0, 1):
            t = 0
            for b in BS[c["H"]]: v = d[c["H"], c["arm"], c["seed"], b, f]; w = I @ v / v.sum(); t += DG[c["H"], b] @ (w[::-1] if f else w)
            e.append(100 * (t - E0[c["H"]]) / abs(E0[c["H"]]))
        out[i] = [np.mean(e), *e]
    return out


E = np.array([score(d) for d in J]); X = E.mean(0); RAW = np.mean([score(d, False) for d in J], 0); BT = np.array([np.mean([score({k: rng.multinomial(int(v.sum()), v / v.sum()).astype(float) for k, v in d.items()}) for d in J], 0) for _ in range(2000)]); nj = len(J)
def se(w):  # contrast of circuits: larger of the shot and between-job standard errors
    w = np.asarray(w, float); m = E[:, :, 0] @ w; return float(X[:, 0] @ w), float(max((BT[:, :, 0] @ w).std(), m.std(ddof=1) / math.sqrt(nj))), (BT[:, :, 0] @ w).std(), m.std(ddof=1) / math.sqrt(nj), m.tolist()
unit = np.eye(n); ix = lambda h, a: [i for i, c in enumerate(Z) if c["H"] == h and c["arm"] == a]; avg = lambda h, a: unit[ix(h, a)].mean(0)
gates = lambda c: [sum(g[0] in ("cz", "rzz") and g[1] == e for g in c["circuit"]) for e in range(3)]
l = 0; CZ = []
for c in Z: CZ.append(S["jobs"][0]["two_qubit"][l]); l += len(BS[c["H"]]) * 2
print(S["backend"], S["chain"], S["cz_error"], S["readout_error"], S["created"], [(j["job_id"], j["billed_s"]) for j in S["jobs"]]); O["circuits"] = []
for i, c in enumerate(Z):
    m, s, sh, bj, js = se(unit[i]); r = {k: c[k] for k in ("H", "arm", "seed", "two", "ideal", "predicted", "origin")}; r.update(cz=CZ[i], gates=gates(c), cor=m, se=s, jobs=js, raw=RAW[i, 0], direct=X[i, 1], flipped=X[i, 2]); O["circuits"].append(r)
    print(f"{c['H']:5s}{c['arm']:8s}{c['seed']} gates {r['gates']} CZ {CZ[i]} ideal {100 * c['ideal']:.2f} predicted {100 * c['predicted']:.2f} measured {m:.2f} +- {s:.2f} (shots {sh:.2f}, jobs {bj:.2f}) raw {RAW[i, 0]:.2f} direct {X[i, 1]:.2f} flipped {X[i, 2]:.2f} jobs {np.round(js, 2)} from {c.get('origin')}")
O["contrasts"] = {}
for h in ("TFIM", "XXZ"):
    for a, b in (("device", "HEA"), ("nominal", "HEA"), ("device", "nominal")): v = se(avg(h, a) - avg(h, b)); O["contrasts"][f"{h}|{a}-{b}"] = v[:2] + (v[4],); print(h, a, "-", b, np.round(v[:4], 2), np.round(v[4], 2))
    f = lambda a: unit[ix(h, a)[0]]; k = {a: min(ix(h, a), key=lambda i: Z[i]["own_fitness"] or 0) for a in ("device", "nominal")}
    for a, b in (("device", "HEA"), ("device", "nominal")): v = se(unit[k[a]] - (unit[k[b]] if b in k else avg(h, b))); O["contrasts"][f"{h}|best {a}-{b}"] = v[:2]; print("   best by fitness", h, a, "-", b, np.round(v[:2], 2))
v = se(avg("MFIM", "HEA") - avg("MFIM", "product")); O["contrasts"]["MFIM|HEA-product"] = v[:2] + (v[4],); print("MFIM HEA - product", np.round(v[:4], 2))
d = X[:, 1] - X[:, 2]; sd = (BT[:, :, 1] - BT[:, :, 2]).std(0); O["variants"] = [[Z[i]["H"], Z[i]["arm"], Z[i]["seed"], d[i], sd[i]] for i in range(n)]; print("direct - flipped", [(z[0], z[1], round(z[3], 2), round(z[4], 2)) for z in O["variants"]], "chi2", (d / sd) @ (d / sd), "of", n)
pr = np.array([100 * c["predicted"] for c in Z]); O["rank"] = float(spearmanr(pr, X[:, 0]).statistic); g = X[:, 0] - pr; O["gap"] = [float(g.mean()), float(spearmanr(CZ, g).statistic), float(spearmanr(CZ, g).pvalue)]; print("rank", O["rank"], "gap", O["gap"])
# coupler errors that the measured energies imply
SEv = np.array([c["se"] for c in O["circuits"]]); en = lambda p: np.array([100 * (evo.noisy(c["circuit"], np.array(c["theta"]), H[c["H"]], p) - E0[c["H"]]) / abs(E0[c["H"]]) for c in Z]); R = lambda x: (en(np.exp(x)) - X[:, 0]) / SEv
f = min((least_squares(R, np.log(np.array(p0)), bounds=(np.log(1e-4), np.log(.6))) for p0 in ([.001, .003, .06], [.01, .01, .1], [.03, .003, .06])), key=lambda r: r.cost); O["fit"] = {"p": np.exp(f.x).tolist(), "chi2": 2 * f.cost, "chi2_reported": float((R(np.log(P)) ** 2).sum())}; bb = []
for _ in range(200): y = X[:, 0] + rng.normal(0, SEv); bb.append(np.exp(least_squares(lambda x: (en(np.exp(x)) - y) / SEv, f.x, bounds=(np.log(1e-4), np.log(.6))).x))
O["fit"]["ci"] = np.percentile(bb, [2.5, 97.5], 0).T.tolist(); print("implied coupler errors", O["fit"], "fitted", en(np.exp(f.x)).round(2))
O["searches"] = {f"{h}|{a}": [100 * float(np.mean([r["predicted"] for r in S["searches"] if r["H"] == h and r["arm"] == a])), 100 * float(min(r["predicted"] for r in S["searches"] if r["H"] == h and r["arm"] == a))] for h in ("TFIM", "XXZ") for a in ("nominal", "device")}; print(O["searches"])
json.dump(O, open("../results/analysis_ibm2.json", "w"), default=float)
