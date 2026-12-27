"""Why a circuit has the error that it has: exact Shapley values of the couplers. Writes results/explain.json."""
import itertools, json, math
import numpy as np
import discovery as q

S = json.load(open("../results/simulation.json")); rng = np.random.default_rng(0); out, dev = [], []
for r in S:
    H = q.hamiltonian(r["H"]); ev = np.linalg.eigvalsh(H); E0, w = ev[0], ev[-1] - ev[0]; th = np.array(r["theta"]); p = q.device_errors(r["seed"]); poor = int(p.argmax())
    v = {A: q.noisy_energy(r["circuit"], th, H, [p[e] if e in A else 0.0 for e in range(3)]) for k in range(4) for A in itertools.combinations(range(3), k)}
    phi = [sum(math.factorial(len(A)) * math.factorial(2 - len(A)) / 6 * (v[tuple(sorted((*A, e)))] - v[A]) for k in range(3) for A in itertools.combinations([x for x in range(3) if x != e], k)) for e in range(3)]
    n = [sum(g[0] in ("cz", "rzz") and g[1] == e for g in r["circuit"]) for e in range(3)]; M = sum(a * b for a, b in zip(n, p)); lin = [v[(e,)] - v[()] for e in range(3)]
    dev.append(max(abs(a - b) for a, b in zip(phi, lin)) / (3 * w * M ** 2) if M else 0); assert abs(sum(phi) + v[()] - v[(0, 1, 2)]) < 1e-12 and abs((v[(0, 1, 2)] - E0) / abs(E0) - r["err"]) < 1e-9
    s = 100 / abs(E0); out.append({"H": r["H"], "arm": r["arm"], "seed": r["seed"], "structure": (v[()] - E0) * s, "good": (sum(phi) - phi[poor]) * s, "poor": phi[poor] * s, "gates_poor": n[poor], "gates_good": sum(n) - n[poor]})
T = {}
for h in ("TFIM", "MFIM", "XXZ"):
    for a in ("random", "HEA", "ISING", "nominal", "feedback", "oracle"):
        R = [o for o in out if o["H"] == h and o["arm"] == a]; T[f"{h}|{a}"] = {k: float(np.mean([o[k] for o in R])) for k in ("structure", "good", "poor", "gates_poor", "gates_good")}
        print(h, a, {k: round(x, 2) for k, x in T[f"{h}|{a}"].items()})
D = {}
for h in ("TFIM", "MFIM", "XXZ"):
    A, B = [[o for o in out if o["H"] == h and o["arm"] == a] for a in ("feedback", "nominal")]
    for k in ("structure", "good", "poor"):
        x = np.array([a[k] - b[k] for a, b in zip(A, B)]); bs = x[rng.integers(20, size=(10000, 20))].mean(1); D[f"{h}|{k}"] = [float(x.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]; print("feedback-nominal", h, k, np.round(D[f"{h}|{k}"], 2))
json.dump({"mean": T, "feedback_minus_nominal": D, "rows": out, "largest_departure_over_bound": max(dev)}, open("../results/explain.json", "w")); print("departure/bound", max(dev))
