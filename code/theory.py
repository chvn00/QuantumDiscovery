"""Numerical checks of the statements of the article. Uses no LLM and no quantum processor."""
import itertools, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import discovery as q

rng = np.random.default_rng(2028); out = {}; HS = ("TFIM", "MFIM", "XXZ")
SPEC = {h: np.linalg.eigvalsh(q.hamiltonian(h)) for h in HS}


def gate_energy(c, th, H, A=(), p=None):
    """Energy when the two-qubit gates in A are followed by total depolarisation of their pair, or gate i by error p[i]."""
    rho = np.zeros((16, 16), complex); rho[0, 0] = 1; k = i = 0
    for g in c:
        if g[0] == "cz": d = q.CZ[g[1]]; rho = d[:, None] * rho * d
        else:
            pm, ph = q.gen(g); co, si = np.cos(th[k] / 2), np.sin(th[k] / 2); k += 1
            rho = co * rho - 1j * si * ph[:, None] * rho[pm]; rho = co * rho + 1j * si * rho[:, pm] * ph.conj()
        if g[0] in ("cz", "rzz"): rho = q.depol(rho, g[1], p[i] if p is not None else float(i in A)); i += 1
    return float(np.trace(rho @ H).real)


def rand():
    while True:
        c = q.random_circuit(rng); m = q.n_two(c)
        if 2 <= m <= 7: return c, rng.uniform(-np.pi, np.pi, q.n_par(c)), m


def rest_floor(h):
    """mu_e: smallest energy with the pair e maximally mixed."""
    H = q.hamiltonian(h).reshape((2,) * 8); f = []
    for a, b in q.EDGES:
        t = np.trace(np.trace(H, axis1=b, axis2=b + 4), axis1=a, axis2=a + 3) / 4; f.append(float(np.linalg.eigvalsh(t.reshape(4, 4))[0]))
    return f


def product(h, n=60):
    H = q.hamiltonian(h); c = [["ry", s] for s in range(4)] + [["rz", s] for s in range(4)]
    return min(minimize(lambda x: q.energy_grad(c, x, H), rng.uniform(-3, 3, 8), jac=True, method="BFGS").fun for _ in range(n))


if __name__ == "__main__":
    # 1. error expansion, and bound of the remainder
    e, rat = [], []
    for _ in range(150):
        c, th, m = rand(); h = HS[rng.integers(3)]; H = q.hamiltonian(h); w = np.ptp(SPEC[h]); p = rng.uniform(0, .15, m)
        EA = {A: gate_energy(c, th, H, A) for k in range(m + 1) for A in itertools.combinations(range(m), k)}
        full = sum(np.prod([p[i] if i in A else 1 - p[i] for i in range(m)]) * E for A, E in EA.items()); E = gate_energy(c, th, H, p=p); e.append(abs(full - E))
        rat.append(abs(E - EA[()] - sum(p[i] * (EA[(i,)] - EA[()]) for i in range(m))) / (1.5 * w * p.sum() ** 2))
    out["expansion_max_error"], out["remainder_over_bound_max"] = max(e), max(rat)
    # 2. entanglement threshold
    T = {}
    for h in HS:
        E0 = SPEC[h][0]; mu = rest_floor(h); Ep = product(h); T[h] = {"E0": E0, "width": float(np.ptp(SPEC[h])), "E_product": Ep, "product_error": (Ep - E0) / abs(E0), "mu": mu, "p_c": (Ep - E0) / (min(mu) - E0), "p_c_each": [(Ep - E0) / (m - E0) for m in mu]}
    out["threshold"] = T
    bad = 0; tight = []
    S = json.load(open("../results/simulation.json"))
    for r in S:
        two = [g[1] for g in r["circuit"] if g[0] in ("cz", "rzz")]
        if not two: continue
        h = r["H"]; H = q.hamiltonian(h); e = two[-1]; tr = q.device_errors(r["seed"]); E = q.noisy_energy(r["circuit"], np.array(r["theta"]), H, tr); lb = SPEC[h][0] + tr[e] * (T[h]["mu"][e] - SPEC[h][0]); bad += E < lb - 1e-9; tight.append((lb - SPEC[h][0]) / (E - SPEC[h][0]))
    out["threshold_check"] = {"circuits": len(tight), "violations": int(bad), "largest_fraction_explained": max(tight)}
    # noisy optimisation above and below the threshold: best entangled circuit with one or two gates against the product state
    C = {}
    for h in HS:
        H = q.hamiltonian(h); rows = []
        for f in (.25, .5, 1.0, 1.5):
            p = f * T[h]["p_c"]; best = 9e9
            for c in (q.fixed("ISING", 1), q.fixed("HEA", 1), [["ry", s] for s in range(4)] + [["rzz", 1]] + [["ry", s] for s in range(4)] + [["rz", s] for s in range(4)]):
                for _ in range(4): best = min(best, minimize(lambda x: q.noisy_energy(c, x, H, [p] * 3), rng.uniform(-.8, .8, q.n_par(c)), method="L-BFGS-B", options={"maxiter": 25}).fun)
            rows.append([f, p, best - T[h]["E_product"]])
        C[h] = rows
    out["entangled_minus_product"] = C
    # 3. break-even error of one gate; 4. value of device knowledge
    e = []
    for _ in range(200):
        c, th, m = rand(); H = q.hamiltonian(HS[rng.integers(3)]); i = int(rng.integers(m)); p = rng.uniform(0, .1, m); z = p.copy(); z[i] = 0; o = p.copy(); o[i] = 1
        a, b = gate_energy(c, th, H, p=z), gate_energy(c, th, H, p=o); e.append(abs(gate_energy(c, th, H, p=p) - (1 - p[i]) * a - p[i] * b))
    out["affine_max_error"] = max(e)
    bad, rat = 0, []
    for h in HS:
        H = q.hamiltonian(h); w = np.ptp(SPEC[h]); P = [r for r in S if r["H"] == h]; cnt = np.array([[sum(g[0] in ("cz", "rzz") and g[1] == e for g in r["circuit"]) for e in range(3)] for r in P])
        for _ in range(12):
            t, b = q.device_errors(int(rng.integers(1000))), rng.uniform(.001, .06, 3); sub = rng.choice(len(P), 40, replace=False)
            Et = np.array([q.noisy_energy(P[i]["circuit"], np.array(P[i]["theta"]), H, t) for i in sub]); Eb = np.array([q.noisy_energy(P[i]["circuit"], np.array(P[i]["theta"]), H, b) for i in sub])
            x, s = Eb.argmin(), Et.argmin(); reg = Et[x] - Et[s]; bd = w * ((cnt[sub[x]] + cnt[sub[s]]) * abs(t - b)).sum(); bad += reg > bd + 1e-12; rat.append(reg / bd if bd > 0 else 0)
    out["knowledge"] = {"violations": int(bad), "largest_ratio": max(rat)}
    # 5. loss from optimising the angles without noise: quadratic in the total error
    L = {}
    for h in HS:
        H = q.hamiltonian(h); c = q.fixed("ISING", 1); t0 = min((minimize(lambda x: q.energy_grad(c, x, H), rng.uniform(-.8, .8, q.n_par(c)), jac=True, method="BFGS", options={"gtol": 1e-10}) for _ in range(12)), key=lambda r: r.fun).x; rows = []
        for p in (.005, .01, .02, .04):
            f = lambda x: q.noisy_energy(c, x, H, [p] * 3); r = minimize(f, t0, method="BFGS", options={"gtol": 1e-9, "maxiter": 60}); rows.append([p, f(t0) - r.fun, f(t0) - q.energy_grad(c, t0, H)[0]])
        L[h] = rows
    out["angle_loss"] = L
    # 6. ranking of couplers from energies; formula against simulation
    c1 = [r for r in S if r["H"] == "XXZ" and r["arm"] in ("HEA", "nominal", "feedback") and r["two"] >= 3][:8]; H = q.hamiltonian("XXZ"); p0 = np.array([.004, .045, .004])
    base = np.array([gate_energy(r["circuit"], np.array(r["theta"]), H, p=[0] * r["two"]) for r in c1]); J = []
    for r in c1:
        two = [g[1] for g in r["circuit"] if g[0] in ("cz", "rzz")]; J.append([sum(gate_energy(r["circuit"], np.array(r["theta"]), H, (i,)) - gate_energy(r["circuit"], np.array(r["theta"]), H) for i, e in enumerate(two) if e == k) for k in range(3)])
    J = np.array(J); V = np.linalg.inv(J.T @ J); sg = .5; d = np.array([-1, 1, 0]); sd = sg * np.sqrt(d @ V @ d); Y = J @ p0 + sg * rng.normal(size=(200000, len(c1))); ph = Y @ np.linalg.pinv(J).T
    out["ranking"] = {"rank": int(np.linalg.matrix_rank(J)), "predicted_error": float(norm.sf((p0[1] - p0[0]) / sd)), "simulated_error": float((ph[:, 1] < ph[:, 0]).mean()), "sensitivities": J.tolist()}
    # 7. attribution interval under adaptive populations
    G, n, eta = 60, 10, .05; miss = 0; W = np.sqrt((1 + 1 / n) * np.log(2 / eta) / (2 * G)); wd = []
    for _ in range(4000):
        s = 0.0; X = D = 0.0
        for g in range(G):
            qr = .30 * np.exp(-s / 4); ql = .55 * np.exp(-s / 2); k = rng.random() < .5             # one answer of the model: strongly dependent proposals
            pl = min(1, 2 * ql) if k else 0; il = np.full(n, rng.random() < pl); ir = rng.random(n) < qr; X += il.mean() - ir.mean(); D += ql - qr; s += il.any() + ir.any()
        miss += abs(X - D) / G > W; wd.append(abs(X - D) / G)
    out["attribution"] = {"miss": miss / 4000, "allowed": eta, "half_width": float(W), "p95_deviation": float(np.quantile(wd, .95))}
    json.dump(out, open("../results/theory.json", "w"), indent=1); print(json.dumps(out, indent=0))
