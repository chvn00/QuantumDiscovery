"""QuantumDiscovery: evolutionary circuit search with (emulated) device feedback."""
import json
import numpy as np
from scipy.optimize import minimize, least_squares

N = 4; DIM = 16; EDGES = [(0, 1), (1, 2), (2, 3)]
PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def word(ops):
    m = np.array([[1.0 + 0j]])
    for q in range(N):
        m = np.kron(m, PAULI[ops.get(q, "I")])
    return m


def mono(ops):
    """Pauli string as (permutation, phase): (P v)[i] = phase[i] * v[perm[i]]"""
    m = word(ops); perm = np.abs(m).argmax(1)
    return perm, m[np.arange(DIM), perm]


ONE = {k: [mono({q: k[1].upper()}) for q in range(N)] for k in ("rx", "ry", "rz")}
ZZ = [mono({a: "Z", b: "Z"}) for a, b in EDGES]
CZ = [np.array([-1.0 if (i >> (N - 1 - a)) & 1 and (i >> (N - 1 - b)) & 1 else 1.0 for i in range(DIM)]) for a, b in EDGES]
GATES = ["rx", "ry", "rz", "rzz", "cz"]                 # a gate is [name, site]; site = qubit or edge


def gen(g):
    return ZZ[g[1]] if g[0] == "rzz" else ONE[g[0]][g[1]]


def hamiltonian(name):
    if name == "TFIM":
        return -sum(word({a: "Z", b: "Z"}) for a, b in EDGES) - sum(word({q: "X"}) for q in range(N))
    if name == "MFIM":
        return -sum(word({a: "Z", b: "Z"}) for a, b in EDGES) - sum(0.9 * word({q: "X"}) + 0.5 * word({q: "Z"}) for q in range(N))
    if name == "XXZ":
        return sum(word({a: "X", b: "X"}) + word({a: "Y", b: "Y"}) + 0.5 * word({a: "Z", b: "Z"}) for a, b in EDGES)
    raise ValueError(name)


def n_par(c): return sum(g[0] != "cz" for g in c)
def n_two(c): return sum(g[0] in ("cz", "rzz") for g in c)


def energy_grad(c, th, H):
    psi = np.zeros(DIM, complex); psi[0] = 1; st = []; k = 0
    for g in c:
        if g[0] == "cz":
            psi = CZ[g[1]] * psi
        else:
            pm, ph = gen(g); psi = np.cos(th[k] / 2) * psi - 1j * np.sin(th[k] / 2) * ph * psi[pm]; k += 1
        st.append(psi)
    lam = H @ psi; E = float((psi.conj() @ lam).real); gr = np.zeros(len(th))
    for i in range(len(c) - 1, -1, -1):
        g = c[i]
        if g[0] == "cz":
            lam = CZ[g[1]] * lam
        else:
            k -= 1; pm, ph = gen(g); gr[k] = (lam.conj() @ (ph * st[i][pm])).imag
            lam = np.cos(th[k] / 2) * lam + 1j * np.sin(th[k] / 2) * ph * lam[pm]
    return E, gr


def depol(rho, e, p):
    a, b = EDGES[e]; t = rho.reshape((2,) * 8)
    tr = np.trace(np.trace(t, axis1=b, axis2=b + N), axis1=a, axis2=a + N - 1)     # trace out the edge
    rest = [q for q in range(N) if q not in (a, b)]
    full = np.einsum("abcd,ij,kl->abcdijkl", tr, np.eye(2) / 2, np.eye(2) / 2)
    src = rest + [q + N for q in rest] + [a, a + N, b, b + N]
    return (1 - p) * rho + p * np.transpose(full, np.argsort(src)).reshape(DIM, DIM)


def noisy_energy(c, th, H, err):
    rho = np.zeros((DIM, DIM), complex); rho[0, 0] = 1; k = 0
    for g in c:
        if g[0] == "cz":
            d = CZ[g[1]]; rho = d[:, None] * rho * d
        else:
            pm, ph = gen(g); co, si = np.cos(th[k] / 2), np.sin(th[k] / 2); k += 1
            rho = co * rho - 1j * si * ph[:, None] * rho[pm]
            rho = co * rho + 1j * si * rho[:, pm] * ph.conj()
        if g[0] in ("cz", "rzz"):
            rho = depol(rho, g[1], err[g[1]])
    return float(np.trace(rho @ H).real)


def optimise(c, H, rng, th0=None, it=60):
    m = n_par(c)
    if m == 0:
        return np.zeros(0)
    x0 = rng.uniform(-0.6, 0.6, m) if th0 is None or len(th0) != m else th0
    return minimize(lambda x: energy_grad(c, x, H), x0, jac=True, method="L-BFGS-B", options={"maxiter": it}).x


def random_gate(rng):
    g = GATES[rng.integers(5)]
    return [g, int(rng.integers(3 if g in ("rzz", "cz") else 4))]


def random_circuit(rng):
    return [random_gate(rng) for _ in range(rng.integers(6, 25))]


def mutate(c, rng):
    c = [list(g) for g in c]
    for _ in range(1 + rng.poisson(1.0)):
        r = rng.random(); i = int(rng.integers(len(c))) if c else 0
        if r < 0.4 or len(c) < 4: c.insert(i, random_gate(rng))
        elif r < 0.65: c.pop(i)
        elif r < 0.85: c[i] = random_gate(rng)
        else:
            j = int(rng.integers(len(c))); c[i], c[j] = c[j], c[i]
    return c[:36]


def crossover(a, b, rng):
    return ([list(g) for g in a[:rng.integers(1, len(a) + 1)]] + [list(g) for g in b[rng.integers(len(b)):]])[:36]


def valid(c):
    """Verifier applied to every proposal, whatever produced it."""
    try:
        return 0 < len(c) <= 36 and all(g[0] in GATES and 0 <= int(g[1]) < (3 if g[0] in ("rzz", "cz") else 4) for g in c)
    except Exception:
        return False


def fixed(kind, d):
    c = []
    if kind == "HEA":
        for _ in range(d):
            c += [["ry", q] for q in range(4)] + [["rz", q] for q in range(4)] + [["cz", e] for e in (0, 2, 1)]
        return c + [["ry", q] for q in range(4)] + [["rz", q] for q in range(4)]
    c = [["ry", q] for q in range(4)]                        # "ISING": layered RZZ + RX + RZ
    for _ in range(d):
        c += [["rzz", e] for e in (0, 2, 1)] + [["rx", q] for q in range(4)] + [["rz", q] for q in range(4)]
    return c


def device_errors(seed):
    """Hidden edge errors: one randomly placed poor coupler."""
    r = np.random.default_rng([seed, 99]); e = r.uniform(0.002, 0.006, 3); e[r.integers(3)] = r.uniform(0.03, 0.06)
    return e


SIGMA = 0.02            # standard error of a device energy estimate (energy units)


def search(name, seed, arm, evals=400, pop=20, proposer=None, device=None, reported=None):
    """device: callable([(circuit, theta)]) -> energies on hardware; reported: mean two-qubit error from calibration."""
    H = hamiltonian(name); E0 = np.linalg.eigvalsh(H)[0]; rng = np.random.default_rng([seed, 5])
    true = device_errors(seed) if device is None else np.full(3, reported); belief = np.full(3, true.mean())   # same average error, no edge detail
    if arm == "oracle": belief = true.copy()
    obs, hist, nd = [], [], 0

    def ev(c, warm=None):
        th = optimise(c, H, rng, warm); return {"c": c, "th": th, "f": noisy_energy(c, th, H, belief)}

    P = sorted((ev(random_circuit(rng)) for _ in range(pop)), key=lambda z: z["f"]); used = pop
    while used < evals:
        kids = []
        if arm == "random":
            kids = [random_circuit(rng) for _ in range(pop)]
        else:
            if proposer is not None:
                kids = [c for c in proposer(P[:4], belief, name) if valid(c)][:pop // 2]
            while len(kids) < pop:
                a = P[min(rng.integers(len(P), size=3))]
                kids.append(mutate(crossover(a["c"], P[min(rng.integers(len(P), size=3))]["c"], rng)
                                   if rng.random() < 0.3 else a["c"], rng))
        kids = [k for k in kids if valid(k)]
        P = sorted(P + [ev(k) for k in kids], key=lambda z: z["f"])
        seen, Q = set(), []
        for z in P:
            key = json.dumps(z["c"])
            if key not in seen: seen.add(key); Q.append(z)
        P = Q[:pop]; used += pop
        if arm == "feedback" and (used // pop) % 4 == 0 and nd < 16:
            pool = [z for z in P if n_two(z["c"])]
            pick = pool[:3] + ([pool[-1]] if len(pool) > 3 else [])
            if device is not None and pick:
                obs += [(z["c"], z["th"], y) for z, y in zip(pick, device([(z["c"], z["th"]) for z in pick]))]; nd += len(pick)
            for z in pick if device is None else []:
                obs.append((z["c"], z["th"], noisy_energy(z["c"], z["th"], H, true) + SIGMA * rng.standard_normal())); nd += 1
            if obs:
                p0 = np.log(np.clip(belief, 1e-3, .1)); prior = np.log(true.mean())
                fun = lambda x: np.r_[[(noisy_energy(c, t, H, np.exp(x)) - y) / SIGMA for c, t, y in obs], (x - prior) / 1.5]
                belief = np.exp(least_squares(fun, p0, bounds=(np.log(1e-4), np.log(.3)), max_nfev=15).x)
                for z in P: z["f"] = noisy_energy(z["c"], z["th"], H, belief)
                P.sort(key=lambda z: z["f"])
        hist.append([used, (noisy_energy(P[0]["c"], P[0]["th"], H, true) - E0) / abs(E0)])
    b = P[0]
    return {"H": name, "seed": seed, "arm": arm, "err": hist[-1][1], "hist": hist, "device_evals": nd,
            "ideal": (energy_grad(b["c"], b["th"], H)[0] - E0) / abs(E0), "two": n_two(b["c"]), "par": n_par(b["c"]),
            "belief": belief.tolist(), "true": true.tolist(), "circuit": b["c"], "theta": b["th"].tolist()}


def baseline(name, seed, kind):
    """Fixed ansatz; depth picked with the true device errors (favours the baseline)."""
    H = hamiltonian(name); E0 = np.linalg.eigvalsh(H)[0]; rng = np.random.default_rng([seed, 6]); true = device_errors(seed); best = None
    for d in (1, 2, 3, 4):
        c = fixed(kind, d); th = min((optimise(c, H, rng, it=200) for _ in range(10)), key=lambda x: energy_grad(c, x, H)[0])
        r = {"H": name, "seed": seed, "arm": kind, "depth": d, "err": (noisy_energy(c, th, H, true) - E0) / abs(E0),
             "ideal": (energy_grad(c, th, H)[0] - E0) / abs(E0), "two": n_two(c), "par": n_par(c), "circuit": c, "theta": th.tolist()}
        if best is None or r["err"] < best["err"]: best = r
    return best


# ---------- circuits ----------
def circuit(c, th):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(N); k = 0
    for g, s in c:
        if g == "cz": qc.cz(*EDGES[s])
        elif g == "rzz": qc.rzz(th[k], *EDGES[s]); k += 1
        else: getattr(qc, g)(th[k], s); k += 1
    return qc


def terms(name):
    """(coefficient, {qubit: pauli})"""
    if name == "XXZ":
        return [(w, {a: p, b: p}) for a, b in EDGES for p, w in (("X", 1), ("Y", 1), ("Z", .5))]
    g, h = (1, 0) if name == "TFIM" else (.9, .5)
    t = [(-1, {a: "Z", b: "Z"}) for a, b in EDGES] + [(-g, {q: "X"}) for q in range(N)]
    return t + [(-h, {q: "Z"}) for q in range(N)] if h else t


def measured(c, th, basis):
    qc = circuit(c, th)
    for q in range(N):
        if basis == "Y": qc.sdg(q)
        if basis in "XY": qc.h(q)
    qc.measure_all(); return qc


def energy_from_counts(name, counts):
    """counts: {'X': {...}, 'Y': {...}, 'Z': {...}}; every term lies in one basis."""
    e = 0.0
    for w, op in terms(name):
        cn = counts[next(iter(op.values()))]; tot = sum(cn.values())
        e += w * sum(v * (-1) ** sum(int(s[::-1][q]) for q in op) for s, v in cn.items()) / tot
    return e


def task(a): return search(*a) if a[2] not in ("HEA", "ISING") else baseline(*a)


if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    jobs = [(h, s, a) for s in range(n) for h in ("TFIM", "MFIM", "XXZ") for a in ("random", "nominal", "feedback", "oracle", "HEA", "ISING")]
    with Pool(4) as pool:
        res = pool.map(task, jobs, chunksize=1)
    json.dump(res, open("../results/simulation.json", "w"))
