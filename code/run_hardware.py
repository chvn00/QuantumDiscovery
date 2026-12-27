"""Measure the circuits found in simulation, or close the loop. Without --submit: local model of a Heron device.
   python run_hardware.py --seed 0                      final circuits of every arm
   python run_hardware.py --loop --H TFIM               evolution fed by device energies (4 jobs)"""
import argparse, json
import numpy as np
import discovery as q
from llmq_common import Ledger, get_backend, run_counts, two_qubit_count

p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, default=0); p.add_argument("--H", nargs="+", default=["TFIM", "MFIM", "XXZ"])
p.add_argument("--shots", type=int, default=4096); p.add_argument("--loop", action="store_true"); p.add_argument("--chain", type=int, nargs=4, help="physical qubits")
p.add_argument("--submit", action="store_true"); p.add_argument("--backend")
p.add_argument("--fractional", action="store_true", help="native RZZ gates, only with --submit"); a = p.parse_args()
mode = "qpu" if a.submit else "local"; bk = get_backend(a.submit, a.backend, a.fractional); led = Ledger(f"../../ledger_{mode}.json", 600.0)
cz = {frozenset(k): v.error for k, v in bk.target["cz"].items() if v is not None and v.error}
if a.chain is None:                                           # best path of four by reported CZ error
    nb = {}
    for k in cz:
        x, y = k; nb.setdefault(x, []).append(y); nb.setdefault(y, []).append(x)
    P = [(w, x, y, z) for x in nb for y in nb[x] for w in nb[x] if w != y for z in nb[y] if z not in (w, x)]
    a.chain = list(min(P, key=lambda c: sum(cz[frozenset(c[i:i + 2])] for i in range(3))))
rep = float(np.mean([cz[frozenset(a.chain[i:i + 2])] for i in range(3)]))


def device(name, pairs, label):
    B = "XYZ" if name == "XXZ" else "XZ"; qc = [q.measured(c, t, b) for c, t in pairs for b in B]
    cn, isa = run_counts(bk, qc, a.shots, a.submit, led, label, 1, [a.chain] * len(qc)); n = len(B)
    return [q.energy_from_counts(name, dict(zip(B, cn[i * n:(i + 1) * n]))) for i in range(len(pairs))], [two_qubit_count(isa[i * n]) for i in range(len(pairs))]


out = []
for h in a.H:
    E0 = float(np.linalg.eigvalsh(q.hamiltonian(h))[0])
    if a.loop:
        found = [q.search(h, a.seed, "feedback", device=lambda x: device(h, x, "loop")[0], reported=rep), q.search(h, a.seed, "nominal", device=lambda x: None, reported=rep)]
        found[0]["arm"], found[1]["arm"] = "hardware-loop", "nominal"
        found += [q.baseline(h, a.seed, k) for k in ("HEA", "ISING")]
    else:
        found = [r for r in json.load(open("../results/simulation.json")) if r["seed"] == a.seed and r["H"] == h and r["arm"] != "oracle"]
    E, n2 = device(h, [(r["circuit"], np.array(r["theta"])) for r in found], "final")
    for r, e, n in zip(found, E, n2):
        out.append({"H": h, "seed": a.seed, "arm": r["arm"], "energy": e, "exact": E0, "err": (e - E0) / abs(E0), "ideal": r["ideal"], "two_qubit": n, "circuit": r["circuit"], "theta": r["theta"]})
        print(h, r["arm"], "relative error", round(out[-1]["err"], 4), "2q gates", n, flush=True)
json.dump({"mode": mode, "backend": getattr(bk, "name", str(bk)), "chain": a.chain, "loop": a.loop, "rows": out}, open(f"../results/hardware_{mode}{'_loop' if a.loop else ''}.json", "w"))
print("chain", a.chain, "ledger", round(led.used(), 1), "s")
