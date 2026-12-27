"""Second IBM run (docs/ibm_run_2_plan.md): searches that start from known ansatze, on a chain with a really poor coupler, measured with symmetrised bases.
   python run_known_ibm.py --local     rehearsal on a local model of a Heron device; costs nothing
   python run_known_ibm.py             looks for the chain in every processor of the plan, runs the searches and shows the plan; submits nothing
   python run_known_ibm.py --submit    real run, only after the user has typed the confirmation"""
import argparse, json, os, time
import numpy as np
import discovery as q
import evo
from llmq_common import Ledger, billed_seconds, job_seconds

SHOTS, REP, DUR, SEEDS, TOP, COPIES = 2048, 3, 20e-6, range(8), 2, {"TFIM": 1, "XXZ": 1, "MFIM": 4}; HS = ("TFIM", "XXZ"); BASES = {"TFIM": "XZ", "MFIM": "XZ", "XXZ": "XYZ"}
p = argparse.ArgumentParser(); p.add_argument("--submit", action="store_true"); p.add_argument("--local", action="store_true"); p.add_argument("--backend")
p.add_argument("--cap", type=float, default=175.0, help="hard limit of billed seconds for this experiment"); a = p.parse_args(); mode = "local" if a.local else "qpu"; path = f"../results/known_{mode}.json"
S = json.load(open(path)) if os.path.exists(path) else None


def save():
    with open(path + ".tmp", "w") as f: json.dump(S, f, indent=1)
    os.replace(path + ".tmp", path)


TIERS = ((.025, .10, .006, .04), (.018, .12, .008, .04), (.0125, .15, .010, .05))          # worst coupler between, the other two below, readout below


def chains(target):
    T = target.target; cz = {tuple(sorted(k)): v.error for k, v in T["cz"].items() if v is not None and v.error is not None}; ro = {k[0]: v.error for k, v in T["measure"].items() if v is not None and v.error is not None}; nb = {}
    for x, y in cz: nb.setdefault(x, []).append(y); nb.setdefault(y, []).append(x)
    out = []
    for c in ((w, x, y, z) for x in nb for y in nb[x] for w in nb[x] if w != y for z in nb[y] if z not in (w, x) and w < z):
        e = [float(cz[tuple(sorted(c[i:i + 2]))]) for i in range(3)]; r = [float(ro.get(i, 1)) for i in c]; t = sorted(e)
        for k, (lo, hi, good, rm) in enumerate(TIERS):
            if lo <= t[2] <= hi and t[1] <= good and max(r) < rm: out.append((k, sum(r) + t[0] + t[1], list(c), e, r)); break
    return min(out) if out else None


service = None
if a.local:
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez
    pool = [FakeFez()]
else:
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()                                   # account saved beforehand by the user; never printed
    free = [x for x in service.instances() if str(x.get("plan", "")).lower() == "open"]       # never a paid instance
    if not free: raise SystemExit("NO OPEN PLAN INSTANCE in this account. Nothing was submitted.")
    service = QiskitRuntimeService(instance=free[0]["crn"]); print("Instance:", free[0].get("name"), "| plan: open (free)")
    pool = [service.backend(S["backend"] if S else a.backend)] if S or a.backend else service.backends(operational=True, simulator=False, filters=lambda b: "cz" in b.target.operation_names)
if S is None:
    found = []
    for b in pool:
        k = chains(b); print("  ", b.name, "no chain with a poor coupler" if k is None else f"chain {k[2]}, CZ errors {[f'{100 * x:.2f} %' for x in k[3]]}, readout {[f'{100 * x:.1f} %' for x in k[4]]}, tier {k[0] + 1}", flush=True)
        if k: found.append((k[0], k[1], b.name, k))
    if not found: raise SystemExit("NO CHAIN WITH A POOR COUPLER TODAY. Nothing was submitted.")
    k = min(found)[3]; name = min(found)[2]; S = {"mode": mode, "backend": name, "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "tier": k[0] + 1, "chain": k[2], "cz_error": k[3], "readout_error": k[4], "shots": SHOTS, "circuits": [], "searches": [], "jobs": [], "failed": [], "pending": None}; save()
target = next(b for b in pool if b.name == S["backend"]); backend, name = (AerSimulator.from_backend(target), "local model of " + target.name) if a.local else (target, target.name)
print(f"Processor: {name} | chain {S['chain']} | CZ errors {[f'{100 * x:.2f} %' for x in S['cz_error']]} | readout errors {[f'{100 * x:.1f} %' for x in S['readout_error']]}")
err = np.array(S["cz_error"]); done = {(r["H"], r["arm"], r["seed"]) for r in S["searches"]}


def pack(h, arm, s, r, fit): return {"H": h, "arm": arm, "seed": s, "circuit": r["circuit"], "theta": list(map(float, r["theta"])), "predicted": float(r["err"]), "own_fitness": fit, "ideal": float(r["ideal"]), "two": int(r["two"]), "origin": r.get("origin")}


for h in HS:
    for arm in ("nominal", "device"):
        bel = err if arm == "device" else np.full(3, err.mean())
        for s in SEEDS:
            if (h, arm, s) in done: continue
            r = evo.run(h, s, "oracle" if arm == "device" else "nominal", true=err, known=True); S["searches"].append(pack(h, arm, s, r, evo.noisy(r["circuit"], np.array(r["theta"]), q.hamiltonian(h), bel))); save(); print(f"  {h:5s} {arm:8s} seed {s}  two-qubit gates {r['two']}  error with the reported noise {100 * r['err']:6.2f} %", flush=True)
if not S["circuits"]:
    for h in HS:
        for arm in ("nominal", "device"):                             # the two best different circuits according to the fitness of each arm
            seen, k = set(), 0
            for r in sorted((r for r in S["searches"] if r["H"] == h and r["arm"] == arm), key=lambda r: r["own_fitness"]):
                if json.dumps(r["circuit"]) not in seen and k < TOP: seen.add(json.dumps(r["circuit"])); S["circuits"].append(r); k += 1
        S["circuits"].append(pack(h, "HEA", 0, evo.fixed(h, 0, "HEA", err, (1, 2, 3, 4)), None))
    for arm, kind, dep in (("HEA", "HEA", (1, 2, 3, 4)), ("product", "PRODUCT", None)): S["circuits"].append(pack("MFIM", arm, 0, evo.fixed("MFIM", 0, kind, err, dep), None))
    save()
print("Circuits to measure:")
for c in S["circuits"]: print(f"  {c['H']:5s} {c['arm']:8s} seed {c['seed']}  two-qubit gates {c['two']}  error with the reported noise {100 * c['predicted']:6.2f} %")

from qiskit import QuantumCircuit


def measured(c, th, basis, flip):
    """Rotation to the basis with either sign. The flipped version reads every qubit inverted, so that a small error of the rotation or an asymmetric readout changes sign and cancels in the average."""
    qc = q.circuit(c, th); qc.barrier()
    for i in range(4):
        if basis == "X": qc.ry(np.pi / 2 if flip else -np.pi / 2, i)
        elif basis == "Y": qc.rx(-np.pi / 2 if flip else np.pi / 2, i)
        elif flip: qc.x(i)
    qc.measure_all(); return qc


CI = [((c["H"], c["arm"], c["seed"], b, f, k), measured(c["circuit"], np.array(c["theta"]), b, f)) for k in range(max(COPIES.values())) for c in S["circuits"] for b in BASES[c["H"]] for f in (0, 1) if k < COPIES[c["H"]]]
for k, bit in (("zeros", 0), ("ones", 1)): x = QuantumCircuit(4); [x.x(i) for i in range(4) if bit]; x.measure_all(); CI.append((("readout", k, 0, "Z", 0, 0), x))
COST = job_seconds([(SHOTS, DUR)] * len(CI)); billed = lambda: sum(j["billed_s"] for j in S["jobs"]) + sum(j["billed_s"] for j in S["failed"])
print(f"{REP} jobs of {len(CI)} circuits and {SHOTS} shots. Planned time: {REP * COST:.0f} s. Hard limit: {a.cap:.0f} s. Already billed in this experiment: {billed():.1f} s")
if service:
    try: left = service.usage().get("usage_remaining_seconds")
    except Exception: left = None
    print("Seconds left in the IBM plan:", left if left is not None else "not reported; check the IBM page")
    if left is not None and left < REP * COST - billed(): raise SystemExit("NOT ENOUGH QUOTA. Nothing was submitted.")
    print("Jobs in the queue:", backend.status().pending_jobs)
    if not a.submit: print("PLAN ONLY. Nothing was submitted."); raise SystemExit(0)
LED = Ledger(f"../../ledger_{mode}.json", 600.0)


def score(counts):
    """Relative error of every circuit, corrected with the readout circuits of the same job: symmetrised, direct version only, flipped version only."""
    C = {tuple(k): v for k, v in counts}; f = lambda c: np.array([c.get(format(i, "04b"), 0) for i in range(16)], float); z, o = f(C["readout", "zeros", 0, "Z", 0, 0]), f(C["readout", "ones", 0, "Z", 0, 0]); B = np.array([[i >> k & 1 for i in range(16)] for k in range(4)]); I = np.array([[1.0]])
    for k in range(4): x, y = (z @ B[k]) / z.sum(), (o @ B[k]) / o.sum(); I = np.kron(np.linalg.inv(np.array([[1 - x, 1 - y], [x, y]])), I)
    out = []
    for c in S["circuits"]:
        E0 = float(np.linalg.eigvalsh(q.hamiltonian(c["H"]))[0]); v = [{}, {}]
        for g in (0, 1):
            for b in BASES[c["H"]]: w = I @ sum(f(C[c["H"], c["arm"], c["seed"], b, g, k]) for k in range(COPIES[c["H"]])); v[g][b] = w[::-1] if g else w
        e = lambda d: (q.energy_from_counts(c["H"], {b: {format(i, "04b"): float(x) for i, x in enumerate(w)} for b, w in d.items()}) - E0) / abs(E0)
        out.append([e({b: v[0][b] + v[1][b] for b in v[0]}), e(v[0]), e(v[1])])
    return out


while len(S["jobs"]) < REP:
    k = len(S["jobs"])
    if S["pending"]: w = S["pending"]; jid = w["job_id"]; job = service.job(jid); n2 = w["two_qubit"]; print("  recovering job", jid, flush=True)
    else:
        if billed() + COST > a.cap: raise SystemExit("HARD LIMIT REACHED. This job was not submitted.")
        LED.check(COST); from qiskit import transpile
        isa = [min((transpile(c, target, optimization_level=3, initial_layout=S["chain"], seed_transpiler=s) for s in range(4)), key=lambda x: sum(y.operation.num_qubits == 2 and y.operation.name != "barrier" for y in x.data)) for _, c in CI]; n2 = [int(sum(y.operation.num_qubits == 2 and y.operation.name != "barrier" for y in x.data)) for x in isa]
        for x in isa: assert sorted(x.layout.final_index_layout()) == sorted(S["chain"])
        if a.local: jid, job = "local", backend.run(isa, shots=SHOTS, seed_simulator=k).result()
        else:
            from qiskit_ibm_runtime import SamplerV2
            sampler = SamplerV2(mode=backend); o = sampler.options; o.dynamical_decoupling.enable = True; o.dynamical_decoupling.sequence_type = "XpXm"; o.max_execution_time = int(1.5 * COST + 20)
            job = sampler.run([(c,) for c in isa], shots=SHOTS); jid = job.job_id(); S["pending"] = {"job_id": jid, "two_qubit": n2}; save(); print("  job", jid, "in the queue", flush=True)
    try:
        if a.local: C, sec = [job.get_counts(i) for i in range(len(CI))], COST
        else: C = [r.join_data().get_counts() for r in job.result()]; sec = billed_seconds(job, COST)
    except Exception as e:
        try: status = str(job.status())
        except Exception: status = "unknown"
        if any(x in status.upper() for x in ("ERROR", "CANCEL")):
            sec = billed_seconds(job, COST, 20); LED.add(jid, COST, sec, "QuantumDiscovery known FAILED"); S["failed"].append({"job_id": jid, "status": status, "error": str(e)[:300], "billed_s": sec}); S["pending"] = None; save(); raise SystemExit(f"JOB FAILED ({status}): {str(e)[:300]}")
        raise SystemExit(f"CONNECTION LOST ({type(e).__name__}). The job is saved; run again to recover it.")
    LED.add(jid, COST, sec, f"QuantumDiscovery known {k + 1}"); S["pending"] = None; cn = [[list(key), {s.replace(" ", ""): int(v) for s, v in c.items()}] for (key, _), c in zip(CI, C)]
    S["jobs"].append({"job_id": jid, "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "planned_s": COST, "billed_s": sec, "two_qubit": n2, "counts": cn}); save(); print(f"job {k + 1} of {REP}: {sec:.1f} s billed, total {billed():.1f} s", flush=True)
    for c, (r0, r1, r2) in zip(S["circuits"], score(cn)): print(f"   {c['H']:5s} {c['arm']:8s} seed {c['seed']}  two-qubit gates {c['two']}  measured error {100 * r0:6.2f} %  (direct {100 * r1:6.2f} %, flipped {100 * r2:6.2f} %; reported noise {100 * c['predicted']:6.2f} %)", flush=True)
print(f"FINISHED. Billed: {billed():.1f} s", flush=True)
