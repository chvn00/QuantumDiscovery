"""Circuits found by the search, measured on an IBM processor. The search uses the errors that IBM reports for the chosen chain; it runs on this computer.
   python run_evo_ibm.py --local [--no-llm]   rehearsal on a local model of a Heron device; costs nothing
   python run_evo_ibm.py                      chooses the chain, runs the searches and shows the plan; submits nothing
   python run_evo_ibm.py --submit             real run, only after the user has typed the confirmation"""
import argparse, json, os, time
import numpy as np
import discovery as q
import evo
from llmq_common import Ledger, billed_seconds, job_seconds

SHOTS, REP, DUR, SEEDS = 4096, 2, 20e-6, (0, 1, 2); HS = ("TFIM", "XXZ", "MFIM"); BASES = {"TFIM": "XZ", "MFIM": "XZ", "XXZ": "XYZ"}
p = argparse.ArgumentParser(); p.add_argument("--submit", action="store_true"); p.add_argument("--local", action="store_true"); p.add_argument("--no-llm", action="store_true"); p.add_argument("--backend"); p.add_argument("--model", default="deepseek-r1:8b")
p.add_argument("--cap", type=float, default=210.0, help="hard limit of billed seconds for this experiment"); a = p.parse_args(); mode = "local" if a.local else "qpu"; path = f"../results/evo_{mode}.json"
S = json.load(open(path)) if os.path.exists(path) else None


def save():
    with open(path + ".tmp", "w") as f: json.dump(S, f, indent=1)
    os.replace(path + ".tmp", path)


service = None
if a.local:
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez
    target = FakeFez(); backend, name = AerSimulator.from_backend(target), "local model of ibm_fez"
else:
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()                                   # account saved beforehand by the user; never printed
    free = [x for x in service.instances() if str(x.get("plan", "")).lower() == "open"]       # never a paid instance
    if not free: raise SystemExit("NO OPEN PLAN INSTANCE in this account. Nothing was submitted.")
    service = QiskitRuntimeService(instance=free[0]["crn"]); print("Instance:", free[0].get("name"), "| plan: open (free)")
    if S or a.backend: backend = service.backend(S["backend"] if S else a.backend)
    else: backend = service.least_busy(operational=True, simulator=False, filters=lambda b: "cz" in b.target.operation_names)
    target, name = backend, backend.name


def choose():
    """Chain of four qubits with two good couplers and a poor one, as the simulated devices, and the smallest readout error among those."""
    T = target.target; cz = {tuple(sorted(k)): v.error for k, v in T["cz"].items() if v is not None and v.error is not None}; ro = {k[0]: v.error for k, v in T["measure"].items() if v is not None and v.error is not None}; nb = {}
    for x, y in cz: nb.setdefault(x, []).append(y); nb.setdefault(y, []).append(x)
    C = [(w, x, y, z) for x in nb for y in nb[x] for w in nb[x] if w != y for z in nb[y] if z not in (w, x) and w < z]; best = None
    for lo, hi, good in ((.02, .06, .004), (.012, .08, .005), (.008, .12, .008)):
        K = [c for c in C if (lambda e: lo <= e[2] <= hi and e[1] <= good)(sorted(cz[tuple(sorted(c[i:i + 2]))] for i in range(3))) and all(ro.get(i, 1) < .03 for i in c)]
        if K: best = min(K, key=lambda c: sum(ro[i] for i in c)); break
    if best is None: raise SystemExit("No chain with one poor coupler today. Nothing was submitted.")
    return list(best), [float(cz[tuple(sorted(best[i:i + 2]))]) for i in range(3)], [float(ro[i]) for i in best]


if S is None:
    ch, e, ro = choose(); S = {"mode": mode, "backend": name, "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "chain": ch, "cz_error": e, "readout_error": ro, "shots": SHOTS, "model": None if a.no_llm else a.model, "circuits": [], "jobs": [], "failed": [], "pending": None}; save()
print(f"Processor: {name} | chain {S['chain']} | CZ errors {[f'{100 * x:.2f} %' for x in S['cz_error']]} | readout errors {[f'{100 * x:.1f} %' for x in S['readout_error']]}")
err = np.array(S["cz_error"]); have = {(c["H"], c["arm"], c["seed"]) for c in S["circuits"]}; op = None if S["model"] is None else evo.Operator(S["model"], f"evo_{mode}")


def add(h, arm, s, r): S["circuits"].append({"H": h, "arm": arm, "seed": s, "circuit": r["circuit"], "theta": list(map(float, r["theta"])), "predicted": float(r["err"]), "ideal": float(r["ideal"]), "two": int(r["two"])}); save(); print(f"  {h:5s} {arm:9s} seed {s}  two-qubit gates {r['two']}  error with the reported noise {100 * r['err']:6.2f} %", flush=True)


for h in HS:
    for s in SEEDS if h != "MFIM" else (0,):
        for arm in ("nominal", "device", "llm") if h != "MFIM" else ("device",):
            if (h, arm, s) in have or (arm == "llm" and op is None): continue
            add(h, arm, s, evo.run(h, s, "nominal" if arm == "nominal" else "oracle", op if arm == "llm" else None, true=err))
    for arm, kind, dep in (("HEA", "HEA", (1, 2, 3, 4)), ("product", "PRODUCT", None)):
        if (h, arm, 0) not in have: add(h, arm, 0, evo.fixed(h, 0, kind, err, dep))

from qiskit import QuantumCircuit
CI = [((c["H"], c["arm"], c["seed"], b), q.measured(c["circuit"], np.array(c["theta"]), b)) for c in S["circuits"] for b in BASES[c["H"]]]
for k, bit in (("zeros", 0), ("ones", 1)): x = QuantumCircuit(4); [x.x(i) for i in range(4) if bit]; x.measure_all(); CI.append((("readout", k, 0, "Z"), x))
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
    """Energies of every circuit, raw and corrected with the readout circuits of the same job."""
    C = {tuple(k): v for k, v in counts}; f = lambda c: np.array([c.get(format(i, "04b"), 0) for i in range(16)], float); z, o = f(C["readout", "zeros", 0, "Z"]), f(C["readout", "ones", 0, "Z"]); B = np.array([[i >> k & 1 for i in range(16)] for k in range(4)])
    A = [np.array([[1 - (z @ B[k]) / z.sum(), 1 - (o @ B[k]) / o.sum()], [(z @ B[k]) / z.sum(), (o @ B[k]) / o.sum()]]) for k in range(4)]; I = np.array([[1.0]])
    for k in range(4): I = np.kron(np.linalg.inv(A[k]), I)
    out = []
    for c in S["circuits"]:
        k = lambda b: C[c["H"], c["arm"], c["seed"], b]; cor = {b: {format(i, "04b"): float(v) for i, v in enumerate(I @ f(k(b)))} for b in BASES[c["H"]]}; E0 = float(np.linalg.eigvalsh(q.hamiltonian(c["H"]))[0])
        out.append([(q.energy_from_counts(c["H"], {b: x[b] for b in BASES[c["H"]]}) - E0) / abs(E0) for x in ({b: k(b) for b in BASES[c["H"]]}, cor)])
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
            sec = billed_seconds(job, COST, 20); LED.add(jid, COST, sec, "QuantumDiscovery FAILED"); S["failed"].append({"job_id": jid, "status": status, "error": str(e)[:300], "billed_s": sec}); S["pending"] = None; save(); raise SystemExit(f"JOB FAILED ({status}): {str(e)[:300]}")
        raise SystemExit(f"CONNECTION LOST ({type(e).__name__}). The job is saved; run again to recover it.")
    LED.add(jid, COST, sec, f"QuantumDiscovery {k + 1}"); S["pending"] = None; cn = [[list(key), {s.replace(" ", ""): int(v) for s, v in c.items()}] for (key, _), c in zip(CI, C)]
    S["jobs"].append({"job_id": jid, "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "planned_s": COST, "billed_s": sec, "two_qubit": n2, "counts": cn}); save(); print(f"job {k + 1} of {REP}: {sec:.1f} s billed, total {billed():.1f} s", flush=True)
    for c, (r0, r1) in zip(S["circuits"], score(cn)): print(f"   {c['H']:5s} {c['arm']:8s} seed {c['seed']}  two-qubit gates {c['two']}  measured error {100 * r0:6.2f} %, corrected {100 * r1:6.2f} %  (reported noise {100 * c['predicted']:6.2f} %)", flush=True)
print(f"FINISHED. Billed: {billed():.1f} s", flush=True)
