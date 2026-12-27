"""Second experiment of QuantumDiscovery: evolution with an LLM operator, with the origin of every offspring recorded.
   python evo.py --controls 20                                       arms without language model (random, mutation, informed, oracle, fixed)
   python evo.py --pilot --models qwen3:8b deepseek-r1:8b gpt-oss:20b   two devices (100, 101), eight generations
   python evo.py --llm 20 --models ...                               final run, devices 0 to 19
Answers of the models are stored as they arrive, so the program can be stopped and started again."""
import argparse, json, os, re, time
import numpy as np
import discovery as q
from scipy.optimize import least_squares

NAMES = ("TFIM", "MFIM", "XXZ"); POP, EVALS, ASK, SIGMA = 20, 400, 5, q.SIGMA
PAIR = ["01", "12", "23"]; TOKEN = re.compile(r"(rzz|cz)\(?(01|12|23)\)?|(rx|ry|rz)\(?([0-3])\)?")
HTEXT = {"TFIM": "H = -(Z0Z1 + Z1Z2 + Z2Z3) - (X0 + X1 + X2 + X3)", "MFIM": "H = -(Z0Z1 + Z1Z2 + Z2Z3) - 0.9 (X0 + X1 + X2 + X3) - 0.5 (Z0 + Z1 + Z2 + Z3)",
         "XXZ": "H = X0X1 + Y0Y1 + 0.5 Z0Z1 + X1X2 + Y1Y2 + 0.5 Z1Z2 + X2X3 + Y2Y3 + 0.5 Z2Z3"}


def noisy(c, th, H, err):
    """Energy with depolarising errors; an RZZ gate is compiled into two CZ gates, so its error is 1-(1-p)^2."""
    rho = np.zeros((q.DIM, q.DIM), complex); rho[0, 0] = 1; k = 0
    for g, s in c:
        if g == "cz": d = q.CZ[s]; rho = d[:, None] * rho * d
        else:
            pm, ph = q.gen((g, s)); co, si = np.cos(th[k] / 2), np.sin(th[k] / 2); k += 1
            rho = co * rho - 1j * si * ph[:, None] * rho[pm]; rho = co * rho + 1j * si * rho[:, pm] * ph.conj()
        if g in ("cz", "rzz"): rho = q.depol(rho, s, err[s] if g == "cz" else 1 - (1 - err[s]) ** 2)
    return float(np.trace(rho @ H).real)


def text(c): return " ".join(g + (PAIR[s] if g in ("rzz", "cz") else str(s)) for g, s in c)


def parse(x):
    """Circuit from text, or None. Everything that is not a gate or a separator makes it invalid."""
    if isinstance(x, list): x = " ".join(map(str, x))
    if not isinstance(x, str): return None
    x = re.sub(r"(?<=[a-z])[ _](?=\d)|(?<=\d)[-_](?=\d)", "", x.lower()); c = [[m[1] or m[3], PAIR.index(m[2]) if m[1] else int(m[4])] for m in TOKEN.finditer(x)]
    return c if q.valid(c) and not re.sub(r"[\s,;|]+", "", TOKEN.sub("", x)) else None


SYSTEM = ("You design quantum circuits for a noisy processor with four qubits in a line. Goal: the lowest energy of H on the processor. Rotation angles are optimised automatically, so give only gates. "
          "Allowed gates: rx0 to rx3, ry0 to ry3, rz0 to rz3, and the two-qubit gates cz01, cz12, cz23, rzz01, rzz12, rzz23. The initial state is |0000>. Two-qubit gates add noise; an rzz gate costs two cz gates. "
          f'At most 36 gates per circuit. Answer with JSON only: {{"idea": "<at most 20 words>", "circuits": ["<gates separated by spaces>", ... {ASK} circuits]}}')


def prompt(name, best, belief, E):
    r = [f"Hamiltonian: {HTEXT[name]}", "Estimated error of a cz gate: " + ", ".join(f"coupler {p}: {100 * b:.2f}%" for p, b in zip(PAIR, belief)), "Best circuits so far, with their estimated energy on the processor:"]
    return "\n".join(r + [f"{i + 1}. energy {e:.4f}: {text(c)}" for i, (c, e) in enumerate(zip(best, E))] + [f"Propose {ASK} new circuits, different from these, that could reach a lower energy."])


class Operator:
    """Language-model operator with stored answers."""
    def __init__(self, model, tag, client=None):
        self.model, self.path = model, f"../results/{tag}_answers.jsonl"; self.client = client; self.A = {}
        if os.path.exists(self.path):
            for l in open(self.path):
                try: r = json.loads(l)
                except json.JSONDecodeError: continue
                self.A[tuple(r["key"])] = r

    def __call__(self, key, user):
        key = (self.model, *key)
        if key not in self.A:
            if self.client is None: from llmq_common import Ollama; self.client = Ollama(self.model, self.path.replace("answers", "log"), temperature=0.7)
            name, seed, g, kind = key[1:]; self.client.seed = 100000 * NAMES.index(name) + 1000 * seed + 10 * g + (5 if kind != "search" else 0); self.client.calls = 0; t = time.time(); r = None
            for wait in (0, 30, 120):                                  # the server may be restarting; a malformed answer is not repeated more than once
                time.sleep(wait); r = self.client.ask(SYSTEM, user, retries=1, role=kind)
                if r is not None or self.alive(): break
            else: raise SystemExit("Ollama does not answer. Start the program again to continue.")
            self.A[key] = {"key": key, "answer": r, "s": round(time.time() - t, 2)}
            if os.path.exists(self.path) and not open(self.path, "rb").read()[-1:] == b"\n": open(self.path, "a").write("\n")
            with open(self.path, "a") as f: f.write(json.dumps(self.A[key]) + "\n")
        return self.A[key]["answer"], self.A[key]["s"]

    def alive(self):
        try: self.client._post("/api/show", {"model": self.model}, 20); return True
        except OSError: return False


def informed_gate(rng, belief):
    """Random gate whose two-qubit version prefers couplers with small estimated error: device knowledge without a language model."""
    g = q.random_gate(rng)
    if g[0] in ("rzz", "cz"): w = 1 / np.maximum(belief, 1e-3); g[1] = int(rng.choice(3, p=w / w.sum()))
    return g


def mutate(c, rng, gate):
    c = [list(g) for g in c]
    for _ in range(1 + rng.poisson(1.0)):
        r = rng.random(); i = int(rng.integers(len(c))) if c else 0
        if r < 0.4 or len(c) < 4: c.insert(i, gate())
        elif r < 0.65: c.pop(i)
        elif r < 0.85: c[i] = gate()
        else: j = int(rng.integers(len(c))); c[i], c[j] = c[j], c[i]
    return c[:36]


def run(name, seed, arm, op=None, evals=EVALS, probes=(), true=None, known=False):
    """arm: random, nominal, mutation, informed, oracle or llm. In llm, ASK offspring of each generation come from the model and the rest from mutation.
    placebo: mutation in which ASK offspring of each generation are labelled as if a model had proposed them. true: known device errors (IBM experiment).
    known: the initial population holds the fixed ansatze, each optimised from ten starts that count as ten evaluations."""
    H = q.hamiltonian(name); E0 = np.linalg.eigvalsh(H)[0]; true = q.device_errors(seed) if true is None else np.asarray(true, float); belief = true.copy() if arm == "oracle" else np.full(3, true.mean())
    r0, r1, r2, r3 = (np.random.default_rng([seed, NAMES.index(name), s]) for s in (1, 2, 3, 4)); obs, hist, G, nd = [], [], [], 0; t0 = time.time()

    def ev(c, origin, line): th = q.optimise(c, H, r1); return {"c": c, "th": th, "f": noisy(c, th, H, belief), "o": origin, "line": line}

    S = []
    for kind, d in ((("HEA", 0), ("HEA", 1), ("HEA", 2), ("ISING", 1), ("ISING", 2)) if known else ()):
        c = q.fixed(kind, d); th = min((q.optimise(c, H, r1) for _ in range(10)), key=lambda x: q.energy_grad(c, x, H)[0]); S.append({"c": c, "th": th, "f": noisy(c, th, H, belief), "o": f"{kind}{d}", "line": 1})
    used, g = 10 * len(S) + (10 if known else POP), 0; P = sorted(S + [ev(q.random_circuit(r0), "start", 0) for _ in range(10 if known else POP)], key=lambda z: z["f"])
    while used < evals:
        g += 1; base = P[0]["f"]; known = {json.dumps(z["c"]) for z in P}; kids, rec = [], {"g": g, "belief": belief.tolist()}
        gate = (lambda: informed_gate(r2, belief)) if arm == "informed" else (lambda: q.random_gate(r2))
        if op is not None:
            u = prompt(name, [z["c"] for z in P[:4]], belief, [z["f"] for z in P[:4]]); a, s = op((name, seed, g, "search"), u); L = (a or {}).get("circuits"); L = L[:ASK] if isinstance(L, list) else []
            C = [parse(x) for x in L]; ok = []
            for c in C:
                k = json.dumps(c)
                if c is not None and k not in known: known.add(k); ok.append(c)
            kids += [(c, "llm", 1) for c in ok]; rec.update(asked=ASK, returned=len(L), parsed=sum(c is not None for c in C), new=len(ok), idea=str((a or {}).get("idea"))[:300], seconds=s, llm=ok)
            if g in probes:                                            # same question with the errors of the best and the worst coupler exchanged; the answer is not used
                b = belief.copy(); i, j = b.argmin(), b.argmax(); b[[i, j]] = b[[j, i]]; a, s = op((name, seed, g, "exchanged"), prompt(name, [z["c"] for z in P[:4]], b, [z["f"] for z in P[:4]]))
                rec["exchanged"] = {"belief": b.tolist(), "llm": [c for c in map(parse, ((a or {}).get("circuits") or [])[:ASK] if isinstance((a or {}).get("circuits"), list) else []) if c], "seconds": s}
        while len(kids) < POP:
            if arm == "random": kids.append((q.random_circuit(r2), "random", 0)); continue
            i = min(r2.integers(len(P), size=3)); j = min(r2.integers(len(P), size=3)); cross = r2.random() < 0.3
            c = mutate(q.crossover(P[i]["c"], P[j]["c"], r2) if cross else P[i]["c"], r2, gate); k = json.dumps(c)
            if q.valid(c) and k not in known: known.add(k); kids.append((c, "mutation", max(P[i]["line"], P[j]["line"]) if cross else P[i]["line"]))
        if arm == "placebo": kids = [(c, "llm", 1) if i < ASK else (c, o, l) for i, (c, o, l) in enumerate(kids)]
        K = [ev(*k) for k in kids]; used += POP
        for o in {k["o"] for k in K}: rec[f"wins_{o}"] = int(sum(z["o"] == o and z["f"] < base - 1e-9 for z in K)); rec[f"n_{o}"] = int(sum(z["o"] == o for z in K)); rec[f"best_{o}"] = float(min(z["f"] for z in K if z["o"] == o) - base)
        P = sorted(P + K, key=lambda z: z["f"])[:POP]; rec["survive_llm"] = sum(z["o"] == "llm" for z in P); rec["line_llm"] = sum(z["line"] for z in P)
        if arm in ("mutation", "informed", "llm", "placebo") and g % 4 == 3 and nd < 16:
            pool = [z for z in P if q.n_two(z["c"])]; pick = pool[:3] + ([pool[-1]] if len(pool) > 3 else [])
            for z in pick: obs.append((z["c"], z["th"], noisy(z["c"], z["th"], H, true) + SIGMA * r3.standard_normal())); nd += 1
            if obs:
                prior = np.log(true.mean()); fun = lambda x: np.r_[[(noisy(c, t, H, np.exp(x)) - y) / SIGMA for c, t, y in obs], (x - prior) / 1.5]
                belief = np.exp(least_squares(fun, np.log(np.clip(belief, 1e-3, .1)), bounds=(np.log(1e-4), np.log(.3)), max_nfev=15).x)
                for z in P: z["f"] = noisy(z["c"], z["th"], H, belief)
                P.sort(key=lambda z: z["f"])
        G.append(rec); hist.append([used, (noisy(P[0]["c"], P[0]["th"], H, true) - E0) / abs(E0)])
    b = P[0]; return {"H": name, "seed": seed, "arm": arm if op is None else op.model, "err": hist[-1][1], "hist": hist, "device_evals": nd, "ideal": (q.energy_grad(b["c"], b["th"], H)[0] - E0) / abs(E0), "two": q.n_two(b["c"]), "par": q.n_par(b["c"]),
                      "origin": b["o"], "llm_line": b["line"], "belief": belief.tolist(), "true": true.tolist(), "circuit": b["c"], "theta": b["th"].tolist(), "generations": G, "s": round(time.time() - t0, 1)}


def fixed(name, seed, kind, true=None, depths=None):
    """Fixed ansatz at its best depth, zero included, chosen with the true errors (favours the reference)."""
    H = q.hamiltonian(name); E0 = np.linalg.eigvalsh(H)[0]; r = np.random.default_rng([seed, 6]); true = q.device_errors(seed) if true is None else np.asarray(true, float); best = None
    for d in depths or ((0,) if kind == "PRODUCT" else (0, 1, 2, 3, 4)):
        c = q.fixed("HEA" if kind == "PRODUCT" else kind, d); th = min((q.optimise(c, H, r, it=200) for _ in range(10)), key=lambda x: q.energy_grad(c, x, H)[0])
        z = {"H": name, "seed": seed, "arm": kind, "depth": d, "err": (noisy(c, th, H, true) - E0) / abs(E0), "ideal": (q.energy_grad(c, th, H)[0] - E0) / abs(E0), "two": q.n_two(c), "par": q.n_par(c), "true": true.tolist(), "circuit": c, "theta": th.tolist()}
        if best is None or z["err"] < best["err"]: best = z
    return best


def task(a): return fixed(*a) if a[2] in ("HEA", "ISING", "PRODUCT") else run(*a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--controls", type=int); p.add_argument("--llm", type=int); p.add_argument("--pilot", action="store_true"); p.add_argument("--models", nargs="+", default=[]); a = p.parse_args()
    if a.controls:
        from multiprocessing import Pool
        with Pool(os.cpu_count()) as pool: R = pool.map(task, [(h, s, m) for s in range(a.controls) for h in NAMES for m in ("random", "nominal", "mutation", "informed", "oracle", "HEA", "ISING", "PRODUCT")], chunksize=1)
        json.dump(R, open("../results/controls.json", "w"))
        for h in NAMES:
            for m in ("random", "nominal", "mutation", "informed", "oracle", "HEA", "ISING", "PRODUCT"): z = [r for r in R if r["H"] == h and r["arm"] == m]; print(h, f"{m:9s}", f"error {100 * np.mean([r['err'] for r in z]):6.2f} %  noiseless {100 * np.mean([r['ideal'] for r in z]):6.2f} %  two-qubit gates {np.mean([r['two'] for r in z]):.2f}")
    elif a.pilot or a.llm:
        tag = "pilot" if a.pilot else "llm"; out = f"../results/{tag}_runs.jsonl"; S = (100, 101) if a.pilot else range(a.llm); ev = 180 if a.pilot else EVALS; pr = (4, 7) if a.pilot else (5, 10, 15)
        done = {(r["arm"], r["H"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); n = len(a.models) * len(S) * 3; k = 0; t0 = time.time(); fresh = 0
        for m in a.models:
            op = Operator(m, tag)
            for s in S:
                for h in NAMES:
                    k += 1
                    if (m, h, s) in done: continue
                    r = run(h, s, "llm", op, ev, pr); fresh += 1; open(out, "a").write(json.dumps(r) + "\n"); g = r["generations"]
                    print(f"{time.strftime('%H:%M')}  {k}/{n}  {m:15s} {h:5s} device {s:3d}  error {100 * r['err']:6.2f} %  valid {sum(x['parsed'] for x in g)}/{sum(x['asked'] for x in g)}, new {sum(x['new'] for x in g)}, improvements {sum(x.get('wins_llm', 0) for x in g)} (mutation {sum(x.get('wins_mutation', 0) for x in g)}/{sum(x.get('n_mutation', 0) for x in g)})  about {(time.time() - t0) / fresh * (n - k) / 60:.0f} min left", flush=True)
        print("END", k, "runs")
