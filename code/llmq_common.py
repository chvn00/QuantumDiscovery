"""Shared layer: local LLM client (Ollama), QPU-time ledger, IBM Runtime access.
Nothing here submits a quantum job unless the caller passes submit=True."""
import json, os, time, urllib.request

OVERHEAD_S = 2.0        # IBM guide: ~2 s per sub-job
REP_DELAY_S = 250e-6    # IBM guide: default rep_delay on most backends


def job_seconds(pubs):
    """pubs: list of (shots, circuit_seconds). Estimated QPU seconds of one job."""
    return OVERHEAD_S + sum(s * (REP_DELAY_S + d) for s, d in pubs)


def extract_json(text):
    """Last complete JSON object outside a reasoning block, or None."""
    text = text.split("</think>")[-1]
    dec, best = json.JSONDecoder(), None
    k = text.find("{")
    while k >= 0:
        try:
            obj, n = dec.raw_decode(text[k:])
            best, k = (obj if isinstance(obj, dict) else best), text.find("{", k + n)
        except json.JSONDecodeError:
            k = text.find("{", k + 1)
    return best


class Ollama:
    """JSON client. Each model is probed once and uses the first mode that returns valid JSON:
    json    constrained output, least reasoning the model accepts
    closed  DeepSeek-R1 only: raw prompt whose reasoning block is already closed, because the model
            keeps reasoning when think=false and exhausts its token limit without answering
    free    unconstrained output, least reasoning, JSON extracted from the text
    reason  unconstrained output with reasoning (slow)
    Every exchange is logged for reproducibility."""
    MODES = {}

    def __init__(self, model, log, url="http://localhost:11434", temperature=0.7, seed=0, num_ctx=12288):
        self.model, self.log, self.url = model, log, url
        self.temperature, self.seed, self.calls, self.num_ctx = temperature, seed, 0, num_ctx
        if model not in Ollama.MODES:
            Ollama.MODES[model] = self._probe()
        self.mode, self.think = Ollama.MODES[model]

    def _post(self, path, body, timeout=900):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def _lowest_thinking(self):
        """False, a level name, or None when the model has no reasoning switch."""
        info = self._post("/api/show", {"model": self.model})
        values = (info.get("thinking") or {}).get("values")
        if values:
            return False if False in values else ("low" if "low" in values else values[0])
        if "thinking" in (info.get("capabilities") or []):           # older Ollama versions
            return "low" if self.model.startswith("gpt-oss") else False
        return None

    def _probe(self):
        low = self._lowest_thinking()
        modes = [("json", low), ("free", low), ("reason", True if low is False else low)]
        if self.model.startswith("deepseek-r1"):
            modes = [("closed", False), modes[2]]
        for mode, think in modes:
            t0 = time.time()
            r = self._call("Answer with JSON only.", 'Return {"batch": ["train32@1024", "ramsey40@256"], "reason": "<max 10 words>"}', mode, think, "probe")
            ok = isinstance(r, dict) and isinstance(r.get("batch"), list)
            print(f"  {self.model}: mode {mode}, think={think}: {'ok' if ok else 'no valid JSON'} in {time.time() - t0:.0f} s", flush=True)
            if ok:
                return mode, think
        raise RuntimeError(f"{self.model} returned no valid JSON in any mode")

    def _call(self, system, user, mode, think, role):
        limit = {"json": 1500, "closed": 1000, "free": 2000, "reason": 6000}[mode]
        body = {"model": self.model, "stream": False, "keep_alive": "30m",
                "options": {"temperature": self.temperature, "seed": self.seed + self.calls, "num_ctx": self.num_ctx, "num_predict": limit},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if mode == "json":
            body["format"] = "json"
        if think is not None:
            body["think"] = think
        path = "/api/chat"
        if mode == "closed":
            path = "/api/generate"
            body = {k: body[k] for k in ("model", "stream", "keep_alive", "options")}
            body["options"]["stop"] = ["<\uff5cend\u2581of\u2581sentence\uff5c>", "<\uff5cUser\uff5c>"]
            body.update(raw=True, prompt=f"<\uff5cbegin\u2581of\u2581sentence\uff5c>{system}<\uff5cUser\uff5c>{user}<\uff5cAssistant\uff5c><think>\n\n</think>\n\n{{")
        self.calls += 1
        t0, ans, err = time.time(), {}, None
        try:
            ans = self._post(path, body)
        except OSError as e:                                         # server or time-out: logged
            err = str(e)
        msg = {"content": "{" + ans.get("response", "")} if mode == "closed" else ans.get("message") or {}
        parsed = extract_json(msg.get("content", ""))
        with open(self.log, "a") as f:
            f.write(json.dumps({"model": self.model, "role": role, "mode": mode, "think": think, "seed": body["options"]["seed"],
                                "system": system, "user": user, "raw": msg.get("content", ""), "thinking": msg.get("thinking"),
                                "valid_json": parsed is not None, "error": err, "done_reason": ans.get("done_reason"),
                                "seconds": time.time() - t0, "tokens_in": ans.get("prompt_eval_count"), "tokens_out": ans.get("eval_count")}) + "\n")
        return parsed

    def ask(self, system, user, retries=1, role="agent"):
        for _ in range(retries + 1):
            r = self._call(system, user, self.mode, self.think, role)
            if r is not None:
                return r
        return None


class Ledger:
    """Refuses a job that would exceed the QPU-second budget."""
    def __init__(self, path, budget_s):
        self.path, self.budget = path, budget_s
        self.rows = json.load(open(path)) if os.path.exists(path) else []

    def used(self):
        return sum(r["charged_s"] for r in self.rows)

    def check(self, est):
        if self.used() + est > self.budget:
            raise RuntimeError(f"QPU budget: used {self.used():.1f} s + {est:.1f} s > {self.budget} s")

    def add(self, job_id, est, actual, label):
        self.rows.append({"job_id": job_id, "label": label, "estimated_s": est,
                          "charged_s": actual if actual is not None else est})
        json.dump(self.rows, open(self.path, "w"), indent=1)


def get_backend(submit, name=None, fractional=False):
    """submit=False returns a noisy local model of a Heron device; True returns the real QPU."""
    if submit:
        from qiskit_ibm_runtime import QiskitRuntimeService
        s = QiskitRuntimeService()      # account saved beforehand by the user
        name = name or s.least_busy(operational=True, simulator=False).name
        return s.backend(name, use_fractional_gates=fractional)  # fractional: native RZZ on Heron
    from qiskit_ibm_runtime.fake_provider import FakeFez
    from qiskit_aer import AerSimulator
    return AerSimulator.from_backend(FakeFez())


def billed_seconds(job, planned, wait=60):
    """Seconds charged by IBM. The service reports 0 for a while after a job ends, so a zero is never trusted: the planned cost is used instead."""
    t = time.time()
    while True:
        try: x = float(job.metrics()["usage"]["quantum_seconds"])
        except Exception: x = 0.0
        if x > 0: return x
        if time.time() - t > wait: return float(planned)
        time.sleep(5)


def run_counts(backend, circuits, shots, submit, ledger, label, level=3, layouts=None):
    """Run measured circuits as ONE job (the Open Plan has no sessions). shots: int or list."""
    from qiskit import transpile
    shots = [shots] * len(circuits) if isinstance(shots, int) else [int(s) for s in shots]
    layouts = layouts or [None] * len(circuits)
    isa = [transpile(c, backend, optimization_level=level, seed_transpiler=7, initial_layout=l)
           for c, l in zip(circuits, layouts)]
    est = job_seconds([(s, 100e-6) for s in shots])
    ledger.check(est)
    if not submit:
        out = [None] * len(isa)
        for s in sorted(set(shots)):                          # one simulator call per shot number
            idx = [i for i, x in enumerate(shots) if x == s]
            res = backend.run([isa[i] for i in idx], shots=s, seed_simulator=7).result()
            for m, i in enumerate(idx):
                out[i] = res.get_counts(m)
        ledger.add("local-model", est, None, label)
        return out, isa
    from qiskit_ibm_runtime import SamplerV2
    job = SamplerV2(mode=backend).run([(c, None, s) for c, s in zip(isa, shots)])
    print("job", job.job_id(), "estimated QPU s:", round(est, 1), flush=True)
    res = job.result()
    actual = billed_seconds(job, est)
    ledger.add(job.job_id(), est, actual, label)
    return [r.join_data().get_counts() for r in res], isa


def two_qubit_count(circ):
    return sum(1 for x in circ.data if x.operation.num_qubits == 2 and x.operation.name != "barrier")
