"""Figures and tables of the main experiment. Reads results/analysis_llm.json, analysis_placebo.json, llm_runs.jsonl and controls.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
A = json.load(open("../results/analysis_llm.json")); PB = json.load(open("../results/analysis_placebo.json")); HS = ("TFIM", "MFIM", "XXZ"); M = ["qwen3:8b", "deepseek-r1:8b", "gpt-oss:20b"]; ND = 20
R = {(r["arm"], r["H"], r["seed"]): r for r in [*map(json.loads, open("../results/llm_runs.jsonl")), *json.load(open("../results/controls.json"))]}
FIG, TAB = "../manuscript/figures/", "../manuscript/tables/"; FIGS = {}; EX = {}; rng = np.random.default_rng(2026); IX = rng.integers(ND, size=(10000, ND)); bs = lambda x: np.percentile(np.asarray(x)[IX].mean(1), [2.5, 97.5])
AR = ["random", "PRODUCT", "ISING", "HEA", "nominal", "mutation", "informed", "oracle"] + M
NM = {"random": "random search", "PRODUCT": "product state", "ISING": "Ising (best depth)", "HEA": "HEA (best depth)", "nominal": "evolution, nominal", "mutation": "evolution, feedback", "informed": "evolution, informed", "oracle": "evolution, oracle", M[0]: "LLM, Qwen3 8B", M[1]: "LLM, DeepSeek-R1 8B", M[2]: "LLM, GPT-OSS 20B"}
SH = {M[0]: "Qwen3 8B", M[1]: "DeepSeek-R1 8B", M[2]: "GPT-OSS 20B"}
CO = {"random": "0.55", "PRODUCT": "0.55", "ISING": "#CC79A7", "HEA": "#B87400", "nominal": "#009E73", "mutation": "#0072B2", "informed": "#3B9BCB", "oracle": "0.2", M[0]: "#D55E00", M[1]: "#8C510A", M[2]: "#6A3D9A"}
def save(f, n): f.savefig(FIG + n + ".pdf"); FIGS[n] = f
def letter(ax, s, dx=-.14): ax.text(dx, 1.05, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
def f2(v, d=2): return f"${round(float(v), d) + 0.0:.{d}f}$"
def iv(m, c, d=2): return f"{f2(m, d)} [{f2(c[0], d)}, {f2(c[1], d)}]"
err = lambda a, h: 100 * np.array([R[a, h, s]["err"] for s in range(ND)])

# final error
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.5), layout="constrained", sharey=True); y = np.arange(len(AR))[::-1]; r = np.random.default_rng(1)
for ax, h, l in zip(axs, HS, "abc"):
    for i, a in zip(y, AR):
        v = err(a, h); c = bs(v); ax.scatter(v, i + .12 + r.uniform(-.17, .17, ND), s=7, color=CO[a], alpha=.55, lw=0); ax.errorbar(v.mean(), i - .28, xerr=[[v.mean() - c[0]], [c[1] - v.mean()]], fmt="D", ms=4, color=CO[a], mec="0.1", mew=.5, capsize=2, ecolor="0.1")
    ax.set_title(h); ax.set_xlabel("Relative energy error (%)"); ax.grid(axis="x", color="0.92"); ax.set_axisbelow(True); letter(ax, l, -.1); ax.axhline(2.5, color="0.6", lw=.7, ls=":")
    ax.set_xlim(*{"TFIM": (0, 14), "MFIM": (0, 8), "XXZ": (0, 24)}[h]); assert max(err(a, h).max() for a in AR if (a, h) != ("PRODUCT", "XXZ")) < ax.get_xlim()[1], h
    if h == "XXZ": ax.text(23.6, y[1], "44.7, off scale →", ha="right", va="center", fontsize=8)
axs[0].set_yticks(y, [NM[a] for a in AR]); save(fig, "fig3_error")

# search curves
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained")
for ax, h, l in zip(axs, HS, "abc"):
    for a, ls in (("random", ":"), ("nominal", "--"), ("mutation", "-"), ("oracle", "-."), (M[0], "-"), (M[1], "--"), (M[2], ":")):
        z = [R[a, h, s]["hist"] for s in range(ND)]; ax.plot([x[0] for x in z[0]], 100 * np.mean([[e for _, e in x] for x in z], 0), ls=ls, color=CO[a], lw=1.6, label=NM[a])
    ax.set_yscale("log"); ax.set_title(h); ax.set_xlabel("Candidates evaluated"); t = {"TFIM": [4, 6, 10, 20], "MFIM": [.3, 1, 3, 10], "XXZ": [8, 10, 20, 40]}[h]; ax.set_yticks(t, map(str, t)); ax.minorticks_off(); letter(ax, l)
axs[0].set_ylabel("Mean relative error (%)"); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4); save(fig, "fig4_search")

# attribution
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained", width_ratios=[1, 1.15]); ax = axs[0]; w = .26
for k, (n, f, c, ht) in enumerate((("requested proposal of the model", lambda a: a["wins_llm"] / a["asked"], "#D55E00", ""), ("new and valid proposal", lambda a: a["wins_llm"] / a["new"], "#F0B48A", "//"), ("random mutation", lambda a: a["wins_mutation"] / a["n_mutation"], "#0072B2", ""))):
    v = [100 * f(A["attribution"][m]) for m in M]; ax.bar(np.arange(3) + (k - 1) * w, v, w * .92, color=c, hatch=ht, edgecolor="white" if not ht else "#8A3D00", lw=.6, label=n)
ax.set_xticks(range(3), ["Qwen3\n8B", "DeepSeek-R1\n8B", "GPT-OSS\n20B"]); ax.set_ylabel("Offspring that improve the\nbest circuit (%)"); ax.set_ylim(0, 8.8); ax.legend(loc="upper right"); letter(ax, "a", -.2)
ax = axs[1]
for i, m in enumerate(M + ["placebo"]):
    k = 3 - i; P = PB["models"][m]; x = 100 * P["mean"]; c = CO.get(m, "0.35")
    if m in M: t = 100 * np.array(A["attribution"][m]["theorem"]); ax.plot(t, [k + .24] * 2, color="0.6", lw=2.2)
    t = 100 * np.array(P["interval"]); ax.plot(t, [k] * 2, color=c, lw=2.2); ax.plot(x, k, "D", color=c, ms=5, mec="0.1", mew=.5)
    if m in M: t = 100 * np.array(A["attribution"][m]["bootstrap"]); ax.plot(t, [k - .24] * 2, color="0.2", lw=2.2, ls=(0, (1.2, .6)))
ax.axvline(0, color="0.4", lw=.8, ls="--"); ax.set_yticks([3, 2, 1, 0], [*SH.values(), "placebo\n(mutations)"]); ax.set_ylim(-.6, 3.6); ax.set_xlabel("Advantage of the labelled operator (percentage points)")
ax.legend([plt.Line2D([], [], color="0.6", lw=2.2), plt.Line2D([], [], color=CO[M[0]], lw=2.2), plt.Line2D([], [], color="0.2", lw=2.2, ls=(0, (1.2, .6)))], ["Theorem 3", "Theorem 4", "bootstrap"], loc="lower left", fontsize=7.5); ax.set_xlim(-9.5, 3.2); letter(ax, "b", -.22); save(fig, "fig5_attribution")

# causal test
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained", width_ratios=[1.25, 1]); ax = axs[0]
for i, m in enumerate(M):
    e = A["exchange"][m]
    for j, (a, b, mk) in enumerate(((e["poor_as_is"], e["poor_shown_good"], "o"), (e["good_as_is"], e["good_shown_poor"], "s"))): ax.plot([i - .17, i + .17], [100 * a, 100 * b], "-", color=CO[m], lw=1.2); ax.plot(i - .17, 100 * a, mk, color=CO[m], ms=6); ax.plot(i + .17, 100 * b, mk, color="white", mec=CO[m], mew=1.4, ms=6)
ax.set_xticks(range(3), SH.values()); ax.set_ylim(0, 60); ax.set_xlim(-.5, 2.5); ax.set_ylabel("Two-qubit gates on\nthe coupler (%)"); g = "0.3"
fig.legend([plt.Line2D([], [], marker="o", ls="", color=g), plt.Line2D([], [], marker="o", ls="", mfc="white", mec=g), plt.Line2D([], [], marker="s", ls="", color=g), plt.Line2D([], [], marker="s", ls="", mfc="white", mec=g)], ["worst coupler, true data", "worst coupler, shown as best", "best coupler, true data", "best coupler, shown as worst"], loc="outside lower center", ncols=4, fontsize=7.5, columnspacing=1.2); letter(ax, "a")
ax = axs[1]
for i, m in enumerate(M): e = A["exchange"][m]; ax.errorbar(100 * e["shift"], 3 - i, xerr=[[100 * (e["shift"] - e["ci"][0])], [100 * (e["ci"][1] - e["shift"])]], fmt="D", color=CO[m], mec="0.1", mew=.5, ms=5, capsize=3)
ax.plot(100 * A["informed_shift"], 0, "D", color=CO["informed"], mec="0.1", mew=.5, ms=5); ax.axvline(0, color="0.4", lw=.8, ls="--"); ax.set_yticks([3, 2, 1, 0], [*SH.values(), "informed rule"]); ax.set_ylim(-.5, 3.5); ax.set_xlabel("Response to the exchange\n(percentage points)"); ax.set_xlim(-6, 60); letter(ax, "b", -.4); save(fig, "fig6_exchange")

# Shapley decomposition
SA = ["HEA", "ISING", "nominal", "mutation", "informed", "oracle"] + M; fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained", sharey=True); y = np.arange(len(SA))[::-1]; P3 = (("structure", "#BDBDBD", ""), ("two good couplers", "#7FB8DA", "//"), ("poor coupler", "#C8502B", ""))
for ax, h, l in zip(axs, ("TFIM", "XXZ"), "ab"):
    V = np.array([A["shapley"][f"{h}|{a}"][:3] for a in SA]); L = np.zeros(len(SA))
    for j, (n, c, ht) in enumerate(P3): ax.barh(y, V[:, j], left=L, color=c, hatch=ht, edgecolor="white", height=.72, lw=.5); L += V[:, j]
    ax.set_title(h); ax.set_xlabel("Contribution to the error (points of $|E_0|$)"); letter(ax, l, -.08)
axs[0].set_yticks(y, [NM[a] for a in SA]); fig.legend([Patch(fc=c, hatch=t, ec="white") for _, c, t in P3], [n for n, _, _ in P3], loc="outside lower center", ncols=3); save(fig, "fig7_shapley")

# tables
def gates(r): j = int(np.argmax(r["true"])); t = [g[1] for g in r["circuit"] if g[0] in ("cz", "rzz")]; return sum(e != j for e in t), sum(e == j for e in t)
with open(TAB + "tab_main.tex", "w") as f:
    for k, h in enumerate(HS):
        for a in AR: t = A["table"][f"{h}|{a}"]; f.write((h if a == AR[0] else "") + f" & {NM[a]} & {iv(t['err'], t['ci'])} & {t['ideal']:.2f} & {t['two']:.1f} & {t['par']:.1f}\\\\\n")
        if k < 2: f.write("\\midrule\n")
p3 = lambda p: "$<$0.001" if p < .001 else f"{p:.3f}"
with open(TAB + "tab_controls.tex", "w") as f:
    N = {"mutation-random": "feedback $-$ random", "mutation-nominal": "feedback $-$ nominal", "mutation-HEA": "feedback $-$ HEA", "mutation-ISING": "feedback $-$ Ising", "informed-mutation": "informed $-$ feedback", "mutation-oracle": "feedback $-$ oracle"}
    for k, n in N.items(): f.write(n + " & " + " & ".join(f"{iv(A['controls'][f'{k}|{h}']['mean'], A['controls'][f'{k}|{h}']['ci'])} & {p3(A['controls'][f'{k}|{h}']['holm'])}" for h in HS) + "\\\\\n")
with open(TAB + "tab_attr.tex", "w") as f:
    for m in M:
        a = A["attribution"][m]; f.write(f"{SH[m]} & {100 * a['parsed'] / a['asked']:.1f} & {100 * a['new'] / a['asked']:.1f} & {100 * a['wins_llm'] / a['asked']:.2f} & {100 * a['wins_mutation'] / a['n_mutation']:.2f} & {iv(100 * a['mean'], 100 * np.array(a['theorem']))} & {iv(100 * a['mean'], 100 * np.array(PB['models'][m]['interval']))} & {iv(100 * a['mean'], 100 * np.array(a['bootstrap']))}\\\\\n")
with open(TAB + "tab_final.tex", "w") as f:
    for m in M: f.write(f"{SH[m]} & " + " & ".join(f"{iv(A['final'][f'{m}|{h}']['mean'], A['final'][f'{m}|{h}']['ci'])} & {p3(A['final'][f'{m}|{h}']['holm'])}" for h in HS) + f" & {iv(A['pooled'][m]['mean'], A['pooled'][m]['ci'])}\\\\\n")
with open(TAB + "tab_shapley.tex", "w") as f:
    for k, h in enumerate(HS):
        for a in ["random"] + SA: v = A["shapley"][f"{h}|{a}"]; g = np.mean([gates(R[a, h, s]) for s in range(ND)], 0); f.write((h if a == "random" else "") + f" & {NM[a]} & {v[0]:.2f} & {v[1]:.2f} & {v[2]:.2f} & {g[0]:.1f} & {g[1]:.1f}\\\\\n")
        if k < 2: f.write("\\midrule\n")
with open(TAB + "tab_speed.tex", "w") as f:
    for m in M:
        for n in (100, 200): f.write((SH[m] if n == 100 else "") + f" & {n} & " + " & ".join(iv(A["speed"][f"{m}|{h}|{n}"]["mean"], A["speed"][f"{m}|{h}|{n}"]["ci"]) for h in HS) + "\\\\\n")
with open(TAB + "tab_informed.tex", "w") as f:
    for m in M: f.write(f"{SH[m]} & " + " & ".join(iv(A["final_informed"][f"{m}|{h}"]["mean"], A["final_informed"][f"{m}|{h}"]["ci"]) for h in HS) + "\\\\\n")
with open(TAB + "tab_byH.tex", "w") as f:
    for m in M: a = A["attribution"][m]; f.write(f"{SH[m]} & " + " & ".join(iv(100 * v[0], 100 * np.array(v[1:])) for v in [*(a["by_H"][h] for h in HS), a["early"], a["late"]]) + "\\\\\n")
with open(TAB + "tab_exchange.tex", "w") as f:
    for m in M: e = A["exchange"][m]; i = A["idea"][m]; f.write(f"{SH[m]} & {e['n']} & {100 * e['poor_as_is']:.1f} & {100 * e['poor_shown_good']:.1f} & {100 * e['good_as_is']:.1f} & {100 * e['good_shown_poor']:.1f} & {iv(100 * e['shift'], 100 * np.array(e['ci']), 1)} & {p3(e['p'])}\\\\\n")
with open(TAB + "tab_idea.tex", "w") as f:
    for m in M: i = A["idea"][m]; f.write(f"{SH[m]} & {i['mentions']} & {i['not']} & {100 * i['share_mention']:.1f} & {100 * i['share_not']:.1f} & {iv(100 * i['difference'], 100 * np.array(i['ci']), 1)}\\\\\n")
# conditional on a new valid proposal (exploratory), size of the proposals
for m in M:
    d = [[] for _ in range(ND)]; L, T, RZ = [], [], []
    for s in range(ND):
        for h in HS:
            for g in R[m, h, s]["generations"]:
                if g["new"]: d[s].append(g["wins_llm"] / g["new"] - g["wins_mutation"] / g["n_mutation"])
                for c in g["llm"]: L.append(len(c)); T.append(sum(x[0] in ("cz", "rzz") for x in c)); RZ.append(sum(x[0] == "rzz" for x in c))
    v = 100 * np.array([np.mean(x) for x in d]); print(m, "conditional on new", v.mean().round(2), bs(v).round(2), "generations", sum(map(len, d)), "gates", np.mean(L).round(1), "two-qubit", np.mean(T).round(2), "rzz", np.mean(RZ).round(2)); EX[m] = {"cond": [v.mean(), *bs(v)], "gates": np.mean(L), "two": np.mean(T), "rzz": np.mean(RZ)}
for h in ("TFIM", "XXZ"):
    for a, b in (("mutation", "nominal"), ("informed", "nominal"), ("oracle", "nominal"), ("informed", "HEA"), (M[1], "HEA")): d = err(a, h) - err(b, h); print(h, a, b, d.mean().round(2), bs(d).round(2))
n2 = {a: np.mean([gates(R[a, "XXZ", s]) for s in range(ND)], 0).round(2).tolist() for a in SA}; print(n2)
json.dump(EX, open("../results/analysis_extra.json", "w"))
