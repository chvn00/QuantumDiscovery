"""Figure and tables of the IBM run. Reads results/analysis_ibm.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
O = json.load(open("../results/analysis_ibm.json")); C = O["circuits"]; FIG, TAB = "../manuscript/figures/", "../manuscript/tables/"; FIGS = {}
CO = {"nominal": "#009E73", "device": "#0072B2", "llm": "#8C510A", "HEA": "#B87400", "product": "0.45"}; MK = {"nominal": "o", "device": "s", "llm": "^", "HEA": "D", "product": "X"}; NM = {"nominal": "evolution, mean error", "device": "evolution, coupler errors", "llm": "LLM, DeepSeek-R1 8B", "HEA": "HEA", "product": "product state"}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained", width_ratios=[1, 1, 1.25])
for ax, h, l in zip(axs, ("TFIM", "XXZ"), "ab"):
    for i, a in enumerate(("nominal", "device", "llm", "HEA")):
        r = [c for c in C if c["H"] == h and c["arm"] == a]; x = i + (np.arange(len(r)) - (len(r) - 1) / 2) * .22; ax.errorbar(x, [c["cor"] for c in r], [1.96 * c["se"] for c in r], fmt=MK[a], color=CO[a], ms=5, capsize=2, lw=1)
        ax.plot([i - .36, i + .36], [np.mean([c["cor"] for c in r])] * 2, color="0.2", lw=1.3); ax.plot(x, [100 * c["predicted"] for c in r], "_", color="0.45", ms=7, mew=1.4)
    ax.set_title(h); ax.set_xticks(range(4), ["mean\nerror", "coupler\nerrors", "LLM", "HEA"]); ax.set_ylim(0, 10); ax.text(-.2, 1.05, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
axs[0].set_ylabel("Measured relative error (%)"); ax = axs[2]
for a in CO:
    r = [c for c in C if c["arm"] == a and not (c["H"] == "XXZ" and a == "product")]; ax.errorbar([c["cz"] for c in r], [c["cor"] - 100 * c["predicted"] for c in r], [1.96 * c["se"] for c in r], fmt=MK[a], color=CO[a], ms=4.5, capsize=0, lw=.7, label=NM[a])
ax.axhline(0, color="0.4", lw=.8, ls="--"); ax.set_xlabel("CZ gates executed"); ax.set_ylabel("Measured minus predicted\nerror (points)"); ax.text(-.2, 1.05, "c", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
H, L = ax.get_legend_handles_labels(); fig.legend([*H, plt.Line2D([], [], marker="_", ls="", color="0.45", ms=7, mew=1.4)], [*L, "predicted from reported errors"], loc="outside lower center", ncols=3); fig.savefig(FIG + "fig8_heron.pdf"); FIGS["fig8_heron"] = fig
f2 = lambda v: f"${round(float(v), 2) + 0.0:.2f}$"
with open(TAB + "tab_heron_pairs.tex", "w") as f:
    for k, n in (("device-nominal", "coupler errors $-$ mean error"), ("llm-device", "LLM $-$ coupler errors"), ("llm-nominal", "LLM $-$ mean error")):
        p = O["pairs"][k + "|corrected"]; r = O["pairs"][k + "|raw"]; f.write(f"{n} & {f2(np.mean(p['d'][:3]))} & {f2(np.mean(p['d'][3:]))} & {f2(p['mean'])} [{f2(p['boot'][0])}, {f2(p['boot'][1])}] & {p['p']:.2f} & {f2(r['mean'])}\\\\\n")
    f.write("\\midrule\n")
    for a, n in (("nominal", "mean error $-$ HEA"), ("device", "coupler errors $-$ HEA"), ("llm", "LLM $-$ HEA")): u, v = O["hea"][f"TFIM|{a}|corrected"], O["hea"][f"XXZ|{a}|corrected"]; f.write(f"{n} & ${u[0]:.2f}\\pm{u[1]:.2f}$ & ${v[0]:.2f}\\pm{v[1]:.2f}$ & & &\\\\\n")
with open(TAB + "tab_heron_all.tex", "w") as f:
    for i, c in enumerate(C):
        first = i == 0 or C[i - 1]["H"] != c["H"]
        if first and i: f.write("\\midrule\n")
        f.write((c["H"] if first else "") + f" & {NM[c['arm']]} & {c['seed'] if c['arm'] in ('nominal', 'device', 'llm') else '--'} & {c['cz']} & {f2(100 * c['ideal'])} & {f2(100 * c['predicted'])} & {f2(c['raw'])} & {f2(c['jobs'][0])} & {f2(c['jobs'][1])} & ${round(c['cor'], 2):.2f}\\pm{c['se']:.2f}$\\\\\n")
