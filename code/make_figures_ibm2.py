"""Figure and tables of the search from known ansatze and of the second IBM run. Reads results/analysis_known.json and analysis_ibm2.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
O = json.load(open("../results/analysis_ibm2.json")); K = json.load(open("../results/analysis_known.json")); C = O["circuits"]; FIG, TAB = "../manuscript/figures/", "../manuscript/tables/"; FIGS = {}
CO = {"nominal": "#009E73", "device": "#0072B2", "HEA": "#B87400", "product": "0.45"}; MK = {"nominal": "o", "device": "s", "HEA": "D", "product": "X"}; NM = {"nominal": "evolution, mean error", "device": "evolution, coupler errors", "HEA": "HEA", "product": "product state"}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained", width_ratios=[1, 1, 1.1])
for ax, h, l in zip(axs, ("TFIM", "XXZ"), "ab"):
    for i, a in enumerate(("nominal", "device", "HEA")):
        r = [c for c in C if c["H"] == h and c["arm"] == a]; x = i + (np.arange(len(r)) - (len(r) - 1) / 2) * .3; ax.errorbar(x, [c["cor"] for c in r], [1.96 * c["se"] for c in r], fmt=MK[a], color=CO[a], ms=5, capsize=2, lw=1, label=NM[a] if l == "a" else None); ax.plot(x, [100 * c["predicted"] for c in r], "_", color="0.45", ms=8, mew=1.4)
    ax.set_title(h); ax.set_xticks(range(3), ["mean\nerror", "coupler\nerrors", "HEA"]); ax.set_xlim(-.6, 2.6); ax.set_ylim(0, 22); ax.text(-.2, 1.05, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
axs[0].set_ylabel("Measured relative error (%)"); ax = axs[2]; V = {(z[0], z[1]): z for z in O["variants"]}
for i, a in enumerate(("HEA", "product")):
    c = next(c for c in C if c["H"] == "MFIM" and c["arm"] == a); s = V["MFIM", a][4] / np.sqrt(2)
    ax.errorbar([i - .25], [c["direct"]], [1.96 * s], fmt="^", color="#CC79A7", ms=5, capsize=2, lw=1, label="direct rotation" if i == 0 else None); ax.errorbar([i], [c["flipped"]], [1.96 * s], fmt="v", color="#6A3D9A", ms=5, capsize=2, lw=1, label="opposite rotation" if i == 0 else None); ax.errorbar([i + .25], [c["cor"]], [1.96 * c["se"]], fmt=MK[a], color=CO[a], ms=5.5, capsize=2, lw=1, label=NM[a] + " (average)" if a == "product" else None)
ax.axhline(0, color="0.4", lw=.8, ls="--"); ax.text(1.55, .15, "", fontsize=7); ax.set_title("MFIM"); ax.set_xticks([0, 1], ["HEA", "product state"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(-3, 10); ax.text(-.2, 1.05, "c", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = ax.get_legend_handles_labels(); fig.legend([*h1, *h2, plt.Line2D([], [], marker="_", ls="", color="0.45", ms=8, mew=1.4)], [*l1, *l2, "predicted from reported errors"], loc="outside lower center", ncols=3); fig.savefig(FIG + "fig9_kingston.pdf"); FIGS["fig9_kingston"] = fig
f2 = lambda v: f"${round(float(v), 2) + 0.0:.2f}$"; iv = lambda m, c: f"{f2(m)} [{f2(c[0])}, {f2(c[1])}]"; p3 = lambda p: "$<$0.001" if p < .001 else f"{p:.3f}"
with open(TAB + "tab_known.tex", "w") as f:
    for a in ("nominal", "feedback", "oracle"): f.write(a + " & " + " & ".join(iv(K["table"][f"{h}|{a}"]["err"], K["table"][f"{h}|{a}"]["ci"]) for h in ("TFIM", "MFIM", "XXZ")) + "\\\\\n")
    f.write("\\midrule\n")
    for k, n in (("random start", "feedback, known $-$ random start"), ("HEA", "feedback, known start $-$ HEA")): f.write(n + " & " + " & ".join(iv(K["primary"][f"{k}|{h}"]["mean"], K["primary"][f"{k}|{h}"]["ci"]) for h in ("TFIM", "MFIM", "XXZ")) + "\\\\\n" + "\\quad adjusted $p$ & " + " & ".join(p3(K["primary"][f"{k}|{h}"]["holm"]) for h in ("TFIM", "MFIM", "XXZ")) + "\\\\\n")
    f.write("feedback $-$ nominal, known start & " + " & ".join(iv(K["secondary"][f"feedback-nominal|{h}"]["mean"], K["secondary"][f"feedback-nominal|{h}"]["ci"]) for h in ("TFIM", "MFIM", "XXZ")) + "\\\\\n")
with open(TAB + "tab_kingston.tex", "w") as f:
    for i, c in enumerate(C):
        first = i == 0 or C[i - 1]["H"] != c["H"]
        if first and i: f.write("\\midrule\n")
        f.write((c["H"] if first else "") + f" & {NM[c['arm']]} & {'/'.join(map(str, c['gates']))} & {c['cz']} & {f2(100 * c['ideal'])} & {f2(100 * c['predicted'])} & {f2(c['direct'])} & {f2(c['flipped'])} & ${c['cor']:.2f}\\pm{c['se']:.2f}$\\\\\n")
