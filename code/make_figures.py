import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import wilcoxon

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
HERE = os.path.dirname(os.path.abspath(__file__)); RES = HERE + "/../results/"; FIG = HERE + "/../manuscript/figures/"; TAB = HERE + "/../manuscript/tables/"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
rng = np.random.default_rng(0); FIGS = {}


def ci(x):
    x = np.asarray(x, float); b = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def holm(p):
    o = np.argsort(p); m = 0; out = np.empty(len(p))
    for i, j in enumerate(o): m = max(m, min(1, (len(p) - i) * p[j])); out[j] = m
    return out


def ptex(p):
    if p >= 0.001: return f"{p:.3f}"
    e = int(np.floor(np.log10(p))); return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"


def num(x, d=3): return f"${x:.{d}f}$"
def iv(c, d=3): return f"{num(c[0], d)} [{num(c[1], d)}, {num(c[2], d)}]"


def save(fig, name):
    fig.savefig(FIG + name + ".pdf"); FIGS[name] = fig


def letter(ax, s, dx=-0.16): ax.text(dx, 1.05, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def boxes(ax, B, arrows, fs=8.5):
    """B: name -> (x, y, w, h, title, text, colour); arrows: ((x0, y0), (x1, y1), label, label position)"""
    ax.axis("off")
    for x, y, w, h, t, s, c in B.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=c, ec="0.35", lw=0.8))
        ax.text(x + w / 2, y + h - 0.16, t, ha="center", va="top", fontsize=fs + 0.5, fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.36) / 2, s, ha="center", va="center", fontsize=fs - 0.5, linespacing=1.25)
    for a, b, l, p in arrows:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="0.2", shrinkA=0, shrinkB=0))
        if l: ax.text(*p, l, ha="center", va="center", fontsize=fs - 1, color="0.25")


R = json.load(open(RES + "simulation.json")); HS = ["TFIM", "MFIM", "XXZ"]; AR = ["random", "HEA", "ISING", "nominal", "feedback", "oracle"]
NM = {"random": "random search", "HEA": "HEA (best depth)", "ISING": "Ising (best depth)", "nominal": "evolution, nominal", "feedback": "evolution, feedback", "oracle": "evolution, oracle"}
CO = {"random": "0.6", "HEA": "#E69F00", "ISING": "#CC79A7", "nominal": "#009E73", "feedback": "#0072B2", "oracle": "0.2"}
def get(h, a, k="err"): return np.array([r[k] for r in sorted((r for r in R if r["H"] == h and r["arm"] == a), key=lambda r: r["seed"])])

fig, ax = plt.subplots(figsize=(7.0, 2.75)); ax.set(xlim=(0, 14), ylim=(0, 5.5))
B = {"a": (0, 3.0, 4.0, 2.3, "Mutation", "random operators or\nLLM proposals from the\nbest circuits", "#DCEBF7"),
     "b": (5.0, 3.0, 4.0, 2.3, "Verifier and optimiser", "valid gates and couplers;\nangles by exact gradients", "#F3F3F3"),
     "c": (10.0, 3.0, 4.0, 2.3, "Noisy fitness", "energy with the estimated\nerror of each coupler", "#F3F3F3"),
     "d": (10.0, 0.0, 4.0, 1.9, "Device", "hidden simulated device\nor Heron processor", "#E3F3EC"),
     "e": (3.0, 0.0, 6.0, 1.9, "Belief on coupler errors", "fitted to up to 16 measured energies", "#F3F3F3")}
boxes(ax, B, [((4, 4.15), (5, 4.15), "", 0), ((9, 4.15), (10, 4.15), "", 0), ((12.9, 3), (12.9, 1.9), "", 0), ((10, .95), (9, .95), "", 0), ((8.6, 1.9), (10.4, 3.0), "", 0),
              ((10.0, 3.25), (9.0, 3.25), "", 0), ((5.0, 3.25), (4.0, 3.25), "", 0)])
save(fig, "fig1_loop")

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained", sharey=True); r = np.random.default_rng(1); y = np.arange(len(AR))[::-1]
for ax, h, l in zip(axs, HS, "abc"):
    for i, a in zip(y, AR):
        v = 100 * get(h, a); ax.scatter(v, i + r.uniform(-.2, .2, len(v)), s=8, color=CO[a], alpha=.55, lw=0); c = ci(v)
        ax.errorbar(c[0], i - .33, xerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt="D", ms=4.5, color=CO[a], mec="0.1", mew=.5, capsize=2, ecolor="0.1")
    ax.set_title(h); ax.set_xlabel("Relative energy error (%)"); ax.set_xlim(left=0); ax.grid(axis="x", color="0.92"); ax.set_axisbelow(True); letter(ax, l, -.13)
axs[0].set_yticks(y, [NM[a] for a in AR]); save(fig, "fig2_error")

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), layout="constrained"); ax = axs[0]
for a, ls in (("random", ":"), ("nominal", "--"), ("feedback", "-"), ("oracle", "-.")):
    H = np.mean([[100 * x[1] for x in r["hist"]] for r in R if r["arm"] == a], 0); X = [x[0] for x in next(r for r in R if r["arm"] == a)["hist"]]
    ax.plot(X, H, ls=ls, color=CO[a], lw=1.8, label=NM[a])
ax.set_yscale("log"); ax.set_yticks([3, 5, 10, 20], ["3", "5", "10", "20"]); ax.minorticks_off(); ax.set_xlabel("Candidates evaluated"); ax.set_ylabel("Mean relative error on\nhidden device (%)"); ax.legend(); letter(ax, "a")
ax = axs[1]; t = np.array([r["true"] for r in R if r["arm"] == "feedback"]).ravel(); b = np.array([r["belief"] for r in R if r["arm"] == "feedback"]).ravel()
ax.scatter(100 * t, 100 * b, s=10, color=CO["feedback"], alpha=.5, lw=0); z = [.1, 10]; ax.plot(z, z, color="0.5", lw=1, ls="--"); ax.set(xscale="log", yscale="log", xlim=(.15, 8), ylim=(.007, 10))
ax.set_xticks([.2, .5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"]); ax.set_yticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"]); ax.minorticks_off(); ax.set_xlabel("True coupler error (%)"); ax.set_ylabel("Estimated coupler error (%)"); letter(ax, "b")
save(fig, "fig3_learning")

with open(TAB + "tab_arms.tex", "w") as f:
    for k, h in enumerate(HS):
        for a in AR: f.write((f"{h}" if a == AR[0] else "") + f" & {NM[a]} & {iv(ci(100 * get(h, a)), 2)} & {100 * get(h, a, 'ideal').mean():.2f} & {get(h, a, 'two').mean():.1f} & {get(h, a, 'par').mean():.1f}\\\\\n")
        if k < 2: f.write("\\midrule\n")
CP = [("feedback", "nominal"), ("feedback", "oracle"), ("feedback", "random"), ("feedback", "ISING"), ("feedback", "HEA"), ("nominal", "ISING")]
with open(TAB + "tab_paired.tex", "w") as f:
    D = [[100 * (get(h, a) - get(h, b)) for h in HS] for a, b in CP]; pv = holm([wilcoxon(x).pvalue for d in D for x in d])
    for i, (a, b) in enumerate(CP):
        f.write(f"{NM[a].replace('evolution, ', '')} $-$ {NM[b].replace('evolution, ', '')} & " + " & ".join(f"{iv(ci(D[i][j]), 2)} & {ptex(pv[3 * i + j])}" for j in range(3)) + "\\\\\n")
bad = [(np.argmax(r["true"]) == np.argmax(r["belief"])) for r in R if r["arm"] == "feedback"]; print("poor coupler identified", np.mean(bad), len(bad))
def on_bad(r): i = int(np.argmax(r["true"])); return sum(g[0] in ("cz", "rzz") and g[1] == i for g in r["circuit"])
for a in ("nominal", "feedback", "oracle"): print(a, "gates on poor coupler", {h: float(np.mean([on_bad(r) for r in R if r["arm"] == a and r["H"] == h])) for h in HS})
T = json.load(open(RES + "explain.json"))["mean"]
with open(TAB + "tab_explain.tex", "w") as f:
    for k, h in enumerate(HS):
        for a in AR: t = T[f"{h}|{a}"]; f.write((h if a == AR[0] else "") + f" & {NM[a]} & {t['structure']:.2f} & {t['good']:.2f} & {t['poor']:.2f} & {t['gates_good']:.1f} & {t['gates_poor']:.1f}\\\\\n")
        if k < 2: f.write("\\midrule\n")
