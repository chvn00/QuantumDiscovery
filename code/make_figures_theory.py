"""Theory figure. Needs results/theory.json and results/simulation.json."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
import discovery as q

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
TH = json.load(open("../results/theory.json")); S = json.load(open("../results/simulation.json")); C = {"TFIM": ("#0072B2", "o", "-"), "MFIM": ("#D55E00", "s", "--"), "XXZ": ("#009E73", "D", ":")}
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.7), layout="constrained")
p = np.geomspace(1e-3, 1, 200)
for h, (c, m, l) in C.items():
    t = TH["threshold"][h]; f = (min(t["mu"]) - t["E0"]) / abs(t["E0"]); g = t["product_error"]; ax[0].plot(p, 100 * (p * f - g), color=c, ls=l, lw=1.5, label=h); ax[0].plot(t["p_c"], 0, "o", color=c, ms=5)
    X, Y = [], []
    for r in S:
        two = [g[1] for g in r["circuit"] if g[0] in ("cz", "rzz")]
        if r["H"] == h and two: X.append(q.device_errors(r["seed"])[two[-1]] * (t["mu"][two[-1]] - t["E0"]) / abs(t["E0"])); Y.append(r["err"])
    ax[1].plot(100 * np.array(X), 100 * np.array(Y), m, color=c, ms=3, mfc="none", mew=.7, label=h)
    L = np.array(TH["angle_loss"][h])
    if L[:, 1].max() > 1e-9: ax[2].plot(300 * L[:, 0], L[:, 1], m, color=c, ls=l, ms=4, lw=1.3, label=h)
ax[0].axhline(0, color="0.5", lw=.8); ax[0].set(xscale="log", ylim=(-50, 25), xlabel="Error of the last gate, $p$", ylabel="Bound minus product state (% of $|E_0|$)"); ax[0].set_xticks([1e-3, 1e-2, .1, 1], ["0.1%", "1%", "10%", "100%"]); ax[0].legend(loc=(.03, .36))
L = [.05, 40]; ax[1].plot(L, L, color="0.5", lw=.8); ax[1].set(xscale="log", yscale="log", xlim=L, ylim=L, xlabel="Lower bound of the error (%)", ylabel="Energy error on the device (%)"); ax[1].set_xticks([.1, 1, 10], ["0.1", "1", "10"]); ax[1].set_yticks([.1, 1, 10], ["0.1", "1", "10"]); ax[1].legend(loc="lower right", handletextpad=.2)
x = np.array([1.5, 12]); ax[2].plot(x, 6e-6 * (x / 1.5) ** 2, color="0.5", lw=1, ls=(0, (1, 1.5))); ax[2].set(xscale="log", yscale="log", xlabel="Total error of the circuit, $M$ (%)", ylabel="Energy lost by the angles"); ax[2].set_xticks([1.5, 3, 6, 12], ["1.5", "3", "6", "12"]); ax[2].minorticks_off(); ax[2].legend(loc="upper left")
for a, l in zip(ax, "abc"): a.text(-.24, 1.03, l, transform=a.transAxes, fontweight="bold", fontsize=10)
fig.savefig("../manuscript/figures/fig2_theory.pdf")
