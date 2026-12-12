"""Resilience and weight-sensitivity figures: fig_resilience.pdf and fig_weights.pdf."""
import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                     "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.edgecolor": "#52514e", "lines.linewidth": 1.5,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                           "#e87ba4", "#008300", "#4a3aa7", "#e34948")
FIG = os.environ.get("FIGDIR", "figures/")
os.makedirs(FIG, exist_ok=True)
W2 = 7.0
rain = json.load(open("results/rev_rain.json")); mix = json.load(open("results/rev_mix.json"))
mc = json.load(open("results/mcda.json"))

# ---------------- resilience: rain scaling + foreign-LEO curtailment ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.5))
sc = rain["scales"]; S = rain["summary"]
for key, lab, col, mk in [("GEO_Ka", "GEO Ka (20 GHz)", BLUE, "o"), ("MEO_Ka35", r"MEO Ka, 35$^\circ$", AQUA, "^"),
                          ("LEO_Ku40", r"LEO Ku, 40$^\circ$", ORANGE, "s"), ("GEO_Ku", "GEO Ku", VIOLET, "D")]:
    a1.plot([100 * (s - 1) for s in sc], [S[str(s)]["link_median"][key] for s in sc], mk + "-", color=col, ms=4, label=lab)
    a1.plot([100 * (s - 1) for s in sc], [S[str(s)]["link_worst_month_median"][key] for s in sc], mk + "--", color=col,
            ms=3, lw=0.9, alpha=0.7)
a1.axhline(0.1, color=RED, lw=0.8, ls=":"); a1.text(0.5, 0.115, "99.9% target", color=RED, fontsize=6)
a1.set_yscale("log"); a1.set_xlabel("Increase of the 0.01% rain rate $R_{0.01}$ (%)")
a1.set_ylabel("Time faded beyond 10-dB margin (%)")
a1.set_title("(a) Rain intensification (solid: year, dashed: worst month)", loc="left")
a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
F = [float(f) for f in mix["stress"]["A5"]]
for mode, lab, col, mk in [("A5", "A5 GEO + leased LEO", ORANGE, "s"), ("A6lin", "A6, linear sovereign LEO", BLUE, "o"),
                           ("A6ring", "A6, 21-satellite sovereign ring", GREEN, "D")]:
    st = mix["stress"][mode]
    a2.plot([100 * f for f in F], [100 * st[str(f)]["crit"] for f in F], mk + "-", color=col, ms=4, label=lab + " (critical)")
    a2.plot([100 * f for f in F], [100 * st[str(f)]["total"] for f in F], mk + "--", color=col, ms=3, lw=0.9, alpha=0.7)
a2.set_xlabel("Leased-LEO capacity withdrawn by the foreign provider (%)")
a2.set_ylabel("Demand still served (%)"); a2.set_ylim(70, 101.5)
a2.set_title("(b) Foreign-provider curtailment (solid: critical, dashed: all)", loc="left")
a2.legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(FIG + "fig_resilience.pdf"); plt.close(fig)

# ---------------- weights: six alternatives and the hybrid mix ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.5))
sw = mc["sweep_w9_over_w3"]; ks = [d["k"] for d in sw]
AC = [BLUE, ORANGE, YELLOW, AQUA, VIOLET, GREEN]; mk = ["o", "s", "^", "D", "v", "P"]
for a in range(6):
    a1.plot(ks, [d["cc"][a] for d in sw], mk[a] + "-", color=AC[a], ms=3.5, label=mc["alts"][a].split(" ", 1)[0])
a1.set_xscale("log"); a1.set_xticks(ks); a1.set_xticklabels([str(k) for k in ks])
a1.set_xlabel("Weight ratio $w_9/w_3$ (security vs. business viability)"); a1.set_ylabel("TOPSIS closeness")
a1.set_title("(a) Six architectures", loc="left"); a1.legend(frameon=False, ncol=3, loc="lower left")
P = mix["portfolios"]; names = [n for n in P if n.startswith("ring")]
ls = [100 * P[n]["ls"] for n in names]; cost = [P[n]["cost"] for n in names]
a2.plot(ls, cost, "o-", color=GREEN, ms=4, label="GEO + leased LEO + national ring(s)")
a2.plot([0], [P["A5"]["cost"]], "s", color=ORANGE, ms=6, label="A5 (no sovereign LEO)")
sch = mix["weight_sweep_mix"]["C3,C9 + C7 (C9 scaled)"]
seen = {}
for d in sch:
    seen.setdefault(d["best"], []).append(d["k"])
for n, kk in seen.items():
    x = 100 * P[n]["ls"]; y = P[n]["cost"]
    rng_txt = f"{kk[0]:g}" if kk[0] == kk[-1] else f"{kk[0]:g} to {kk[-1]:g}"
    a2.annotate(f"optimal for $w_9/w_3$ = {rng_txt}", (x, y), xytext=(x + 2, y - 70 if n != "A5" else y + 60),
                fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5, color="#52514e"))
a2.set_xlabel("Sovereign-LEO share of national traffic (%)"); a2.set_ylabel("Annualized system cost (USD M/yr)")
a2.set_title("(b) Optimal sovereign share vs. weights (C3, C7, C9)", loc="left"); a2.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIG + "fig_weights.pdf"); plt.close(fig)
print("resilience and weight figures done")
