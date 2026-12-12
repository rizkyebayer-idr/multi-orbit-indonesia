"""Generate all data figures for the paper (vector PDF).

Usage:  python figs.py [path/to/ne_110m_admin_0_countries.geojson]

Writes fig_map/latency/outage/eta/lcoc/tornado/lp/mcda/smaa.pdf to figures/ (or $FIGDIR).
The map is skipped when no Natural Earth GeoJSON is supplied.
"""
import json, csv, sys, os

# Run from this directory so that "results/" always resolves, whatever the caller's cwd is.
NE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from common import RE, slant_range, bentpipe_rtt_ms, central_angle

FIG = os.environ.get("FIGDIR", "figures/")   # output folder; override with FIGDIR=<path>/
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif",
                     # Times first: the manuscript body text is Times, so the figures must match it
                     "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes",
                                    "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix",   # serif math that matches Times
                     "pdf.fonttype": 42,           # embed TrueType so the PDF stays searchable/vector
                     "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "axes.edgecolor": "#52514e", "lines.linewidth": 1.6, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                           "#e87ba4", "#008300", "#4a3aa7", "#e34948")
INK2 = "#52514e"
COL = {"GEO": BLUE, "LEO": ORANGE, "MEO": AQUA}
W1, W2 = 3.45, 7.0

prop = json.load(open("results/prop_outage.json"))
cov = json.load(open("results/coverage.json"))
econ = json.load(open("results/econ.json"))
lp = json.load(open("results/lp.json"))
mc = json.load(open("results/mcda.json"))
sites = list(csv.DictReader(open("results/prop_sites.csv")))

# ---------------- Fig: map ----------------
if NE:
    gj = json.load(open(NE))
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    for f in gj["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        isid = f["properties"].get("ADM0_A3") == "IDN"
        for poly in polys:
            ring = np.array(poly[0])
            if ring[:, 0].max() < 88 or ring[:, 0].min() > 150 or ring[:, 1].max() < -16 or ring[:, 1].min() > 12:
                continue
            ax.add_patch(Polygon(ring, closed=True, fc="#dcdad3" if isid else "#f0efeb",
                                 ec="#8a8984" if isid else "#c9c8c2", lw=0.35, zorder=1))
    ax.add_patch(Rectangle((94, -12), 48, 19, fill=False, ec=INK2, ls="--", lw=0.8, zorder=2))
    ax.text(94.5, -11.5, "National service box (Section IV-C)", fontsize=7, color=INK2)
    lon = np.array([float(s["lon"]) for s in sites]); lat = np.array([float(s["lat"]) for s in sites])
    a = np.array([float(s["A_GEO_Ka_0.1"]) for s in sites])
    sc = ax.scatter(lon, lat, c=a, cmap="Blues", vmin=18, vmax=30, s=34, ec="#0b0b0b", lw=0.5, zorder=3)
    for s in sites:
        dx, dy = 0.6, 0.5
        if s["site"] in ("Ternate", "Batam", "Kupang", "Merauke"): dy = -1.3
        if s["site"] == "Surabaya": dx, dy = -2.5, -1.5
        ax.text(float(s["lon"]) + dx, float(s["lat"]) + dy, s["site"], fontsize=7, color="#0b0b0b", zorder=4)
    for name, lo in [("113°E slot", 113), ("146°E slot", 146)]:
        ax.annotate(name, (lo, 9.4), ha="center", fontsize=7, color=BLUE)
        ax.plot([lo], [10.9], marker="v", color=BLUE, ms=5, clip_on=False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Ka-band (20 GHz) GEO attenuation\nexceeded 0.1% of year (dB)", fontsize=7)
    ax.set_xlim(92, 148); ax.set_ylim(-13.5, 12); ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°)"); ax.grid(False)
    fig.savefig(FIG + "fig_map.pdf"); plt.close(fig)

# ---------------- Fig: latency vs elevation ----------------
fig, ax = plt.subplots(figsize=(W1, 2.2))
el = np.linspace(10, 90, 161)
for nm, h, c in [("LEO 550 km", 550, ORANGE), ("LEO 1,100 km", 1100, YELLOW), ("MEO 8,062 km", 8062, AQUA)]:
    d = slant_range(h, el)
    ax.plot(el, bentpipe_rtt_ms(d, d), color=c, label=nm)
g = prop["latency"]["GEO_sites_ms"]
ax.axhspan(min(g), max(g), color=BLUE, alpha=0.25, lw=0)
ax.axhline(np.median(g), color=BLUE, lw=1.6, label="GEO, 20 Indonesian sites")
ax.axhline(300, color=INK2, lw=0.8, ls=":")
ax.text(11, 330, "ITU-T G.114 interactive limit (300 ms RTT)", fontsize=6, color=INK2)
ax.set_yscale("log"); ax.set_xlabel("Elevation angle of serving satellite (°)")
ax.set_ylabel("Propagation RTT, bent pipe (ms)"); ax.set_xlim(10, 90); ax.set_ylim(5, 900)
ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.42))
fig.savefig(FIG + "fig_latency.pdf"); plt.close(fig)

# ---------------- Fig: outage vs margin ----------------
fig, ax = plt.subplots(figsize=(W1, 2.4))
m = np.array(prop["margins"])
spec = [("GEO", "GEO Ka, 68–86°", BLUE, "-"), ("MEO", "MEO Ka, 35°", AQUA, "-"),
        ("LEO", "LEO Ka, 40°", ORANGE, "-"), ("LEO_min", "LEO Ka, 25°", ORANGE, "--"),
        ("GEO_Ku", "GEO Ku", BLUE, ":"), ("LEO_Ku", "LEO Ku, 40°", ORANGE, ":")]
for key, lab, c, ls in spec:
    arr = np.array(prop[key])
    med = np.median(arr, 0)
    ax.plot(m, med, color=c, ls=ls, label=lab)
    if key in ("GEO", "LEO_min"):
        ax.fill_between(m, np.percentile(arr, 10, 0), np.percentile(arr, 90, 0), color=c, alpha=0.15, lw=0)
ax.set_yscale("log"); ax.set_xlim(2, 25); ax.set_ylim(0.01, 5)
ax.set_xlabel("Rain/atmospheric fade margin (dB)"); ax.set_ylabel("Time margin exceeded (% of year)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=6, columnspacing=0.8)
fig.savefig(FIG + "fig_outage.pdf"); plt.close(fig)

# ---------------- Fig: eta and ring size ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.3))
ec = cov["eta_curve"]
a1.plot(ec["inc"], 100 * np.array(ec["eta"]), color=ORANGE)
for k, v in cov["eta_points"].items():
    inc = 0.0 if "Equatorial" in k else float(k.split()[-2])
    a1.plot([inc], [100 * v], "o", color=ORANGE, ms=5, mec="white", mew=1.0)
    off = {"Equatorial (0 deg)": (3, 0.6, "Equatorial ring"), "LAPAN-A2 6 deg": (4, -2.6, "LAPAN-A2 (6\u00b0)"),
           "Low-incl. 15 deg": (3, 0.4, "15\u00b0"), "Kuiper 51.9 deg": (-10, -0.55, ""),
           "Starlink 53 deg": (-12, 0.7, "Starlink/Kuiper (52\u201353\u00b0)"),
           "OneWeb 87.9 deg": (-16, -0.45, "OneWeb (88\u00b0)"), "SSO 97.6 deg": (-12, 0.35, "SSO")}[k]
    if off[2]:
        a1.text(inc + off[0], 100 * v + off[1], off[2], fontsize=6)
a1.set_yscale("log"); a1.set_ylim(0.8, 25); a1.set_xlim(0, 100)
a1.set_xlabel("Orbit inclination (°)"); a1.set_ylabel("Fleet share over Indonesia, η (%)")
a1.set_title("(a) Geographic utilization factor", loc="left")
hs = np.array([800, 1000, 1100, 1200, 1500, 2000])
for elv, c, ls in [(20, AQUA, "-"), (25, ORANGE, "-"), (30, VIOLET, "-")]:
    Ns = [cov["ring"].get(f"{h}_{elv}") for h in hs]
    x = [h for h, n in zip(hs, Ns) if n and n < 100]; y = [n for n in Ns if n and n < 100]
    a2.plot(x, y, "o-", color=c, ms=4, label=f"min. elevation {elv}°")
a2.set_xlabel("Altitude of equatorial LEO ring (km)"); a2.set_ylabel("Satellites for continuous coverage")
a2.set_title("(b) Single equatorial ring covering |lat| ≤ 11.5°", loc="left")
a2.legend(frameon=False)
fig.savefig(FIG + "fig_eta.pdf"); plt.close(fig)

# ---------------- Fig: LCOC distributions ----------------
S = np.load("results/econ_samples.npz")
keys = [("GEO_sov", "GEO VHTS\n(sovereign)", BLUE), ("LEO_EQ_consortium", "LEO eq. ring\n(consortium)", YELLOW),
        ("LEO_sov_EQ", "LEO eq. ring\n(national)", ORANGE), ("LEO_sov_20", "LEO 20° Walker\n(national)", RED),
        ("MEO_sov_EQ", "MEO eq. ring\n(national)", AQUA), ("LEO_sov_53", "LEO 53° Walker\n(national)", MAGENTA)]
fig, ax = plt.subplots(figsize=(W2, 2.4))
data = [S[k] for k, _, _ in keys]
bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.5,
                medianprops=dict(color="#0b0b0b", lw=1.2))
for patch, (_, _, c) in zip(bp["boxes"], keys):
    patch.set_facecolor(c); patch.set_alpha(0.75); patch.set_edgecolor("#0b0b0b"); patch.set_linewidth(0.6)
for i, d in enumerate(data):
    ax.text(i + 1.3, np.median(d), f"{np.median(d):.2f}", fontsize=6.5, va="center")
ax.set_xticks(range(1, len(keys) + 1)); ax.set_xticklabels([k[1] for k in keys])
ax.set_yscale("log"); ax.set_ylabel("LCOC (USD million per usable Gbps-year)")
ax.axhline(np.median(S["GEO_sov"]), color=BLUE, lw=0.8, ls="--")
fig.savefig(FIG + "fig_lcoc.pdf"); plt.close(fig)

# ---------------- Fig: tornado + eta break-even ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
t = sorted(((k.replace("Fill factor u", "Fill factor $\\zeta$").replace("Learning rate", "Learning rate $\\ell$"), v) for k, v in econ["tornado"].items()), key=lambda kv: abs(kv[1]))
a1.barh([k for k, _ in t], [v for _, v in t], color=[ORANGE if v > 0 else BLUE for _, v in t], height=0.6)
a1.axvline(0, color=INK2, lw=0.6)
a1.set_xlabel("Spearman correlation with ln(LCOC$_{LEO}$/LCOC$_{GEO}$)")
a1.set_title("(a) What drives the LEO-vs-GEO cost gap", loc="left")
a1.grid(axis="y", visible=False)
es = econ["eta_sweep"]
xe = 100 * np.array(es["eta"])
a2.fill_between(xe, es["p5_ratio"], es["p95_ratio"], color=ORANGE, alpha=0.18, lw=0, label="5\u201395th percentile")
a2.plot(xe, es["median_ratio"], color=ORANGE, label="median")
a2.axhline(1.0, color=BLUE, lw=0.9, ls="--"); a2.text(46, 1.08, "parity with GEO", fontsize=6, color=BLUE)
a2.axvline(100 * cov["eta_points"]["Equatorial (0 deg)"], color=INK2, lw=0.8, ls=":")
a2.text(100 * cov["eta_points"]["Equatorial (0 deg)"] + 0.8, 9, "Indonesia\nalone", fontsize=6)
a2.axvspan(25, 45, color=YELLOW, alpha=0.15, lw=0)
a2.text(27, 9, "equatorial\nconsortium", fontsize=6)
a2.set_yscale("log"); a2.set_ylim(0.3, 20)
a2.set_xlabel("Shared utilization of equatorial ring, \u03b7 (%)"); a2.set_ylabel("LCOC ratio, LEO ring / GEO")
a2.set_title("(b) Break-even utilization", loc="left"); a2.legend(frameon=False, loc="lower left")
fig.savefig(FIG + "fig_tornado.pdf"); plt.close(fig)

# ---------------- Fig: LP mix ----------------
OP = lp["opts"]
OCOL = {"G0": "#8fb8ec", "G1": BLUE, "LL": ORANGE, "LS": YELLOW, "ML": AQUA}
HATCH = {"G0": "", "G1": "", "LL": "///", "LS": "\\\\\\", "ML": "..."}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
pu = np.array(lp["baseline"]["per_use"])
labels = [f"{u[0]}" for u in lp["uses"]]
bottom = np.zeros(len(labels))
for j, o in enumerate(OP):
    a1.bar(labels, 100 * pu[:, j], bottom=100 * bottom, color=OCOL[o], hatch=HATCH[o], ec="white", lw=0.6,
           label=lp["opt_names"][o], width=0.7)
    bottom += pu[:, j]
a1.set_ylabel("Share of demand served (%)"); a1.set_ylim(0, 100)
a1.set_title("(a) Baseline mix by use case (σ = ρ = 0.5)", loc="left"); a1.grid(axis="x", visible=False)
a1.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
a1.set_xlabel("")
xr = [d["rho"] for d in lp["sweep_rho"]]; yr = [d["cost"] for d in lp["sweep_rho"]]
xs = [d["sigma"] for d in lp["sweep_sigma"]]; ys = [d["cost"] for d in lp["sweep_sigma"]]
a2.plot(xr, yr, "o-", color=VIOLET, ms=4, label="cross-orbit backup \u03c1 (\u03c3 = 0.5)")
a2.plot(xs, ys, "s-", color=GREEN, ms=4, label="sovereign share \u03c3 (\u03c1 = 0.5)")
a2.set_xlabel("Policy requirement level"); a2.set_ylabel("Annualized system cost (USD M/yr)")
a2.set_title("(b) Price of resilience and sovereignty", loc="left")
a2.legend(frameon=False, loc="upper left"); a2.set_xlim(-0.03, 1.03)
fig.savefig(FIG + "fig_lp.pdf"); plt.close(fig)

# ---------------- Fig: MCDA heat + TOPSIS ----------------
X = np.array(mc["X"]); BEN = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
R = np.zeros_like(X)
for j in range(9):
    lo, hi = X[:, j].min(), X[:, j].max()
    R[:, j] = 0.5 if hi - lo < 1e-12 else ((X[:, j] - lo) / (hi - lo) if BEN[j] else (hi - X[:, j]) / (hi - lo))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.75))
im = a1.imshow(R, cmap="Blues", vmin=0, vmax=1, aspect="auto")
a1.set_xticks(range(9)); a1.set_xticklabels([c.split()[0] for c in mc["crit"]])
a1.set_yticks(range(6)); a1.set_yticklabels([a.split(" ", 1)[0] for a in mc["alts"]])
for i in range(6):
    for j in range(9):
        a1.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                color="white" if R[i, j] > 0.6 else "#0b0b0b")
a1.grid(False); a1.set_title("(a) Normalized criterion scores (1 = best)", loc="left")
ws = ["Equal", "CRITIC", "Entropy", "Connectivity-first", "Fiscal-prudence", "Resilience & sovereignty",
      "Industrial development"]
AC = [BLUE, ORANGE, YELLOW, AQUA, VIOLET, GREEN]
mk = ["o", "s", "^", "D", "v", "P"]
for a in range(6):
    a2.plot([mc["topsis"][w][a] for w in ws], range(len(ws)), mk[a], color=AC[a], ms=5, mec="white", mew=0.6,
            label=mc["alts"][a].split(" ", 1)[0])
a2.set_yticks(range(len(ws))); a2.set_yticklabels(ws); a2.invert_yaxis()
a2.set_xlabel("TOPSIS closeness coefficient"); a2.set_title("(b) Ranking under seven weight sets", loc="left")
a2.legend(frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.2))
fig.savefig(FIG + "fig_mcda.pdf"); plt.close(fig)

# ---------------- Fig: SMAA ----------------
ra = np.array(mc["smaa_rank_acceptability"])
fig, ax = plt.subplots(figsize=(W1, 2.3))
rk_col = ["#0d366b", "#2a78d6", "#7aa9e6", "#bcd2f0", "#dcdad3", "#f0efeb"]
left = np.zeros(6)
names = [a.split(" ", 1)[0] for a in mc["alts"]]
for r in range(6):
    ax.barh(names, 100 * ra[:, r], left=100 * left, color=rk_col[r], ec="white", lw=0.6, label=f"rank {r + 1}")
    for i in range(6):
        if ra[i, r] > 0.08:
            ax.text(100 * (left[i] + ra[i, r] / 2), i, f"{100 * ra[i, r]:.0f}", ha="center", va="center",
                    fontsize=6, color="white" if r < 2 else "#0b0b0b")
    left += ra[:, r]
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Rank acceptability index (%)")
ax.legend(frameon=False, ncol=6, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.22),
          handlelength=1.0, columnspacing=0.6)
ax.grid(axis="y", visible=False)
fig.savefig(FIG + "fig_smaa.pdf"); plt.close(fig)
print("figures done")
