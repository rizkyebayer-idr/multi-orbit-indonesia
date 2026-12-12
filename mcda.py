"""Nine-criterion MCDA (CRITIC / entropy / policy weights, TOPSIS, VIKOR) and SMAA-2.

Indicators are taken from the propagation, coverage, techno-economic and LP models wherever possible;
the remaining ones (C5, parts of C7 and C9) use the explicit rubrics documented in the paper.
Outputs: results/mcda.json
"""
import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # before importing lp, which loads results/
os.makedirs("results", exist_ok=True)
import numpy as np
import lp as LPM   # re-uses the use-case table and LP solver (runs lp module code on import)
import mixlib as MX

rng = np.random.default_rng(99)
prop = json.load(open("results/prop_outage.json"))
elev = json.load(open("results/elev.json"))
econ = json.load(open("results/econ.json"))
samples = np.load("results/econ_samples.npz")

ALTS = ["A1 GEO-only", "A2 LEO-only (foreign)", "A3 LEO-only (sovereign)", "A4 MEO-only (leased)",
        "A5 GEO + leased LEO", "A6 Multi-orbit (GEO+LEO+MEO)"]
COMP = {0: ["G0", "G1"], 1: ["LL"], 2: ["LS"], 3: ["ML"], 4: ["G0", "G1", "LL"],
        5: ["G0", "G1", "LL", "LS", "ML"]}
CRIT = ["C1 Data demand", "C2 Geographic position", "C3 Business viability", "C4 National economy",
        "C5 Human capital", "C6 Weather", "C7 Disaster", "C8 Archipelagic reach", "C9 Security"]
BENEFIT = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
USES = LPM.USES
D0 = np.array([u[2] for u in USES], float)
REMOTE = {"U3", "U4", "U5", "U6", "U9"}

# ---------- per-option primitive indicators ----------
med_out10 = lambda key: float(np.median(np.array(prop[key])[:, 8]))   # % outage at 10 dB margin
OUT = {"GEO": med_out10("GEO"), "LL": med_out10("LEO_Ku"), "LS": med_out10("LEO_Ku"), "ML": med_out10("MEO")}
ELV = {"GEO": elev["GEO"]["median"], "LL": elev["LEO dense 53deg (72x22, 550 km)"]["median"],
       "LS": elev["LEO equatorial ring (21, 1100 km)"]["median"], "ML": elev["MEO equatorial ring (8, 8062 km)"]["median"]}
SURV = {"GEO": 2 / 3, "LL": 0.999, "LS": 20 / 21, "ML": 0.8}          # capacity surviving one satellite loss
DEPLOY = {"GEO": 0.6, "LL": 1.0, "LS": 1.0, "ML": 0.2}               # rubric: terminal deployability
TERM_USD = {"GEO": (300, 700), "LL": (250, 600), "LS": (250, 600), "ML": (5000, 30000)}
# C5 rubric (Space Technology Ladder): 1 = service import only ... 5 = domestic design & serial production
HC = {0: 2.0, 1: 1.0, 2: 4.0, 3: 1.0, 4: 2.5, 5: 4.0}
# C9 sub-indicators: [space-segment control, gateway control, ITU rights, supplier diversity,
#                     jamming/ASAT robustness, immunity to foreign disconnection]
SOVSUB = {"GEO": [1, 1, 1, 0.5, 0, 1], "LL": [0, 0.5, 0, 0, 1, 0], "LS": [1, 1, 1, 0.5, 0.5, 1],
          "ML": [0, 0.5, 0, 0, 0.5, 0]}
regime = lambda o: "GEO" if o in ("G0", "G1") else o

def indicators(lp_cost_per_gbps, unmet_frac, kappa_term=0.5, hc=HC, rng_draw=None, short=None):
    X = np.zeros((6, 9))
    for a in range(6):
        opts = COMP[a]
        regs = sorted(set(regime(o) for o in opts))
        elig = [any(o in u[3] for o in opts) for u in USES]
        X[a, 0] = 100 * (1 - unmet_frac[a])                                     # C1 % demand served
        X[a, 1] = max(ELV[r] for r in regs)                                     # C2 median elevation
        X[a, 2] = lp_cost_per_gbps[a]                                           # C3 USD M / Gbps-yr
        owned = [r for r in regs if r in ("GEO", "LS")]
        capex = 0.0
        if "GEO" in owned: capex += econ["capex_initial_median"]["GEO"]
        if "LS" in owned:  capex += econ["capex_initial_median"]["LEO-EQ"]
        cheapest = min(TERM_USD[r][0] + kappa_term * (TERM_USD[r][1] - TERM_USD[r][0]) for r in regs)
        second = 0.2 * 60000 * cheapest / 1e6 if len(regs) > 1 else 0.0
        X[a, 3] = capex + 60000 * cheapest / 1e6 + second                       # C4 USD M upfront
        X[a, 4] = hc[a]                                                         # C5 rubric
        X[a, 5] = min(OUT[r] for r in regs)                                     # C6 % outage
        od = (len(set("GEO" if r == "GEO" else ("LEO" if r in ("LL", "LS") else "MEO") for r in regs)) - 1) / 2
        X[a, 6] = np.mean([max(SURV[r] for r in regs), max(DEPLOY[r] for r in regs), od])   # C7
        rem = np.array([u[0] in REMOTE for u in USES])
        X[a, 7] = 100 * (D0[rem] * np.array(elig)[rem]).sum() / D0[rem].sum()   # C8 % remote/mobile demand
        sub = np.max([SOVSUB[r] for r in regs], axis=0)
        sub[3] = 1.0 if len(regs) > 1 else sub[3]
        X[a, 8] = sub.mean()                                                    # C9 index
        if short is not None:                     # compliance with the common sovereignty/resilience constraints
            X[a, 8] *= 1.0 - short[a]
    return X

SIGMA, RHO = 0.5, 0.5      # the SAME policy constraints as the national LP (Sec. V), applied to every alternative
POLICY_SHORT = {}
SHORT = {}


def lp_alt(alt, n, sample=True):
    """LP restricted to the alternative's options, with the same demand, eligibility, price ranges and
    sovereignty/resilience constraints (sigma = rho = 0.5) as the national LP. The policy constraints are
    soft (penalised shortfall), so alternatives that cannot meet them remain solvable; the shortfall is
    recorded. Cost per served Gbps-year includes primary and backup capacity."""
    costs, unmet, short = [], [], []
    for i in range(n):
        D, cost, cap, beta = LPM.sample_params(i)
        if not sample:
            D = D0.copy()
        r = MX.solve_mix(D, cost, cap, LPM.USES, SIGMA, RHO, beta, allowed=COMP[alt], soft_policy=True)
        served = D.sum() - r["U"].sum()
        costs.append(r["cost"] / max(served, 1e-6)); unmet.append(r["U"].sum() / D.sum())
        crit = np.array([u[4] for u in LPM.USES])
        short.append((r["ss"] + r["rs"]) / D[crit].sum())
    POLICY_SHORT[alt] = float(np.median(short))
    SHORT[alt] = np.clip(np.array(short), 0, 1)
    return np.array(costs), np.array(unmet)

NLP = 400
lpc, lpu = {}, {}
for a in range(6):
    c, u = lp_alt(a, NLP)
    lpc[a], lpu[a] = c, u
    print(ALTS[a], "cost/Gbps-yr", round(np.median(c), 3), "unmet", round(np.median(u), 3))
X = indicators([np.median(lpc[a]) for a in range(6)], [np.median(lpu[a]) for a in range(6)],
               short=[float(np.median(SHORT[a])) for a in range(6)])

def normalise(X):
    R = np.zeros_like(X)
    for j in range(X.shape[1]):
        lo, hi = X[:, j].min(), X[:, j].max()
        R[:, j] = 0.5 if hi - lo < 1e-12 else ((X[:, j] - lo) / (hi - lo) if BENEFIT[j] else (hi - X[:, j]) / (hi - lo))
    return R

def critic(X):
    R = normalise(X)
    s = R.std(axis=0, ddof=1)
    C = np.corrcoef(R.T)
    info = s * (1 - C).sum(axis=0)
    return info / info.sum()

def entropy_w(X):
    R = normalise(X) + 1e-9
    P = R / R.sum(axis=0)
    E = -(P * np.log(P)).sum(axis=0) / np.log(X.shape[0])
    d = 1 - E
    return d / d.sum()

def topsis(X, w):
    V = X / np.sqrt((X**2).sum(axis=0)) * w
    best = np.where(BENEFIT, V.max(0), V.min(0)); worst = np.where(BENEFIT, V.min(0), V.max(0))
    dp = np.sqrt(((V - best)**2).sum(1)); dm = np.sqrt(((V - worst)**2).sum(1))
    return dm / (dp + dm)

def vikor(X, w, v=0.5):
    fb = np.where(BENEFIT, X.max(0), X.min(0)); fw = np.where(BENEFIT, X.min(0), X.max(0))
    den = np.where(np.abs(fb - fw) < 1e-12, 1, fb - fw)
    Dm = w * (fb - X) / den
    S, R = Dm.sum(1), Dm.max(1)
    Q = v * (S - S.min()) / (S.max() - S.min() + 1e-12) + (1 - v) * (R - R.min()) / (R.max() - R.min() + 1e-12)
    return Q   # lower is better

W = {"Equal": np.ones(9) / 9, "CRITIC": critic(X), "Entropy": entropy_w(X)}
POL = {"Connectivity-first": [3, 2, 1, 1, 1, 1, 1, 3, 1], "Fiscal-prudence": [1, 1, 3, 3, 1, 1, 1, 1, 1],
       "Resilience & sovereignty": [1, 1, 1, 1, 1, 2, 3, 1, 3], "Industrial development": [1, 1, 1, 1, 3, 1, 1, 1, 2]}
for k, v in POL.items():
    W[k] = np.array(v, float) / sum(v)
out = {"alts": ALTS, "crit": CRIT, "X": X.tolist(), "weights": {k: v.tolist() for k, v in W.items()},
       "topsis": {}, "vikor": {}, "lp_cost_median": [float(np.median(lpc[a])) for a in range(6)],
       "lp_unmet_median": [float(np.median(lpu[a])) for a in range(6)], "OUT": OUT, "ELV": ELV}
for k, w in W.items():
    out["topsis"][k] = topsis(X, w).tolist(); out["vikor"][k] = vikor(X, w).tolist()
    print(f"{k:26s} TOPSIS best: {ALTS[int(np.argmax(out['topsis'][k]))]:30s} VIKOR best: {ALTS[int(np.argmin(out['vikor'][k]))]}")
print(np.round(X, 3))
print("CRITIC", np.round(W["CRITIC"], 3)); print("Entropy", np.round(W["Entropy"], 3))

# ---------- cross-method validation: SAW and PROMETHEE II vs TOPSIS / VIKOR ----------
def saw(X, w):
    return normalise(X) @ w


def promethee2(X, w):
    R = normalise(X)                      # direction-corrected, [0,1]
    m = X.shape[0]
    phi = np.zeros(m)
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            pab = (w * np.clip(R[a] - R[b], 0, None)).sum()     # linear preference, p = range
            pba = (w * np.clip(R[b] - R[a], 0, None)).sum()
            phi[a] += (pab - pba) / (m - 1)
    return phi


def kendall(a, b):
    from scipy.stats import kendalltau
    return float(kendalltau(a, b)[0])


out["saw"], out["promethee"], out["kendall_vs_topsis"] = {}, {}, {}
for k, w in W.items():
    t, v, sw, pr = np.array(out["topsis"][k]), -np.array(out["vikor"][k]), saw(X, w), promethee2(X, w)
    out["saw"][k], out["promethee"][k] = sw.tolist(), pr.tolist()
    out["kendall_vs_topsis"][k] = dict(vikor=kendall(t, v), saw=kendall(t, sw), promethee=kendall(t, pr),
                                       winners=[ALTS[int(np.argmax(t))], ALTS[int(np.argmax(v))],
                                                ALTS[int(np.argmax(sw))], ALTS[int(np.argmax(pr))]])
    print("cross-check", k, out["kendall_vs_topsis"][k])

# ---------- weight sweep: C9 (security and sovereignty) relative to C3 (business viability) ----------
out["sweep_w9_over_w3"] = []
for kk in [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12]:
    w = np.ones(9); w[8] = kk; w = w / w.sum()
    cc = topsis(X, w)
    out["sweep_w9_over_w3"].append(dict(k=kk, cc=cc.tolist(), best=ALTS[int(np.argmax(cc))]))
    print("w9/w3 =", kk, "best", ALTS[int(np.argmax(cc))], np.round(cc, 3))

# ---------- SMAA-2: random weights + indicator uncertainty ----------
NS = 10000
rank_cnt = np.zeros((6, 6)); cw = np.zeros((6, 9)); first = np.zeros(6)
first_c9 = np.zeros(6); n_c9 = 0; first_c9b = np.zeros(6); n_c9b = 0
for s in range(NS):
    w = rng.dirichlet(np.ones(9))
    idx = rng.integers(NLP)
    hc = {a: np.clip(HC[a] + rng.integers(-1, 2), 1, 5) for a in HC}
    Xs = indicators([lpc[a][idx] for a in range(6)], [lpu[a][idx] for a in range(6)],
                    kappa_term=rng.uniform(0, 1), hc=hc, short=[SHORT[a][idx] for a in range(6)])
    Xs[:, 5] *= rng.uniform(0.7, 1.3, 6)            # propagation-model uncertainty
    Xs[:, 6] = np.clip(Xs[:, 6] + rng.normal(0, 0.05, 6), 0, 1)
    Xs[:, 8] = np.clip(Xs[:, 8] + rng.normal(0, 0.05, 6), 0, 1)
    sc = topsis(Xs, w)
    order = np.argsort(-sc)
    if w[8] > 3 * w[2]:
        first_c9[order[0]] += 1; n_c9 += 1
    if w[8] > w[2]:
        first_c9b[order[0]] += 1; n_c9b += 1
    for r_, a in enumerate(order):
        rank_cnt[a, r_] += 1
    cw[order[0]] += w; first[order[0]] += 1
out["smaa_rank_acceptability"] = (rank_cnt / NS).tolist()
out["policy_shortfall_median"] = [POLICY_SHORT[a] for a in range(6)]
out["smaa_first_given_w9_gt_3w3"] = (first_c9 / max(n_c9, 1)).tolist()
out["smaa_first_given_w9_gt_w3"] = (first_c9b / max(n_c9b, 1)).tolist()
out["smaa_n_w9_gt_3w3"] = int(n_c9)
out["smaa_central_weights"] = [(cw[a] / max(first[a], 1)).tolist() for a in range(6)]
print("SMAA first-rank acceptability:", dict(zip(ALTS, np.round(rank_cnt[:, 0] / NS, 3))))
json.dump(out, open("results/mcda_relaxed.json" if os.environ.get("RELAX_LATENCY") == "1" else "results/mcda.json", "w"), indent=1)
