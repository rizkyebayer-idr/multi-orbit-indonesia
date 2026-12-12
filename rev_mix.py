"""Robustness analyses of the orbital mix.

 D  Sovereign LEO layer: demand placed on it, minimum viable constellation (coverage-limited), partial-ring
    coverage, and a fixed-charge mixed-integer re-optimisation in which a whole ring must be bought.
 C  Lease contracts and foreign-provider risk: two-stage stress test (plan, then curtail leased LEO by
    f = 0..100 % and re-dispatch with priority to critical traffic).
 E  Weight sensitivity of the hybrid MIX: portfolios with increasing sovereign-LEO share evaluated on
    cost, upfront capital, critical traffic surviving foreign withdrawal, and sovereignty; optimal share
    as a function of the weight ratio w(C9)/w(C3).
 F  Accounting boundaries and contract structure: owned options uplifted to an operator-equivalent
    boundary; long-term vs spot lease pricing; lease-price break-even.
 G  Out-of-sample validation of the allocation: plan capacities from one set of draws, test them on
    independent draws, report unmet demand, policy shortfall and regret.
Output: results/rev_mix.json
"""
import json, os, io, contextlib, copy
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import econ as E
import lp as LPM
from mixlib import solve_mix, usage, shares, sov_index, OPTS
from common import central_angle, orbital_period_min

USES = copy.deepcopy(LPM.USES)
D0 = np.array([u[2] for u in USES], float)
CRIT = np.array([u[4] for u in USES])
LG, LLEQ, LLC = E.lcoc_geo, E.lcoc_leo_eq, E.lcoc_leo_cons
GEO_MED = float(np.median(LG))
GEO_CAPEX_PER_GBPS = (E.capex_geo_space + E.capex_geo_ground) / (E.C_geo * E.u)
out = {}


def sample(rng, consortium=False, ll_mult=(0.8, 2.5), ll_cap=(150, 600), uplift=None, ll_fixed=None):
    j = rng.integers(len(LG))
    cost = {"G0": rng.uniform(0.15, 0.30) * LG[j], "G1": LG[j],
            "LL": rng.uniform(*ll_mult) * GEO_MED, "LS": (LLC if consortium else LLEQ)[j],
            "ML": rng.uniform(1.0, 3.0) * GEO_MED}
    cap = {"G0": 342 * rng.uniform(0.5, 0.8), "G1": np.inf, "LL": rng.uniform(*ll_cap),
           "LS": np.inf, "ML": rng.uniform(50, 150)}
    D = D0 * rng.uniform(0.7, 1.3, len(USES))
    beta = rng.uniform(0.4, 0.8)
    if uplift is not None:
        m = rng.uniform(*uplift)
        for o in ("G0", "G1", "LS"):
            cost[o] *= m
    if ll_fixed is not None:
        cost["LL"] = ll_fixed * GEO_MED
    ring = dict(K=float(E.usable_leo_eq[j]), F=float(LLEQ[j] * E.usable_leo_eq[j]), nmax=20)
    return dict(j=j, D=D, cost=cost, cap=cap, beta=beta, ring=ring)


def plan(s, mode, sigma=0.5, rho=0.5, ls_floor=0.0, uses=USES):
    """mode: A5 | A6lin | A6ring | A6cons | A1 ..."""
    kw = dict(soft_policy=True)
    if mode == "A5":
        return solve_mix(s["D"], s["cost"], s["cap"], uses, sigma, rho, s["beta"], allowed=["G0", "G1", "LL"], **kw)
    if mode == "A6lin":
        return solve_mix(s["D"], s["cost"], s["cap"], uses, sigma, rho, s["beta"], **kw)
    if mode == "A6ring":
        return solve_mix(s["D"], s["cost"], s["cap"], uses, sigma, rho, s["beta"], ring=s["ring"],
                         ls_floor=ls_floor, **kw)
    raise ValueError(mode)


def dispatch(s, r, mode, f):
    """Emergency re-dispatch after leased-LEO capacity is curtailed by fraction f."""
    use = usage(r)
    cap = {"G0": s["cap"]["G0"], "G1": use["G1"], "LL": (1 - f) * use["LL"], "ML": use["ML"],
           "LS": (r["n"] * s["ring"]["K"]) if mode == "A6ring" else use["LS"]}
    allowed = ["G0", "G1", "LL"] if mode == "A5" else OPTS
    pen = np.where(CRIT, 1e4, 1e3)
    d = solve_mix(s["D"], s["cost"], cap, USES, 0.0, 0.0, s["beta"], allowed=allowed, pen=pen, no_backup=True)
    U = d["U"]
    served_crit = 1 - U[CRIT].sum() / s["D"][CRIT].sum()
    return dict(crit=served_crit, u8=1 - U[7] / s["D"][7], total=1 - U.sum() / s["D"].sum())


# ------------------------------------------------------------------ D: sovereign LEO layer
rng = np.random.default_rng(7)
N = 1000
lin, ring_, = [], []
for i in range(N):
    s = sample(rng)
    a = plan(s, "A6lin"); b = plan(s, "A6ring")
    ua, ub = usage(a), usage(b)
    lin.append(dict(cost=a["cost"], ls_prim=sum(v for (u, o), v in a["y"].items() if o == "LS"),
                    ls_tot=ua["LS"], sh=shares(a)))
    ring_.append(dict(cost=b["cost"], n=b["n"], ls_prim=sum(v for (u, o), v in b["y"].items() if o == "LS"),
                      ls_tot=ub["LS"], K=s["ring"]["K"], sh=shares(b), ll=ub["LL"]))
mean_sh = lambda L: {o: float(np.mean([x["sh"][o] for x in L])) for o in OPTS}
out["sovereign_layer"] = dict(
    linear=dict(cost=float(np.mean([x["cost"] for x in lin])), ls_primary_gbps=float(np.mean([x["ls_prim"] for x in lin])),
                ls_total_gbps=float(np.mean([x["ls_tot"] for x in lin])), share=mean_sh(lin)),
    ring=dict(cost=float(np.mean([x["cost"] for x in ring_])), n_dist={k: float(np.mean([x["n"] == k for x in ring_])) for k in range(0, 4)},
              ls_primary_gbps=float(np.mean([x["ls_prim"] for x in ring_])), ls_total_gbps=float(np.mean([x["ls_tot"] for x in ring_])),
              ring_capacity_gbps=dict(median=float(np.median([x["K"] for x in ring_])), p5=float(np.percentile([x["K"] for x in ring_], 5)),
                                      p95=float(np.percentile([x["K"] for x in ring_], 95))),
              utilisation=float(np.mean([x["ls_tot"] / max(x["n"] * x["K"], 1e-9) for x in ring_ if x["n"] > 0])),
              share=mean_sh(ring_), ll_total=float(np.mean([x["ll"] for x in ring_]))),
    ring_annual_cost_median=float(np.median(LLEQ * E.usable_leo_eq)),
    ring_capex_median=float(np.median(E.capex_leo_eq)))
print("SOV LAYER", json.dumps(out["sovereign_layer"], indent=1))

# price of sovereignty with indivisible rings; and U8 not sovereignty-sensitive
uses_nos8 = copy.deepcopy(USES)
u = uses_nos8[7]; uses_nos8[7] = (u[0], u[1], u[2], u[3], u[4], False)
ps = {}
for tag, sg, uu in [("sigma0_rho0", -1, USES), ("sigma0", 0.0, USES), ("sigma0.5", 0.5, USES), ("sigma1", 1.0, USES), ("sigma0.5_U8_leased_ok", 0.5, uses_nos8), ("sigma0.5_consortium_ring", 0.5, USES)]:
    rng = np.random.default_rng(7)
    cs, ns, lss = [], [], []
    for i in range(500):
        s = sample(rng)
        rg = dict(s["ring"])
        if "consortium" in tag:
            rg["F"] *= E.eta_ring / E.eta_share[s["j"]]
        r = solve_mix(s["D"], s["cost"], s["cap"], uu, max(sg, 0.0), 0.0 if sg < 0 else 0.5, s["beta"], ring=rg, soft_policy=True)
        cs.append(r["cost"]); ns.append(r["n"]); lss.append(shares(r)["LS"])
    ps[tag] = dict(cost=float(np.mean(cs)), p_ring=float(np.mean(np.array(ns) > 0)), ls_share=float(np.mean(lss)))
    print("PRICE", tag, ps[tag])
out["price_sovereignty_ring"] = ps

# partial-ring coverage (pathfinder phase): share of time each Indonesian test point is covered
OMEGA_E = 360.0 / 86164.0905
PTS = np.array([(x[1], x[2]) for x in LPM.__dict__.get("SITES", [])] or [(0, 0)])
from common import SITES
PTS = np.array([(x[1], x[2]) for x in SITES] + [(-10.90, 123.10), (5.89, 95.32), (-1.0, 135.5), (-4.5, 137.0)])


def ring_cov(Nr, h=1100.0, el=25.0):
    t = np.arange(0, 86400, 30.0)
    n = 360.0 / (orbital_period_min(h) * 60)
    lam = np.cos(np.radians(central_angle(h, el)))
    seen = np.zeros((len(t), len(PTS)), bool)
    for k in range(Nr):
        lon = (360.0 * k / Nr + n * t - OMEGA_E * t)
        sl, sn = 0.0, np.radians(lon)[:, None]
        pl, pn = np.radians(PTS[:, 0])[None], np.radians(PTS[:, 1])[None]
        cg = np.cos(pl) * np.cos(pn - sn)
        seen |= cg >= lam
    fr = seen.mean(0)
    # longest gap (minutes) at the worst point
    gaps = []
    for p in range(len(PTS)):
        g, m = 0, 0
        for v in seen[:, p]:
            g = 0 if v else g + 1; m = max(m, g)
        gaps.append(m * 0.5)
    return dict(mean=float(fr.mean()), min=float(fr.min()), max_gap_min=float(max(gaps)))


out["partial_ring"] = {str(k): ring_cov(k) for k in [3, 6, 9, 12, 15, 18, 20, 21]}
print("PARTIAL RING", out["partial_ring"])

# ------------------------------------------------------------------ C: foreign-provider curtailment stress
FS = [0.0, 0.25, 0.5, 0.75, 1.0]
stress = {}
for mode in ["A5", "A6lin", "A6ring"]:
    rng = np.random.default_rng(11)
    acc = {f: [] for f in FS}
    for i in range(400):
        s = sample(rng)
        r = plan(s, mode)
        for f in FS:
            acc[f].append(dispatch(s, r, mode, f))
    stress[mode] = {str(f): {k: float(np.mean([x[k] for x in acc[f]])) for k in ("crit", "u8", "total")} for f in FS}
    print("STRESS", mode, stress[mode])
out["stress"] = stress

# ------------------------------------------------------------------ E: mix vs weights (portfolios)
FLOORS = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20, 0.25, 0.30]
port = {}
for tag, floor in [("A5", None)] + [(f"ring_floor_{fl}", fl) for fl in FLOORS]:
    rng = np.random.default_rng(13)
    m = dict(c3=[], c4=[], c7=[], c9=[], ls=[], cost=[])
    for i in range(300):
        s = sample(rng)
        r = plan(s, "A5") if floor is None else plan(s, "A6ring", ls_floor=floor)
        ug = usage(r)
        served = s["D"].sum() - r["U"].sum()
        m["cost"].append(r["cost"]); m["c3"].append(r["cost"] / served)
        m["c4"].append(ug["G1"] * GEO_CAPEX_PER_GBPS[s["j"]] + r["n"] * E.capex_leo_eq[s["j"]])
        m["c7"].append(dispatch(s, r, "A5" if floor is None else "A6ring", 1.0)["crit"])
        m["c9"].append(sov_index(r)); m["ls"].append(shares(r)["LS"])
    port[tag] = {k: float(np.mean(v)) for k, v in m.items()}
    print("PORT", tag, {k: round(v, 3) for k, v in port[tag].items()})
out["portfolios"] = port

names = list(port)
Xp = np.array([[port[n]["c3"], port[n]["c4"], port[n]["c7"], port[n]["c9"]] for n in names])
BEN = np.array([False, False, True, True])


def topsis(X, w):
    V = X / np.sqrt((X ** 2).sum(0)) * w
    best = np.where(BEN, V.max(0), V.min(0)); worst = np.where(BEN, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1)); dm = np.sqrt(((V - worst) ** 2).sum(1))
    return dm / (dp + dm)


KS = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8]
sweep = {}
for scheme, base in [("C3,C4,C7,C9 (C9 scaled)", np.array([1, 1, 1, 1.0])), ("C3 vs C9 only", np.array([1, 0, 0, 1.0])),
                     ("C3,C9 + C7 (C9 scaled)", np.array([1, 0, 1, 1.0]))]:
    sweep[scheme] = []
    for k in KS:
        w = base.copy(); w[3] *= k; w = w / w.sum()
        sc = topsis(Xp, w)
        b = names[int(np.argmax(sc))]
        sweep[scheme].append(dict(k=k, best=b, ls_share=port[b]["ls"], cost=port[b]["cost"],
                                  scores={n: float(v) for n, v in zip(names, sc)}))
    print("SWEEP", scheme, [(x["k"], x["best"], round(x["ls_share"], 3)) for x in sweep[scheme]])
out["weight_sweep_mix"] = sweep

# ------------------------------------------------------------------ F: accounting boundaries / contracts
scen = {"baseline": {}, "owned x1.15-1.35 (operator-equivalent boundary)": dict(uplift=(1.15, 1.35)),
        "owned x1.35-1.60": dict(uplift=(1.35, 1.60)),
        "long-term lease 0.6-1.2 x GEO": dict(ll_mult=(0.6, 1.2)),
        "spot lease 1.5-3.0 x GEO, capacity halved": dict(ll_mult=(1.5, 3.0), ll_cap=(75, 300))}
acct = {}
for tag, kw in scen.items():
    rng = np.random.default_rng(7)
    sh, cs = [], []
    for i in range(1000):
        s = sample(rng, **kw)
        r = plan(s, "A6lin"); sh.append(shares(r)); cs.append(r["cost"])
    acct[tag] = dict(share={o: float(np.mean([x[o] for x in sh])) for o in OPTS}, cost=float(np.mean(cs)))
    g = acct[tag]["share"]["G0"] + acct[tag]["share"]["G1"]
    print("ACCT", tag, round(g, 3), {o: round(v, 3) for o, v in acct[tag]["share"].items()}, round(acct[tag]["cost"], 1))
be = []
for m in [0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]:
    rng = np.random.default_rng(7)
    sh = []
    for i in range(500):
        s = sample(rng, ll_fixed=m)
        sh.append(shares(plan(s, "A6lin")))
    be.append(dict(m=m, geo=float(np.mean([x["G0"] + x["G1"] for x in sh])), ll=float(np.mean([x["LL"] for x in sh]))))
    print("BREAKEVEN", be[-1])
acct["lease_price_sweep"] = be
out["accounting"] = acct

# ------------------------------------------------------------------ G: out-of-sample validation of the allocation
def make_plan(sigma, rho, q):
    rng = np.random.default_rng(7)
    us = []
    for i in range(1000):
        s = sample(rng)
        us.append(usage(plan(s, "A6lin", sigma, rho)))
    return {o: float(np.percentile([x[o] for x in us], q)) for o in OPTS}


plans = {"policy plan (P50)": make_plan(0.5, 0.5, 50), "policy plan (P75)": make_plan(0.5, 0.5, 75),
         "policy plan (P90)": make_plan(0.5, 0.5, 90), "no-policy plan (P75)": make_plan(0.0, 0.0, 75)}
SPOT = 2.5 * GEO_MED      # unmet demand is bought on the emergency spot market
oos = {}
for tag, P in plans.items():
    rng = np.random.default_rng(2027)
    unmet, crit_unmet, short, regret = [], [], [], []
    for i in range(1000):
        s = sample(rng)
        pi = plan(s, "A6lin")                                   # perfect-information optimum
        cap = {"G0": s["cap"]["G0"], "G1": P["G1"], "LL": min(P["LL"], s["cap"]["LL"]), "LS": P["LS"], "ML": min(P["ML"], s["cap"]["ML"])}
        r = solve_mix(s["D"], s["cost"], cap, USES, 0.5, 0.5, s["beta"], soft_policy=True)
        fixed = sum(s["cost"][o] * cap[o] for o in ("G1", "LL", "LS", "ML"))          # take-or-pay
        var = sum(s["cost"]["G0"] * v for (u_, o), v in r["y"].items() if o == "G0") + \
              sum(s["beta"] * s["cost"]["G0"] * v for (u_, o), v in r["b"].items() if o == "G0")
        unmet.append(r["U"].sum() / s["D"].sum()); crit_unmet.append(r["U"][CRIT].sum() / s["D"][CRIT].sum())
        short.append((r["ss"] + r["rs"]) / s["D"][CRIT].sum())
        regret.append((fixed + var + SPOT * r["U"].sum()) / pi["cost"] - 1)
    oos[tag] = dict(plan=P, unmet_mean=float(np.mean(unmet)), p_unmet=float(np.mean(np.array(unmet) > 1e-3)),
                    crit_unmet_mean=float(np.mean(crit_unmet)), policy_shortfall=float(np.mean(short)),
                    regret_median=float(np.median(regret)), regret_p90=float(np.percentile(regret, 90)))
    print("OOS", tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in oos[tag].items() if k != "plan"})
out["out_of_sample"] = oos
json.dump(out, open("results/rev_mix.json", "w"), indent=1)
