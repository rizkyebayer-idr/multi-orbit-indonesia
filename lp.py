"""Orbital-mix optimisation (linear programme) under Monte-Carlo uncertainty.

min  sum_{u,o} c_o (y_uo + beta * b_uo) + M * sum_u U_u
s.t. sum_o y_uo + U_u = D_u                         (demand)
     sum_u (y_uo + b_uo) <= Cap_o                   (capacity)
     sum_{o in S} y_uo >= sigma * D_u   for u in sovereign-sensitive classes
     sum_{o notin g} b_uo >= rho * sum_{o in g} y_uo  for critical u and every orbit regime g
     y, b, U >= 0, and y_uo = b_uo = 0 if option o is ineligible for class u.
Outputs: results/lp.json
"""
import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # resolve results/ from any cwd
os.makedirs("results", exist_ok=True)
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(7)
econ = np.load("results/econ_samples.npz")
LG, LLEQ, LLC = econ["GEO_sov"], econ["LEO_sov_EQ"], econ["LEO_EQ_consortium"]
GEO_MED = float(np.median(LG))

OPTS = ["G0", "G1", "LL", "LS", "ML"]
OPT_NAMES = {"G0": "Existing domestic GEO", "G1": "New domestic GEO VHTS", "LL": "Leased foreign LEO",
             "LS": "Sovereign LEO (equatorial)", "ML": "Leased MEO"}
REGIME = {"G0": "GEO", "G1": "GEO", "LL": "LEO", "LS": "LEO", "ML": "MEO"}
SOV = {"G0", "G1", "LS"}

# use case: (label, base demand Gbps (2030 busy hour), eligible options, critical, sovereign-sensitive)
USES = [
    ("U1", "Public-service sites",          120, ["G0", "G1", "LL", "LS", "ML"], True,  True),
    ("U2", "Remote 4G backhaul",            150, ["G0", "G1", "LL", "LS", "ML"], False, False),
    ("U3", "Interactive 3T broadband",      100, ["LL", "LS", "ML"],             False, False),
    ("U4", "Maritime",                       40, ["G0", "G1", "LL", "LS", "ML"], False, False),
    ("U5", "Aviation",                       20, ["G0", "G1", "LL", "LS"],       False, False),
    ("U6", "Disaster response",              10, ["G0", "G1", "LL", "LS"],       True,  True),
    ("U7", "Strategic, delay-tolerant",      20, ["G0", "G1", "LL", "LS", "ML"], True,  True),
    ("U8", "Strategic, delay-critical",      10, ["LL", "LS"],                   True,  True),
    ("U9", "IoT / direct-to-device",          2, ["LL", "LS"],                   False, False),
    ("U10", "Broadcast & content distrib.",  60, ["G0", "G1"],                   False, False),
]
# Sensitivity variant: GEO accepted for interactive 3T broadband as a degraded (>300-ms RTT) service
if os.environ.get("RELAX_LATENCY") == "1":
    USES[2] = ("U3", "Interactive 3T broadband", 100, ["G0", "G1", "LL", "LS", "ML"], False, False)

def solve(D, cost, cap, sigma, rho, beta, M=1e3):
    idx = {}
    k = 0
    for ui, (_, _, _, el, crit, _) in enumerate(USES):
        for o in el:
            idx[("y", ui, o)] = k; k += 1
            if crit:
                idx[("b", ui, o)] = k; k += 1
        idx[("U", ui)] = k; k += 1
    n = k
    c = np.zeros(n)
    for key, j in idx.items():
        if key[0] == "y":
            c[j] = cost[key[2]]
        elif key[0] == "b":
            c[j] = beta * cost[key[2]]
        else:
            c[j] = M
    Aeq, beq, Aub, bub = [], [], [], []
    for ui, u in enumerate(USES):
        row = np.zeros(n)
        for o in u[3]:
            row[idx[("y", ui, o)]] = 1
        row[idx[("U", ui)]] = 1
        Aeq.append(row); beq.append(D[ui])
        if u[5] and sigma > 0:
            row = np.zeros(n)
            for o in u[3]:
                if o in SOV:
                    row[idx[("y", ui, o)]] = -1
            Aub.append(row); bub.append(-sigma * D[ui])
        if u[4] and rho > 0:
            regs = set(REGIME[o] for o in u[3])
            groups = [[o for o in u[3] if REGIME[o] == g] for g in sorted(regs)] if len(regs) > 1 \
                else [[o] for o in u[3]]          # single-regime class: diversity across systems
            for grp in groups:
                row = np.zeros(n)
                for o in u[3]:
                    if o in grp:
                        row[idx[("y", ui, o)]] = rho
                    else:
                        row[idx[("b", ui, o)]] = -1
                Aub.append(row); bub.append(0.0)
    for o in OPTS:
        if np.isfinite(cap[o]):
            row = np.zeros(n)
            for key, j in idx.items():
                if key[0] in ("y", "b") and key[2] == o:
                    row[j] = 1
            Aub.append(row); bub.append(cap[o])
    res = linprog(c, A_ub=np.array(Aub) if Aub else None, b_ub=np.array(bub) if bub else None,
                  A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=(0, None), method="highs")
    if res.status != 0:
        return None
    x = res.x
    y = {(ui, o): x[idx[("y", ui, o)]] for ui, u in enumerate(USES) for o in u[3]}
    b = {(ui, o): x[idx[("b", ui, o)]] for ui, u in enumerate(USES) for o in u[3] if u[4]}
    U = [x[idx[("U", ui)]] for ui in range(len(USES))]
    return dict(cost=res.fun, y=y, b=b, U=U)

def sample_params(i, consortium=False):
    j = rng.integers(len(LG))
    cost = {"G0": rng.uniform(0.15, 0.30) * LG[j], "G1": LG[j],
            "LL": rng.uniform(0.8, 2.5) * GEO_MED, "LS": (LLC if consortium else LLEQ)[j],
            "ML": rng.uniform(1.0, 3.0) * GEO_MED}
    cap = {"G0": 342 * rng.uniform(0.5, 0.8), "G1": np.inf, "LL": rng.uniform(150, 600),
           "LS": np.inf, "ML": rng.uniform(50, 150)}
    D = np.array([u[2] for u in USES]) * rng.uniform(0.7, 1.3, len(USES))
    beta = rng.uniform(0.4, 0.8)
    return D, cost, cap, beta

def run_mc(n, sigma, rho, consortium=False):
    shares = {o: [] for o in OPTS}
    per_use = np.zeros((len(USES), len(OPTS)))
    costs, unmet, backup = [], [], {o: [] for o in OPTS}
    for i in range(n):
        D, cost, cap, beta = sample_params(i, consortium)
        r = solve(D, cost, cap, sigma, rho, beta)
        if r is None:
            continue
        tot = sum(r["y"].values())
        for o in OPTS:
            shares[o].append(sum(v for (ui, oo), v in r["y"].items() if oo == o) / tot)
            backup[o].append(sum(v for (ui, oo), v in r["b"].items() if oo == o))
        for (ui, o), v in r["y"].items():
            per_use[ui, OPTS.index(o)] += v / D[ui]
        costs.append(r["cost"]); unmet.append(sum(r["U"]))
    m = len(costs)
    return dict(n=m, share_mean={o: float(np.mean(shares[o])) for o in OPTS},
                share_p5={o: float(np.percentile(shares[o], 5)) for o in OPTS},
                share_p95={o: float(np.percentile(shares[o], 95)) for o in OPTS},
                p_used={o: float(np.mean(np.array(shares[o]) > 0.01)) for o in OPTS},
                backup_mean={o: float(np.mean(backup[o])) for o in OPTS},
                per_use=(per_use / m).tolist(), cost_mean=float(np.mean(costs)),
                cost_p5=float(np.percentile(costs, 5)), cost_p95=float(np.percentile(costs, 95)),
                unmet_mean=float(np.mean(unmet)))

if __name__ == "__main__":
    out = {"uses": [(u[0], u[1], u[2]) for u in USES], "opts": OPTS, "opt_names": OPT_NAMES}
    N = 2000
    if __name__ != "__main__":
        N = 0
    out["baseline"] = run_mc(N, sigma=0.5, rho=0.5)
    print("baseline", json.dumps(out["baseline"]["share_mean"]), out["baseline"]["cost_mean"])
    out["no_policy"] = run_mc(N, sigma=0.0, rho=0.0)
    print("no policy", json.dumps(out["no_policy"]["share_mean"]), out["no_policy"]["cost_mean"])
    out["consortium"] = run_mc(N, sigma=0.5, rho=0.5, consortium=True)
    print("consortium", json.dumps(out["consortium"]["share_mean"]), out["consortium"]["cost_mean"])
    out["sweep_sigma"], out["sweep_rho"] = [], []
    for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r = run_mc(600, sigma=s, rho=0.5)
        out["sweep_sigma"].append(dict(sigma=s, share=r["share_mean"], cost=r["cost_mean"], p_used=r["p_used"]))
        print("sigma", s, r["share_mean"], r["cost_mean"])
    for rr in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r = run_mc(600, sigma=0.5, rho=rr)
        out["sweep_rho"].append(dict(rho=rr, share=r["share_mean"], cost=r["cost_mean"], p_used=r["p_used"]))
        print("rho", rr, r["share_mean"], r["cost_mean"])
    json.dump(out, open("results/lp.json", "w"), indent=1)
