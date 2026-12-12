"""Monte-Carlo techno-economic model: levelised cost of usable capacity (LCOC) over Indonesia.

LCOC_o = PV(all costs over horizon) / PV(usable Gbps-years delivered over Indonesia)
usable capacity = N_sat * C_sat * eta * u

Outputs: results/econ.json, results/econ_samples.npz
"""
import json
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
import numpy as np

rng = np.random.default_rng(20261007)
NS = 20000
T_H = 15  # planning horizon (years)

cov = json.load(open("results/coverage.json"))

def tri(a, m, b, n=NS):
    return rng.triangular(a, m, b, n)

def uni(a, b, n=NS):
    return rng.uniform(a, b, n)

def pv_factor(r, years):
    """Present value of 1 per year for years 1..years (array r)."""
    return (1 - (1 + r) ** (-years)) / r

r = tri(0.06, 0.08, 0.11)
u = uni(0.50, 0.80)                         # demand-limited fill factor (all systems)
ann = pv_factor(r, T_H)
P = {"r": r, "u": u}

def replacement_pv(capex_gen, life, r):
    """PV of re-deploying a generation every `life` years within the horizon (first at t=0)."""
    pv = np.zeros_like(capex_gen)
    k = 0
    while True:
        t = k * life
        mask = t < T_H
        if not np.any(mask):
            break
        pv += np.where(mask, capex_gen / (1 + r) ** t, 0.0)
        k += 1
    return pv

# ---------------- GEO sovereign VHTS ----------------
C_geo = tri(150, 200, 500)                 # Gbps per satellite
capex_geo_space = tri(350, 450, 650)       # USD M (satellite + launch + insurance)
capex_geo_ground = uni(50, 150)            # USD M
opex_geo = uni(0.03, 0.06) * (capex_geo_space + capex_geo_ground)
eta_geo = 1.0
pv_cost_geo = capex_geo_space + capex_geo_ground + opex_geo * ann
usable_geo = C_geo * eta_geo * u
lcoc_geo = pv_cost_geo / (usable_geo * ann)

# ---------------- generic NGSO constellation ----------------
def ngso(N, C_sat, c1, b_learn, mass, launch_kg, ground, opex_frac, life, eta):
    # Wright learning curve: average unit cost of N units = c1 * N^log2(b) / (1+log2 b)
    lb = np.log2(b_learn)
    avg_unit = c1 * N ** lb / (1 + lb)
    space = N * (avg_unit + mass * launch_kg / 1e6)
    pv_space = replacement_pv(space, life, r)
    opex = opex_frac * (space + ground)
    pv = pv_space + ground + opex * ann
    usable = N * C_sat * eta * u
    return pv / (usable * ann), space + ground, usable

# LEO sovereign equatorial ring (1,100 km, 25 deg min elevation)
N_ring = cov["ring"]["1100_25"]
leo_common = dict(C_sat=tri(10, 20, 40), c1=tri(8, 15, 30), b_learn=uni(0.85, 0.95),
                  mass=uni(250, 800), launch_kg=uni(3000, 10000), ground=uni(40, 150),
                  opex_frac=uni(0.05, 0.10), life=rng.choice([5, 6, 7], NS))
eta_ring = cov["eta_points"]["Equatorial (0 deg)"]
lcoc_leo_eq, capex_leo_eq, usable_leo_eq = ngso(N_ring, eta=eta_ring, **leo_common)
# equatorial consortium: capacity shared with other equatorial nations
eta_share = uni(0.25, 0.45)
lcoc_leo_cons, _, _ = ngso(N_ring, eta=eta_share, **leo_common)

# LEO sovereign inclined Walker (Starlink-like 53 deg, 550 km) sized for continuous coverage
wk = cov["walker_min"].get("550_53.0")
N_w53 = wk[0] if wk else 400
eta_53 = cov["eta_points"]["Starlink 53 deg"]
leo53 = dict(leo_common); leo53["launch_kg"] = uni(2500, 6000)  # rideshare-compatible inclined orbit
lcoc_leo_53, capex_leo_53, usable_leo_53 = ngso(N_w53, eta=eta_53, **leo53)

# LEO sovereign low-inclination Walker (20 deg, 550 km) sized for continuous coverage
def eta_inc(inc, box_lat=(-12.0, 7.0), dlon=48.0 / 360.0):
    si = np.sin(np.radians(inc))
    F = lambda p: 0.5 + np.arcsin(np.clip(np.sin(np.radians(p)) / si, -1, 1)) / np.pi
    return dlon * (F(box_lat[1]) - F(box_lat[0]))
wk20 = cov["walker_min"].get("550_20.0")
N_w20 = wk20[0] if wk20 else 200
eta_20 = eta_inc(20.0)
lcoc_leo_20, capex_leo_20, usable_leo_20 = ngso(N_w20, eta=eta_20, **leo53)

# MEO sovereign equatorial ring (8,062 km, 20 deg)
N_meo = max(cov["ring"]["8062_20"], 6)   # >= 6 for in-orbit spare
lcoc_meo, capex_meo, usable_meo = ngso(N_meo, C_sat=tri(20, 60, 100), c1=tri(90, 130, 200),
                                       b_learn=uni(0.90, 0.97), mass=uni(1500, 2000),
                                       launch_kg=uni(6000, 12000), ground=uni(50, 150),
                                       opex_frac=uni(0.03, 0.06), life=rng.choice([10, 12, 15], NS),
                                       eta=eta_ring)

res = {}
def summ(x):
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(p5=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4], mean=float(np.mean(x)))

arch = {"GEO-sov": lcoc_geo, "LEO-sov-EQ": lcoc_leo_eq, "LEO-EQ-consortium": lcoc_leo_cons,
        "LEO-sov-20": lcoc_leo_20, "LEO-sov-53": lcoc_leo_53, "MEO-sov-EQ": lcoc_meo}
for k, v in arch.items():
    res[k] = summ(v)
    print(f"{k:20s} median LCOC = {res[k]['median']:.2f} M USD/Gbps-yr  (p5 {res[k]['p5']:.2f}, p95 {res[k]['p95']:.2f})")

# probability that each NGSO design is cheaper than GEO (paired samples)
for k in ["LEO-sov-EQ", "LEO-EQ-consortium", "LEO-sov-20", "LEO-sov-53", "MEO-sov-EQ"]:
    res[f"P({k}<GEO)"] = float(np.mean(arch[k] < lcoc_geo))
    print(k, "P(cheaper than GEO) =", res[f"P({k}<GEO)"])

res["N"] = {"ring1100": N_ring, "walker53": N_w53, "walker20": N_w20, "meo": N_meo}
res["eta"] = {"ring": eta_ring, "w53": eta_53, "w20": float(eta_20)}
res["capex_initial_median"] = {"GEO": float(np.median(capex_geo_space + capex_geo_ground)),
                               "LEO-EQ": float(np.median(capex_leo_eq)), "LEO-53": float(np.median(capex_leo_53)),
                               "LEO-20": float(np.median(capex_leo_20)), "MEO": float(np.median(capex_meo))}
res["usable_median_Gbps"] = {"GEO": float(np.median(usable_geo)), "LEO-EQ": float(np.median(usable_leo_eq)),
                             "LEO-53": float(np.median(usable_leo_53)), "LEO-20": float(np.median(usable_leo_20)), "MEO": float(np.median(usable_meo))}
# USD per Mbps per month equivalent of GEO median
res["GEO_usd_per_Mbps_month"] = res["GEO-sov"]["median"] * 1e6 / 1000 / 12
print("capex", res["capex_initial_median"], "usable", res["usable_median_Gbps"])

# -------- tornado: sensitivity of log(LCOC_LEO-EQ / LCOC_GEO) via rank correlation ------
from scipy.stats import spearmanr
ratio = np.log(lcoc_leo_eq / lcoc_geo)
drivers = {"Discount rate": r, "Fill factor u": u, "GEO throughput": C_geo, "GEO space CAPEX": capex_geo_space,
           "LEO sat. throughput": leo_common["C_sat"], "LEO first-unit cost": leo_common["c1"],
           "Learning rate": leo_common["b_learn"], "LEO sat. mass": leo_common["mass"],
           "Launch price per kg": leo_common["launch_kg"], "LEO lifetime": leo_common["life"].astype(float),
           "LEO ground segment": leo_common["ground"]}
res["tornado"] = {k: float(spearmanr(v, ratio)[0]) for k, v in drivers.items()}
print(json.dumps(res["tornado"], indent=1))

# -------- break-even shared-utilisation eta for equatorial LEO to match GEO -------------
etas = np.linspace(0.05, 0.6, 56)
pb = []
for e in etas:
    l, _, _ = ngso(N_ring, eta=e, **leo_common)
    pb.append(float(np.mean(l < lcoc_geo)))
res["eta_sweep"] = {"eta": etas.tolist(), "P_cheaper": pb,
                    "median_ratio": [float(np.median(ngso(N_ring, eta=e, **leo_common)[0] / lcoc_geo)) for e in etas],
                    "p5_ratio": [float(np.percentile(ngso(N_ring, eta=e, **leo_common)[0] / lcoc_geo, 5)) for e in etas],
                    "p95_ratio": [float(np.percentile(ngso(N_ring, eta=e, **leo_common)[0] / lcoc_geo, 95)) for e in etas]}
be = [e for e, m in zip(etas, res["eta_sweep"]["median_ratio"]) if m <= 1.0]
res["eta_breakeven_median"] = float(be[0]) if be else None
print("break-even eta (median ratio<=1):", res["eta_breakeven_median"])
json.dump(res, open("results/econ.json", "w"), indent=1, default=float)
np.savez("results/econ_samples.npz", **{k.replace("-", "_"): v for k, v in arch.items()})

# =====================================================================================
# (A) Validation against Indonesian GEO programmes
# SATRIA-1: Rp 21.4 trillion availability payments over 15 years for 150 Gbps (PPP, signed May 2019)
# Nusantara Lima: ~USD 427 million project cost, 160 Gbps, 15-year design life
# Both are compared with the model's cost per *nominal* Gbps-year (i.e., before the fill factor).
IDR_PER_USD_2019 = 14150.0
satria_usd_m = 21.4e12 / IDR_PER_USD_2019 / 1e6
satria_per_gbps_yr = satria_usd_m / 15 / 150          # undiscounted, nominal capacity, includes O&M + financing
n5_capex_annuity = 427.0 / pv_factor(r, T_H) / 160     # capital only, annuitised at the sampled r
model_nominal = pv_cost_geo / (C_geo * ann)            # model cost per nominal Gbps-year (zeta = 1)
# model restricted to SATRIA-like throughput (150 Gbps)
model_150 = pv_cost_geo / (150.0 * ann)
val = dict(satria_total_usd_m=satria_usd_m, satria_usd_m_per_gbps_yr=satria_per_gbps_yr,
           n5_capex_only_median=float(np.median(n5_capex_annuity)),
           model_nominal=summ(model_nominal), model_150Gbps=summ(model_150),
           satria_percentile_in_model150=float(np.mean(model_150 < satria_per_gbps_yr)))
print("VALIDATION", json.dumps(val, indent=1, default=float))

# =====================================================================================
# (B) "Sell the idle capacity abroad" counter-argument for national inclined constellations.
# Required share phi of the out-of-country capacity that must be sold at price p_ext so that the
# net cost of the Indonesian share equals the GEO LCOC:
#   PV_cost - phi * N C (1-eta) p_ext * ann = LCOC_GEO * N C eta zeta * ann
def sell_abroad(lcoc_nat, usable_nat, eta, zeta=u):
    pv = lcoc_nat * usable_nat * ann                    # PV of all costs
    raw_capacity = usable_nat / (eta * zeta)            # N * C
    p_ext = rng.uniform(0.5, 1.5, NS) * np.median(lcoc_geo)   # foreign wholesale price, GEO-parity +/-50%
    need = pv - lcoc_geo * usable_nat * ann
    phi = need / (raw_capacity * (1 - eta) * p_ext * ann)
    ext_gbps = phi * raw_capacity * (1 - eta)
    rev = phi * raw_capacity * (1 - eta) * p_ext        # USD M per year of foreign revenue needed
    return dict(phi=summ(phi), P_phi_above_fill=float(np.mean(phi > zeta)),
                foreign_gbps=summ(ext_gbps), foreign_revenue_usd_m_per_yr=summ(rev),
                ratio_foreign_to_domestic_gbps=summ(ext_gbps / usable_nat))
sell = {"LEO-sov-53": sell_abroad(lcoc_leo_53, usable_leo_53, eta_53),
        "LEO-sov-20": sell_abroad(lcoc_leo_20, usable_leo_20, eta_20)}
print("SELL ABROAD", json.dumps(sell, indent=1, default=float))
json.dump(dict(validation=val, sell_abroad=sell), open("results/econ_extra.json", "w"), indent=1, default=float)
