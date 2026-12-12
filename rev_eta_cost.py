"""Robustness analyses of the geographic utilization factor and of the LEO/GEO cost ratio.

(A) Physical interpretation of eta.  eta (sub-satellite point inside the national box) is compared with
    two footprint-based definitions computed from the same long-run orbital statistics:
      eta_fp  - share of the satellite's coverage-cap AREA (elevation >= eps_min) that lies over the
                national service area: the capacity share if beams are spread over the footprint;
      eta_vis - share of time the satellite sees ANY point of the national area at >= eps_min: a strict
                upper bound that assumes every satellite can steer all its capacity onto Indonesia
                whenever any part of the country is in view.
    Service AVAILABILITY (continuous coverage) is a separate, binding constraint handled by constellation
    sizing; eta measures the share of fleet CAPACITY that can be sold over the country.
(B) Robustness of the LEO/GEO cost ratio to falling launch prices, mass manufacturing and higher
    per-satellite throughput.
Output: results/rev_eta_cost.json
"""
import json, os, io, contextlib
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import econ as E          # re-runs the (seeded, deterministic) techno-economic model
from common import BOX_LAT, BOX_LON, central_angle

out = {}
rng = np.random.default_rng(31)

# ------------------------------------------------------------------ (A) eta bounds
GRID = 0.25
glon = np.arange(60, 180 + 1e-9, GRID); glat = np.arange(-45, 40 + 1e-9, GRID)
GL, GA = np.meshgrid(glon, glat)
GL, GA = GL.ravel(), GA.ravel()
GW = np.cos(np.radians(GA))                                  # area weight
INBOX = (GA >= BOX_LAT[0]) & (GA <= BOX_LAT[1]) & (GL >= BOX_LON[0]) & (GL <= BOX_LON[1])
sinGA, cosGA = np.sin(np.radians(GA)).astype(np.float32), np.cos(np.radians(GA)).astype(np.float32)
radGL = np.radians(GL).astype(np.float32)


def eta_bounds(inc, h, el_min=25.0, n=2_000_000):
    th = central_angle(h, el_min)
    uu = rng.uniform(0, 2 * np.pi, n)
    lat = np.degrees(np.arcsin(np.sin(np.radians(inc)) * np.sin(uu)))
    lon = rng.uniform(-180, 180, n) % 360
    near = (lon > BOX_LON[0] - th - 1) & (lon < BOX_LON[1] + th + 1) & \
           (lat > BOX_LAT[0] - th - 1) & (lat < BOX_LAT[1] + th + 1)
    eta = np.mean((lat >= BOX_LAT[0]) & (lat <= BOX_LAT[1]) & (lon >= BOX_LON[0]) & (lon <= BOX_LON[1]))
    la, lo = lat[near], lon[near]
    if len(la) > 6000:
        sel = rng.choice(len(la), 6000, replace=False)
        scale = len(la) / 6000
        la, lo = la[sel], lo[sel]
    else:
        scale = 1.0
    cth = np.cos(np.radians(th))
    fp_sum, vis_sum = 0.0, 0.0
    for k in range(0, len(la), 200):
        sl = np.radians(la[k:k + 200]).astype(np.float32)[:, None]
        sn = np.radians(lo[k:k + 200]).astype(np.float32)[:, None]
        cg = np.sin(sl) * sinGA[None] + np.cos(sl) * cosGA[None] * np.cos(radGL[None] - sn)
        cap = cg >= cth
        w_cap = (cap * GW[None]).sum(1)
        w_in = (cap & INBOX[None]).astype(np.float32) @ GW.astype(np.float32)
        fp_sum += float(np.sum(w_in / np.maximum(w_cap, 1e-9)))
        vis_sum += float(np.sum((cap & INBOX[None]).any(1)))
    return dict(inc=inc, h=h, theta=th, eta=float(eta), eta_fp=fp_sum * scale / n, eta_vis=vis_sum * scale / n)


designs = {"53deg_550km": (53.0, 550.0), "20deg_550km": (20.0, 550.0), "equatorial_1100km": (0.0, 1100.0)}
out["eta_bounds"] = {k: eta_bounds(*v) for k, v in designs.items()}
for k, v in out["eta_bounds"].items():
    print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})

# cost ratio of national designs to GEO under each eta definition (LCOC scales with 1/eta)
ratio = {}
for key, lc, eta0 in [("53deg_550km", E.lcoc_leo_53, E.eta_53), ("20deg_550km", E.lcoc_leo_20, E.eta_20),
                      ("equatorial_1100km", E.lcoc_leo_eq, E.eta_ring)]:
    b = out["eta_bounds"][key]
    ratio[key] = {d: float(np.median(lc * eta0 / b[d] / E.lcoc_geo)) for d in ("eta", "eta_fp", "eta_vis")}
    ratio[key]["eta_closed_form"] = float(eta0)
out["ratio_by_eta_definition"] = ratio
print(json.dumps(ratio, indent=1))

# worked example of the closed form for the 53 deg shell
si = np.sin(np.radians(53))
a7, a12 = np.degrees(np.arcsin(np.sin(np.radians(7)) / si)), np.degrees(np.arcsin(np.sin(np.radians(12)) / si))
out["worked_example_53"] = dict(asin_n=a7, asin_s=a12, lat_frac=(a7 + a12) / 180, lon_frac=48 / 360,
                                 eta=48 / 360 * (a7 + a12) / 180)

# ------------------------------------------------------------------ (B) cost-trend scenarios
NS = E.NS
r, u, ann = E.r, E.u, E.ann


def geo_lcoc(space_mult=1.0, C=None):
    C = E.C_geo if C is None else C
    space = E.capex_geo_space * space_mult
    opex = (E.opex_geo / (E.capex_geo_space + E.capex_geo_ground)) * (space + E.capex_geo_ground)
    pv = space + E.capex_geo_ground + opex * ann
    return pv / (C * u * ann)


def scen(launch=None, manuf=False, thr=False, geo_launch_cut=False, zero_space=False, geo_thr=False):
    base = dict(E.leo_common)
    b53 = dict(E.leo53)
    for d in (base, b53):
        if launch is not None:
            d["launch_kg"] = rng.uniform(*launch, NS)
        if manuf:
            d["c1"] = d["c1"] * 0.5
            d["b_learn"] = rng.uniform(0.75, 0.85, NS)
        if thr:
            d["C_sat"] = rng.triangular(40, 80, 150, NS)
        if zero_space:
            d["c1"] = np.full(NS, 1e-9); d["launch_kg"] = np.zeros(NS)
    g = geo_lcoc(1 - rng.uniform(0.12, 0.18, NS) if geo_launch_cut else 1.0,
                 rng.triangular(300, 500, 1000, NS) if geo_thr else None)
    res = {}
    for name, N, eta, d in [("equatorial ring (21)", E.N_ring, E.eta_ring, base),
                            ("consortium ring", E.N_ring, E.eta_share, base),
                            ("20deg Walker (200)", E.N_w20, E.eta_20, b53),
                            ("53deg Walker (456)", E.N_w53, E.eta_53, b53)]:
        lc, _, _ = E.ngso(N, eta=eta, **d)
        rr = lc / g
        res[name] = dict(lcoc_median=float(np.median(lc)), ratio_median=float(np.median(rr)),
                         ratio_p5=float(np.percentile(rr, 5)), ratio_p95=float(np.percentile(rr, 95)),
                         P_cheaper=float(np.mean(rr < 1)))
    res["GEO_lcoc_median"] = float(np.median(g))
    return res


S = {"S0 baseline": scen(),
     "S1 launch price 0.2-1.0 kUSD/kg (GEO capex -12..18%)": scen(launch=(200, 1000), geo_launch_cut=True),
     "S2 mass manufacturing (q1 x0.5, learning 0.75-0.85)": scen(manuf=True),
     "S3 next-gen throughput 40-150 Gbps/sat": scen(thr=True),
     "S4 = S1+S2+S3 combined": scen(launch=(200, 1000), manuf=True, thr=True, geo_launch_cut=True),
     "S6 = S4 with next-gen GEO (300-1000 Gbps)": scen(launch=(200, 1000), manuf=True, thr=True, geo_launch_cut=True, geo_thr=True),
     "S5 free satellites and launch (ground + operations only)": scen(zero_space=True)}
out["cost_trend"] = S
for k, v in S.items():
    print(k, {n: (round(x["ratio_median"], 2), round(x["P_cheaper"], 3)) for n, x in v.items() if isinstance(x, dict)})
json.dump(out, open("results/rev_eta_cost.json", "w"), indent=1)
