"""Distribution of the best (highest) available elevation angle at the 20 Indonesian sites
for representative constellations. Outputs results/elev.json"""
import json
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
import numpy as np
from common import SITES, RE, orbital_period_min, geo_elevation

OMEGA_E = 360.0 / 86164.0905

def walker_ecef(h, inc, T, P, F, t):
    S = T // P
    n = 360.0 / (orbital_period_min(h) * 60)
    xs = []
    for p in range(P):
        raan = np.radians(360.0 * p / P)
        for s in range(S):
            u = np.radians(360.0 * s / S + 360.0 * F * p / T + n * t)
            i = np.radians(inc)
            # ECI
            x = np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(i)
            y = np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(i)
            z = np.sin(u) * np.sin(i)
            th = np.radians(OMEGA_E * t)
            xe = np.cos(th) * x + np.sin(th) * y
            ye = -np.sin(th) * x + np.cos(th) * y
            xs.append(np.stack([xe, ye, z], -1) * (RE + h))
    return np.stack(xs, 1)  # (time, sat, 3)

def best_elev(h, inc, T, P, F, days=1.0, dt=60.0):
    t = np.arange(0, days * 86400, dt)
    pos = walker_ecef(h, inc, T, P, F, t)
    out = []
    for name, lat, lon, _ in SITES:
        la, lo = np.radians(lat), np.radians(lon)
        g = RE * np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        up = g / np.linalg.norm(g)
        v = pos - g
        el = np.degrees(np.arcsin((v @ up) / np.linalg.norm(v, axis=-1)))
        out.append(el.max(axis=1))
    return np.array(out)   # (site, time)

res = {}
designs = {"LEO dense 53deg (72x22, 550 km)": (550, 53.0, 1584, 72, 39),
           "LEO min 53deg (19x24, 550 km)": (550, 53.0, 456, 19, 1),
           "LEO equatorial ring (21, 1100 km)": (1100, 0.0, 21, 1, 0),
           "MEO equatorial ring (8, 8062 km)": (8062, 0.0, 8, 1, 0)}
for k, (h, inc, T, P, F) in designs.items():
    e = best_elev(h, inc, T, P, F)
    res[k] = dict(median=float(np.median(e)), p10=float(np.percentile(e, 10)),
                  p90=float(np.percentile(e, 90)), min=float(e.min()),
                  frac_below25=float(np.mean(e < 25)), site_median=np.median(e, axis=1).tolist())
    print(k, {kk: round(vv, 2) for kk, vv in res[k].items() if kk != "site_median"})
ge = [max(geo_elevation(lat, lon, 113)[0], geo_elevation(lat, lon, 146)[0]) for _, lat, lon, _ in SITES]
res["GEO"] = dict(median=float(np.median(ge)), min=float(np.min(ge)), max=float(np.max(ge)))
print("GEO", res["GEO"])
json.dump(res, open("results/elev.json", "w"), indent=1)
