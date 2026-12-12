"""Geometry, latency and ITU-R propagation analysis for 20 Indonesian sites.

Outputs: results/prop_sites.csv, results/prop_outage.json
"""
import json, os, warnings
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # resolve results/ from any cwd
import numpy as np
import itur
from common import SITES, GEO_SLOTS, geo_elevation, slant_range, bentpipe_rtt_ms

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

H_LEO, H_MEO = 550.0, 8062.0
EL_LEO = (40.0, 25.0)      # typical / minimum operating elevation for LEO
EL_MEO = (35.0, 20.0)      # typical / minimum operating elevation for MEO
FREQS = {"C": 4.0, "Ku": 12.0, "Ka": 20.0}
PS = [1.0, 0.5, 0.1, 0.05]          # % of average year
D_ANT = {"GEO": 1.2, "LEO": 0.6, "MEO": 0.8}

def att(lat, lon, f, el, p, D):
    a = itur.atmospheric_attenuation_slant_path(lat, lon, f, el, p, D)
    return float(a.value)

rows = []
for name, lat, lon, reg in SITES:
    e113, d113 = geo_elevation(lat, lon, GEO_SLOTS["113E"])
    e146, d146 = geo_elevation(lat, lon, GEO_SLOTS["146E"])
    R001 = float(itur.models.itu837.rainfall_rate(lat, lon, 0.01).value)
    row = dict(site=name, lat=lat, lon=lon, region=reg, el113=float(e113), el146=float(e146),
               d113=float(d113), d146=float(d146), R001=R001)
    el_geo = max(e113, e146)
    row["el_geo"] = float(el_geo)
    for band, f in FREQS.items():
        for p in PS:
            row[f"A_GEO_{band}_{p}"] = att(lat, lon, f, el_geo, p, D_ANT["GEO"])
            row[f"A_LEO40_{band}_{p}"] = att(lat, lon, f, EL_LEO[0], p, D_ANT["LEO"])
            row[f"A_LEO25_{band}_{p}"] = att(lat, lon, f, EL_LEO[1], p, D_ANT["LEO"])
            row[f"A_MEO35_{band}_{p}"] = att(lat, lon, f, EL_MEO[0], p, D_ANT["MEO"])
    rows.append(row)
    print(name, round(el_geo, 1), round(R001, 1), round(row["A_GEO_Ka_0.1"], 1), round(row["A_LEO25_Ka_0.1"], 1))

import csv
with open("results/prop_sites.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

# ---- Outage probability vs fade margin (Ka 20 GHz) -------------------------
pgrid = np.logspace(np.log10(0.01), np.log10(5.0), 22)
margins = np.arange(2, 31, 1.0)
cases = {"GEO": (None, 20.0), "MEO": (EL_MEO[0], 20.0), "LEO": (EL_LEO[0], 20.0), "LEO_min": (EL_LEO[1], 20.0),
         "GEO_Ku": (None, 12.0), "LEO_Ku": (EL_LEO[0], 12.0), "LEO_Ku_min": (EL_LEO[1], 12.0), "GEO_C": (None, 4.0)}
out = {"margins": margins.tolist(), "sites": [s[0] for s in SITES]}
for case, (el, f) in cases.items():
    curves = []
    for (name, lat, lon, reg), r in zip(SITES, rows):
        e = r["el_geo"] if el is None else el
        D = D_ANT["GEO" if case.startswith("GEO") else ("MEO" if case == "MEO" else "LEO")]
        A = np.array([att(lat, lon, f, e, p, D) for p in pgrid])
        logp = np.interp(margins, A[::-1], np.log10(pgrid[::-1]), left=np.log10(5.0), right=np.log10(0.01))
        curves.append((10**logp).tolist())
    out[case] = curves
    cm = np.array(curves)
    print(case, "median outage% at 6/10 dB:", np.median(cm[:, 4]), np.median(cm[:, 8]))

# ---- Latency ---------------------------------------------------------------
lat_res = {}
d_gw113 = rows[5]["d113"]   # Jakarta gateway towards 113E
rtt_geo = [bentpipe_rtt_ms(r["d113"] if r["el113"] >= r["el146"] else r["d146"],
                           d_gw113 if r["el113"] >= r["el146"] else rows[5]["d146"]) for r in rows]
lat_res["GEO_sites_ms"] = rtt_geo
for nm, h, (e_typ, e_min) in [("LEO", H_LEO, EL_LEO), ("MEO", H_MEO, EL_MEO)]:
    lat_res[nm] = {"zenith": bentpipe_rtt_ms(h, h),
                   "typ": bentpipe_rtt_ms(slant_range(h, e_typ), slant_range(h, e_typ)),
                   "min": bentpipe_rtt_ms(slant_range(h, e_min), slant_range(h, e_min))}
lat_res["GEO_min_max"] = [min(rtt_geo), max(rtt_geo)]
print(json.dumps(lat_res["LEO"]), json.dumps(lat_res["MEO"]), lat_res["GEO_min_max"])
out["latency"] = lat_res
json.dump(out, open("results/prop_outage.json", "w"), indent=1)
