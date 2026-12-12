"""Constellation sizing for continuous coverage of Indonesia and the geographic
utilisation factor eta (fraction of fleet capacity located over the national service area).

Outputs: results/coverage.json  (slow: the Walker search needs ~40 min)
"""
import json, itertools, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # resolve results/ from any cwd
os.makedirs("results", exist_ok=True)
import numpy as np
from common import SITES, BOX_LAT, BOX_LON, RE, central_angle, orbital_period_min

OMEGA_E = 360.0 / 86164.0905   # deg/s

PTS = [(s[1], s[2]) for s in SITES] + [(-10.90, 123.10), (5.89, 95.32), (-1.0, 135.5), (-4.5, 137.0)]
PTS = np.array(PTS)

def eta_analytic(inc_deg, box_lat=BOX_LAT, box_lon=BOX_LON):
    """Long-run fraction of time a circular-orbit satellite's sub-point lies in the box."""
    dlon = (box_lon[1] - box_lon[0]) / 360.0
    if inc_deg < 1e-6:
        return dlon if box_lat[0] <= 0 <= box_lat[1] else 0.0
    si = np.sin(np.radians(inc_deg))
    def F(phi):
        x = np.clip(np.sin(np.radians(phi)) / si, -1, 1)
        return 0.5 + np.arcsin(x) / np.pi
    return dlon * (F(box_lat[1]) - F(box_lat[0]))

def walker_positions(h, inc, T, P, F, t):
    """Sub-satellite lat/lon (deg) of a Walker-delta constellation at times t (s). Returns (len(t), T)."""
    S = T // P
    n = 360.0 / (orbital_period_min(h) * 60)  # deg/s
    lat_all, lon_all = [], []
    for p in range(P):
        raan = 360.0 * p / P
        for s in range(S):
            u0 = 360.0 * s / S + 360.0 * F * p / T
            u = np.radians(u0 + n * t)
            i = np.radians(inc)
            lat = np.degrees(np.arcsin(np.sin(i) * np.sin(u)))
            lon = np.degrees(np.arctan2(np.cos(i) * np.sin(u), np.cos(u))) + raan - OMEGA_E * t
            lat_all.append(lat); lon_all.append((lon + 180) % 360 - 180)
    return np.array(lat_all).T, np.array(lon_all).T

def coverage_ok(h, inc, T, P, F, el_min, days=1.0, dt=30.0, frac_required=1.0):
    t = np.arange(0, days * 86400, dt)
    lat, lon = walker_positions(h, inc, T, P, F, t)
    lam = np.radians(central_angle(h, el_min))
    pl = np.radians(PTS[:, 0])[None, None, :]
    pn = np.radians(PTS[:, 1])[None, None, :]
    sl = np.radians(lat)[:, :, None]
    sn = np.radians(lon)[:, :, None]
    cosg = np.sin(pl) * np.sin(sl) + np.cos(pl) * np.cos(sl) * np.cos(pn - sn)
    seen = (cosg >= np.cos(lam)).any(axis=1)        # (time, points)
    frac = seen.mean(axis=0)
    return frac.min() >= frac_required - 1e-9, frac.min()

def ring_size(h, el_min, c_deg):
    lam = central_angle(h, el_min)
    if lam <= c_deg:
        return None
    return int(np.ceil(180.0 / np.degrees(np.arccos(np.cos(np.radians(lam)) / np.cos(np.radians(c_deg))))))

res = {}
# eta vs inclination
incs = np.arange(0, 100.1, 0.5)
res["eta_curve"] = {"inc": incs.tolist(), "eta": [eta_analytic(i) for i in incs]}
res["eta_points"] = {k: eta_analytic(v) for k, v in
                     {"Equatorial (0 deg)": 0, "Starlink 53 deg": 53, "Kuiper 51.9 deg": 51.9,
                      "OneWeb 87.9 deg": 87.9, "SSO 97.6 deg": 97.6, "Low-incl. 15 deg": 15,
                      "LAPAN-A2 6 deg": 6}.items()}
# numeric check of analytic eta for 53 deg, single satellite over 30 days
t = np.arange(0, 30 * 86400, 20.0)
la, lo = walker_positions(550, 53, 1, 1, 0, t)
inbox = (la >= BOX_LAT[0]) & (la <= BOX_LAT[1]) & (lo >= BOX_LON[0]) & (lo <= BOX_LON[1])
res["eta_numeric_53"] = float(inbox.mean())
print("eta 53 analytic", res["eta_points"]["Starlink 53 deg"], "numeric", res["eta_numeric_53"])

# equatorial ring sizing (street of coverage), c = 11.5 deg half-width
ring = {}
for h in [550, 800, 1000, 1100, 1200, 1500, 2000, 8062]:
    for el in [20, 25, 30]:
        ring[f"{h}_{el}"] = ring_size(h, el, 11.5)
res["ring"] = ring
print("ring sizes", ring)

# verify ring designs numerically
for h, el in [(1100, 25), (1200, 25), (8062, 20)]:
    N = ring_size(h, el, 11.5)
    ok, fr = coverage_ok(h, 0.0, N, 1, 0, el)
    okm, frm = coverage_ok(h, 0.0, N - 1, 1, 0, el)
    print(f"ring h={h} el={el}: N={N} ok={ok} ({fr:.3f}); N-1 ok={okm} ({frm:.3f})")
    res[f"ring_check_{h}_{el}"] = [N, bool(ok), float(fr), bool(okm), float(frm)]

# minimal inclined Walker constellations (search) giving continuous coverage of Indonesian points
search = {}
for h, inc in [(550, 53.0), (550, 20.0), (1100, 53.0), (1100, 20.0)]:
    best = None
    for P in range(2, 37):
        for F in sorted(set([0, 1, P // 2])):
            lo_, hi_ = 3, 60
            if not coverage_ok(h, inc, P * hi_, P, F, 25.0, days=1.0, dt=120.0)[0]:
                continue
            while lo_ < hi_:
                mid = (lo_ + hi_) // 2
                if coverage_ok(h, inc, P * mid, P, F, 25.0, days=1.0, dt=120.0)[0]:
                    hi_ = mid
                else:
                    lo_ = mid + 1
            T = P * lo_
            if best is None or T < best[0]:
                best = (T, P, lo_, F)
    if best:
        ok2, fr2 = coverage_ok(h, inc, best[0], best[1], best[3], 25.0, days=2.0, dt=30.0)
        best = best + (bool(ok2), float(fr2))
    search[f"{h}_{inc}"] = best
    print("walker", h, inc, best, flush=True)
res["walker_min"] = search
res["central_angle"] = {f"{h}_{el}": float(central_angle(h, el)) for h in [550, 1100, 1200, 8062]
                        for el in [20, 25, 30, 40]}
json.dump(res, open("results/coverage.json", "w"), indent=1)
