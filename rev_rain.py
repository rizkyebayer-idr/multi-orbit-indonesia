"""Rain-intensification analysis: how changing rainfall affects satellite operation and
whether the recommended architecture keeps its resilience.

Scenarios: the ITU-R P.837 0.01%-exceeded rain rate R001 at every site is scaled by s = 1.0 ... 1.3
(wet La Nina years and the projected intensification of short-duration extremes), and annual
statistics are converted to worst-month statistics with ITU-R P.841 (p = 0.30 p_w^1.15).
For every scenario we compute, per site, the annual outage at a fixed fade margin for the links used
by each architecture, and the outage of a dual-path (multi-orbit, multi-band) terminal under two
bounds: fully correlated fading (same rain cell, outage = min of the paths) and independent fading.
Output: results/rev_rain.json
"""
import json, os, warnings
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import itur
from common import SITES, GEO_SLOTS, geo_elevation

warnings.filterwarnings("ignore")
SCALES = [1.0, 1.1, 1.2, 1.3]
PGRID = np.logspace(np.log10(0.005), np.log10(5.0), 24)
MARGINS = np.arange(2, 31, 1.0)
CASES = {  # name: (elevation or None for GEO, frequency GHz, antenna m)
    "GEO_Ka": (None, 20.0, 1.2), "GEO_Ku": (None, 12.0, 1.2), "GEO_C": (None, 4.0, 1.2),
    "LEO_Ku40": (40.0, 12.0, 0.6), "LEO_Ku25": (25.0, 12.0, 0.6), "LEO_Ka40": (40.0, 20.0, 0.6),
    "MEO_Ka35": (35.0, 20.0, 0.8)}


def outage_curve(lat, lon, f, el, D, R001):
    A = np.array([float(itur.atmospheric_attenuation_slant_path(lat, lon, f, el, p, D, R001=R001).value)
                  for p in PGRID])
    logp = np.interp(MARGINS, A[::-1], np.log10(PGRID[::-1]), left=np.log10(5.0), right=np.log10(0.005))
    return (10 ** logp), A


out = {"scales": SCALES, "margins": MARGINS.tolist(), "pgrid": PGRID.tolist(), "sites": [s[0] for s in SITES],
       "curves": {}, "A01": {}}
for s in SCALES:
    out["curves"][str(s)] = {}
    out["A01"][str(s)] = {}
    for case, (el, f, D) in CASES.items():
        cur, a01 = [], []
        for name, lat, lon, _ in SITES:
            e = max(geo_elevation(lat, lon, GEO_SLOTS["113E"])[0], geo_elevation(lat, lon, GEO_SLOTS["146E"])[0]) \
                if el is None else el
            R001 = float(itur.models.itu837.rainfall_rate(lat, lon, 0.01).value) * s
            c, A = outage_curve(lat, lon, f, e, D, R001)
            cur.append(c.tolist())
            a01.append(float(np.interp(np.log10(0.1), np.log10(PGRID), A)))
        out["curves"][str(s)][case] = cur
        out["A01"][str(s)][case] = a01
        print(s, case, "median outage% @10 dB:", round(float(np.median(np.array(cur)[:, 8])), 3), flush=True)


def worst_month(p):
    """ITU-R P.841 global conversion p = 0.30 p_w^1.15 (p, p_w in %)."""
    return np.minimum((np.asarray(p) / 0.30) ** (1 / 1.15), 100.0)


summary = {}
mi = int(np.where(MARGINS == 10)[0][0])
ARCH = {"A1 GEO-only (Ka)": ["GEO_Ka"], "A1 GEO-only (Ka + C fallback)": ["GEO_Ka", "GEO_C"],
        "A2/A3 LEO-only (Ku)": ["LEO_Ku40"], "A4 MEO-only (Ka)": ["MEO_Ka35"],
        "A5 GEO Ka + LEO Ku": ["GEO_Ka", "LEO_Ku40"], "A6 GEO Ka + LEO Ku + MEO Ka": ["GEO_Ka", "LEO_Ku40", "MEO_Ka35"]}
for s in SCALES:
    C = {k: np.array(v)[:, mi] for k, v in out["curves"][str(s)].items()}      # % of year, per site
    row = {}
    for a, links in ARCH.items():
        P = np.array([C[l] for l in links])
        corr = P.min(axis=0)
        ind = np.prod(P / 100.0, axis=0) * 100.0
        row[a] = dict(corr_median=float(np.median(corr)), corr_max=float(np.max(corr)),
                      ind_median=float(np.median(ind)),
                      corr_worst_month_median=float(np.median(worst_month(corr))),
                      corr_hours_median=float(np.median(corr)) * 87.66,
                      sites_meeting_999=int(np.sum(corr <= 0.1)))
    row["link_median"] = {k: float(np.median(v)) for k, v in C.items()}
    row["link_worst_month_median"] = {k: float(np.median(worst_month(v))) for k, v in C.items()}
    row["A01_median"] = {k: float(np.median(v)) for k, v in out["A01"][str(s)].items()}
    summary[str(s)] = row
out["summary"] = summary
json.dump(out, open("results/rev_rain.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
