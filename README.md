# Multi-orbit satellite architectures for a national service area: Indonesia

Code, input ranges, random seeds and stored outputs for the study
**"LEO, MEO, GEO, or Multi-Orbit? A Techno-Economic and Policy Assessment of Satellite
Architectures for the Indonesian Archipelago"** (manuscript under review).

The pipeline couples four model layers under one common constraint set:

| Layer | What it computes | Scripts |
|---|---|---|
| L1 Physical | Link geometry and latency, ITU-R rain attenuation at 20 sites, constellation sizing, geographic utilization factor η | `prop.py`, `coverage.py`, `elev.py`, `rev_rain.py`, `rev_eta_cost.py` |
| L2 Techno-economic | Monte Carlo levelized cost of usable capacity (LCOC), contract calibration, industry-trend scenarios | `econ.py`, `rev_eta_cost.py` |
| L3 Allocation | Orbital-mix linear program, fixed-charge MILP with indivisible rings, curtailment stress test, out-of-sample test | `lp.py`, `mixlib.py`, `sens.py`, `rev_mix.py` |
| L4 Decision | CRITIC/entropy weights, TOPSIS, VIKOR, SAW, PROMETHEE II, SMAA-2, weight sensitivity of the mix | `mcda.py`, `rev_mix.py` |

Shared constants (service box, sites, GEO slots, physical constants) are in `common.py`.
Figures are produced by `figs.py` and `rev_figs.py`.

## Installation

Python 3.11 or later:

```
pip install -r requirements.txt
```

`itur` is the import name of ITU-Rpy (≥ 0.4.0); it is only needed by `prop.py` and `rev_rain.py`.

## Reproducing the results

```
python run_all.py --list                 # show all stages
python run_all.py --skip-coverage        # full run, reusing the stored Walker search (~15 min)
python run_all.py                        # full run including the Walker search (~55 min)
python run_all.py --only figs --only rev-figs   # figures only, from the stored results
```

Every stage reads the JSON written by the stages before it, so the order in `run_all.py`
matters. All random number generators are seeded (`econ.py` 20261007, `lp.py` 7, `mcda.py` 99),
so a full run reproduces the stored outputs in `results/` up to floating-point precision.
Data figures are written as vector PDF to `figures/` (override with the environment variable
`FIGDIR`).

The map of the study sites (`fig_map.pdf`) needs the Natural Earth countries GeoJSON
(`ne_110m_admin_0_countries.geojson`, https://www.naturalearthdata.com/), which is not
redistributed here:

```
python run_all.py --only figs --geojson path/to/ne_110m_admin_0_countries.geojson
```

## Stored outputs (`results/`)

| File | Content |
|---|---|
| `prop_sites.csv`, `prop_outage.json` | Attenuation, geometry, round-trip time and outage versus margin at every site |
| `coverage.json`, `elev.json` | Utilization factor η, ring sizes, Walker minima, best-elevation statistics |
| `econ.json`, `econ_extra.json`, `econ_samples.npz` | LCOC distributions (20,000 paired draws), contract calibration, resale test |
| `lp.json`, `sens.json` | Orbital-mix LP, policy sweeps, latency/demand/contract scenarios |
| `mcda.json`, `mcda_relaxed.json` | Decision matrix, weights, rankings, SMAA-2 acceptability indices |
| `rev_rain.json` | Rain scaling, worst-month and dual-path outage |
| `rev_eta_cost.json` | Footprint bounds of η and industry-trend cost scenarios |
| `rev_mix.json` | MILP with indivisible rings, curtailment stress test, out-of-sample test, portfolio weights |

## Adapting the method to another country or service area

Replace the country-specific inputs; no model equation needs to change:

| Input | File |
|---|---|
| Service box, sites, GEO slots | `common.py` (`SITES`, `BOX_LON`, `BOX_LAT`, `GEO_SLOTS`) |
| Candidate orbits, minimum elevation, latitude band | `coverage.py`, `elev.py` |
| Cost ranges, discount rate, horizon, contracts for calibration | `econ.py` |
| Use cases, demand, eligibility, lease ranges | `lp.py` (`USES`, `OPTS`), `mixlib.py` |
| Rubrics, weight profiles, SMAA draws | `mcda.py` |
| Rain scaling and availability target | `rev_rain.py` |

## License

- Code (`*.py`): MIT License, see [`LICENSE`](LICENSE).
- Stored outputs (`results/`) and figures (`figures/`): Creative Commons Attribution 4.0
  International (CC BY 4.0), see [`LICENSE-DATA`](LICENSE-DATA).

Third-party data are not redistributed: ITU-R coefficient tables are provided by the ITU-Rpy
package, and the Natural Earth map data must be downloaded separately.

## Citation

If you use this code or these results, please cite the associated article (reference to be
added upon publication).
