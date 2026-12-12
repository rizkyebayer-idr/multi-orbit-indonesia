#!/usr/bin/env python3
"""Reproduce every number, table entry and figure of the manuscript.

The pipeline is a fixed chain: each stage reads the JSON dumped by the stages before it,
so the order below matters.  All random number generators are seeded, so a full run
reproduces the published values (up to the last floating-point digit, which depends on the
numpy version).

Typical use
-----------
    python run_all.py --geojson ne_110m_admin_0_countries.geojson   # full run
    python run_all.py --skip-coverage                               # reuse results/coverage.json
    python run_all.py --only mcda --only figs                       # single stages
    python run_all.py --list                                        # show the stage table

Stage runtimes on a normal laptop: prop.py and coverage.py dominate (coverage.py spends
around 40 min in the Walker constellation search); everything else takes a minute or two
each and figs.py takes a few seconds.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

# name, script, environment overrides, short description
STEPS = [
    ("prop", "prop.py", {},
     "ITU-R propagation, link geometry and latency at the 20 study sites"),
    ("coverage", "coverage.py", {},
     "constellation sizing and the geographic utilisation factor eta (slow, ~40 min)"),
    ("elev", "elev.py", {},
     "distribution of the best elevation angle per site and constellation"),
    ("econ", "econ.py", {},
     "Monte Carlo levelised cost of usable capacity plus the SATRIA-1 validation"),
    ("lp", "lp.py", {},
     "linear program that allocates the ten use cases to the five supply options"),
    ("mcda", "mcda.py", {},
     "nine-criterion MCDA (CRITIC, entropy, TOPSIS, VIKOR) and SMAA-2"),
    ("sens", "sens.py", {},
     "sensitivity of the orbital mix to the latency rule and to demand scenarios"),
    ("mcda-relaxed", "mcda.py", {"RELAX_LATENCY": "1"},
     "SMAA rerun with GEO allowed to serve interactive broadband (-> mcda_relaxed.json)"),
    ("rev-rain", "rev_rain.py", {},
     "rain intensification, worst-month statistics and dual-path outage"),
    ("rev-eta-cost", "rev_eta_cost.py", {},
     "footprint bounds of eta and industry-trend cost scenarios"),
    ("rev-mix", "rev_mix.py", {},
     "fixed-charge MILP, curtailment stress test, out-of-sample test, portfolio weights"),
    ("figs", "figs.py", {},
     "data figures as vector PDF in figures/ (pass --geojson for the map)"),
    ("rev-figs", "rev_figs.py", {},
     "resilience and weight-sensitivity figures in figures/"),
]

SLOW = {"coverage"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run the analysis pipeline of the multi-orbit Indonesia study.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--geojson", metavar="PATH",
                    help="Natural Earth countries GeoJSON used to draw fig_map.pdf "
                         "(ne_110m_admin_0_countries.geojson). Without it the map is skipped.")
    ap.add_argument("--only", action="append", metavar="STAGE",
                    help="run this stage only; may be repeated")
    ap.add_argument("--skip", action="append", metavar="STAGE", default=[],
                    help="skip this stage; may be repeated")
    ap.add_argument("--skip-coverage", action="store_true",
                    help="shorthand for --skip coverage (reuse the stored coverage.json)")
    ap.add_argument("--list", action="store_true", help="list the stages and exit")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    if args.list:
        print(f"{'stage':14s} {'script':13s} {'slow':5s} description")
        for name, script, env, desc in STEPS:
            slow = "yes" if name in SLOW else ""
            extra = " [env " + ", ".join(f"{k}={v}" for k, v in env.items()) + "]" if env else ""
            print(f"{name:14s} {script:13s} {slow:5s} {desc}{extra}")
        return 0

    selected = [s for s in STEPS if (not args.only or s[0] in args.only)]
    skipped = set(args.skip) | (SLOW if args.skip_coverage else set())
    if args.only:
        missing = set(args.only) - {s[0] for s in STEPS}
        if missing:
            print(f"unknown stage(s): {', '.join(sorted(missing))}", file=sys.stderr)
            return 2

    geojson = Path(args.geojson).expanduser().resolve() if args.geojson else None
    if geojson and not geojson.exists():
        print(f"geojson not found: {geojson}", file=sys.stderr)
        return 2

    Path(HERE / "results").mkdir(exist_ok=True)
    Path(HERE / "figures").mkdir(parents=True, exist_ok=True)

    failures = []
    for name, script, env_overrides, desc in selected:
        if name in skipped:
            print(f"[skip] {name:14s} {desc}")
            continue
        cmd = [PY, str(HERE / script)]
        if name == "figs" and geojson:
            cmd.append(str(geojson))
        env = dict(os.environ, **env_overrides)
        print(f"[run ] {name:14s} {desc}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=HERE, env=env)
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {name} exited with code {proc.returncode} after {dt:.1f}s", file=sys.stderr)
            failures.append(name)
            break
        print(f"[ ok ] {name:14s} {dt:6.1f}s", flush=True)

    if failures:
        print("\nPipeline stopped. Fix the failing stage and rerun with --only <stage>.",
              file=sys.stderr)
        return 1

    print("\nPipeline finished. Results are in results/, figures in figures/.")
    if not geojson:
        print("Note: fig_map.pdf was not regenerated (no --geojson given).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
