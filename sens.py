"""Sensitivity of the orbital mix to the latency threshold and to the demand scenario.
Outputs: results/sens.json  (run with and without RELAX_LATENCY=1 is handled internally)"""
import json, copy, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # before importing lp, which loads results/
os.makedirs("results", exist_ok=True)
import numpy as np
import lp as LPM

BASE_USES = copy.deepcopy(LPM.USES)
N = 1000
out = {}

def run(tag, uses, scale=None, sigma=0.5, rho=0.5):
    LPM.USES[:] = uses
    LPM.rng = np.random.default_rng(7)          # common random numbers across scenarios
    if scale is not None:
        orig = LPM.sample_params

        def patched(i, consortium=False):
            D, cost, cap, beta = orig(i, consortium)
            return D * scale, cost, cap, beta
        LPM.sample_params = patched
    r = LPM.run_mc(N, sigma, rho)
    if scale is not None:
        LPM.sample_params = orig
    tot_D = sum(u[2] for u in uses) * (1.0 if scale is None else float(np.mean(scale)))
    out[tag] = dict(share=r["share_mean"], cost=r["cost_mean"], cost_p5=r["cost_p5"], cost_p95=r["cost_p95"],
                    unmet=r["unmet_mean"], p_used=r["p_used"], total_demand=tot_D,
                    cost_per_gbps=r["cost_mean"] / tot_D)
    geo = r["share_mean"]["G0"] + r["share_mean"]["G1"]
    leo = r["share_mean"]["LL"] + r["share_mean"]["LS"]
    print(f"{tag:28s} GEO {geo:.3f} LEO {leo:.3f} MEO {r['share_mean']['ML']:.3f} LS {r['share_mean']['LS']:.3f} "
          f"cost {r['cost_mean']:.1f} unmet {r['unmet_mean']:.2f}")

run("baseline", copy.deepcopy(BASE_USES))
# --- latency threshold: GEO allowed for interactive 3T broadband as a degraded service
relaxed = copy.deepcopy(BASE_USES)
relaxed[2] = ("U3", "Interactive 3T broadband", 100, ["G0", "G1", "LL", "LS", "ML"], False, False)
run("latency_relaxed", relaxed)
# relaxed + strategic delay-critical traffic may use MEO (RTT ~150 ms)
relaxed2 = copy.deepcopy(relaxed)
relaxed2[7] = ("U8", "Strategic, delay-critical", 10, ["LL", "LS", "ML"], True, True)
run("latency_relaxed_plus_MEO_U8", relaxed2)
# --- demand level: uniform scaling of all classes
for s in [0.5, 1.5, 2.0, 3.0]:
    run(f"demand_x{s}", copy.deepcopy(BASE_USES), scale=s)
# --- demand composition: interactive and mobility classes double (latency-hungry future)
comp = copy.deepcopy(BASE_USES)
for i in (2, 3, 4, 8):
    u = comp[i]; comp[i] = (u[0], u[1], u[2] * 2, u[3], u[4], u[5])
run("interactive_mobility_x2", comp)
# --- demand composition: broadcast and backhaul shrink as terrestrial networks expand
comp2 = copy.deepcopy(BASE_USES)
for i in (1, 9):
    u = comp2[i]; comp2[i] = (u[0], u[1], u[2] * 0.5, u[3], u[4], u[5])
run("backhaul_broadcast_x0.5", comp2)
LPM.USES[:] = BASE_USES
json.dump(out, open("results/sens.json", "w"), indent=1)
