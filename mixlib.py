"""General orbital-mix solver used by the robustness analyses (rev_mix.py) and by mcda.py.

It generalises lp.solve in four ways:
  * soft_policy   - sovereignty and resilience constraints become soft (penalised shortfall), so the
                    SAME sigma/rho constraint set can be applied to every architecture, including those
                    that cannot satisfy it (e.g. a foreign-LEO-only system has no sovereign option);
  * ring          - the sovereign LEO option becomes a fixed-charge, integer decision: a whole
                    minimum-viable constellation (an equatorial ring) must be bought before any of its
                    capacity can be used (mixed-integer programme, HiGHS);
  * ls_floor      - forces a minimum sovereign-LEO share of national traffic (portfolio generation);
  * pen / no_backup - priority-weighted unmet-demand penalties for emergency re-dispatch.

Variables: y[u,o] primary, b[u,o] backup (critical use cases), U[u] unmet, ss[u] sovereignty shortfall,
rs[k] resilience shortfall, n ring count.
"""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

REGIME = {"G0": "GEO", "G1": "GEO", "LL": "LEO", "LS": "LEO", "ML": "MEO"}
SOV = {"G0", "G1", "LS"}
OPTS = ["G0", "G1", "LL", "LS", "ML"]
# traffic-weighted sovereignty score of each option = mean of the six C9 sub-indicators (mcda.SOVSUB)
SOV_SCORE = {"G0": 0.75, "G1": 0.75, "LL": 0.25, "LS": 0.833, "ML": 0.167}


def solve_mix(D, cost, cap, uses, sigma, rho, beta, allowed=None, M=1e3, soft_policy=False,
              Mpol=1e3, ring=None, ls_floor=0.0, pen=None, no_backup=False):
    allowed = set(OPTS if allowed is None else allowed)
    idx, k = {}, 0
    for ui, u in enumerate(uses):
        for o in u[3]:
            if o not in allowed:
                continue
            idx[("y", ui, o)] = k; k += 1
            if u[4] and not no_backup:
                idx[("b", ui, o)] = k; k += 1
        idx[("U", ui)] = k; k += 1
    pol_rows = []          # (row-builder data) for sovereignty / resilience
    if soft_policy:
        for ui, u in enumerate(uses):
            if u[5] and sigma > 0:
                idx[("ss", ui)] = k; k += 1
    use_ring = ring is not None and "LS" in allowed
    if use_ring:
        idx[("n",)] = k; k += 1
    # resilience groups
    res_groups = []
    if rho > 0 and not no_backup:
        for ui, u in enumerate(uses):
            if not u[4]:
                continue
            el = [o for o in u[3] if o in allowed]
            if not el:
                continue
            regs = sorted(set(REGIME[o] for o in el))
            all_regs = set(REGIME[o] for o in u[3])
            groups = [[o for o in el if REGIME[o] == g] for g in regs] if len(all_regs) > 1 \
                else [[o] for o in el]
            for grp in groups:
                res_groups.append((ui, grp, el))
                if soft_policy:
                    idx[("rs", len(res_groups) - 1)] = k; k += 1
    n = k
    c = np.zeros(n)
    for key, j in idx.items():
        if key[0] == "y":
            c[j] = cost[key[2]] if not (use_ring and key[2] == "LS") else 0.0
        elif key[0] == "b":
            c[j] = beta * (cost[key[2]] if not (use_ring and key[2] == "LS") else 0.0)
        elif key[0] == "U":
            c[j] = M if pen is None else pen[key[1]]
        elif key[0] in ("ss", "rs"):
            c[j] = Mpol
        elif key[0] == "n":
            c[j] = ring["F"]
    A, lo, hi = [], [], []

    def add(row, l, h):
        A.append(row); lo.append(l); hi.append(h)

    for ui, u in enumerate(uses):
        row = np.zeros(n)
        for o in u[3]:
            if ("y", ui, o) in idx:
                row[idx[("y", ui, o)]] = 1
        row[idx[("U", ui)]] = 1
        add(row, D[ui], D[ui])
        if u[5] and sigma > 0:
            row = np.zeros(n)
            for o in u[3]:
                if o in SOV and ("y", ui, o) in idx:
                    row[idx[("y", ui, o)]] = 1
            if soft_policy:
                row[idx[("ss", ui)]] = 1
            add(row, sigma * D[ui], np.inf)
    for gi, (ui, grp, el) in enumerate(res_groups):
        row = np.zeros(n)
        for o in el:
            if o in grp:
                row[idx[("y", ui, o)]] = -rho
            else:
                row[idx[("b", ui, o)]] = 1
        if soft_policy:
            row[idx[("rs", gi)]] = 1
        add(row, 0.0, np.inf)
    for o in OPTS:
        if o not in allowed:
            continue
        row = np.zeros(n)
        for key, j in idx.items():
            if key[0] in ("y", "b") and key[2] == o:
                row[j] = 1
        if o == "LS" and use_ring:
            row[idx[("n",)]] = -ring["K"]
            add(row, -np.inf, 0.0)
        elif np.isfinite(cap.get(o, np.inf)):
            add(row, -np.inf, cap[o])
    if ls_floor > 0 and "LS" in allowed:
        row = np.zeros(n)
        for key, j in idx.items():
            if key[0] == "y" and key[2] == "LS":
                row[j] = 1
        add(row, ls_floor * float(np.sum(D)), np.inf)
    integrality = np.zeros(n)
    ub = np.full(n, np.inf)
    if use_ring:
        integrality[idx[("n",)]] = 1
        ub[idx[("n",)]] = ring.get("nmax", 10)
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(n), ub), options={"disp": False, "mip_rel_gap": 1e-6})
    if res.status != 0 or res.x is None:
        return None
    x = res.x
    y = {(ui, o): x[j] for (t, *rest), j in idx.items() if t == "y" for ui, o in [rest]}
    b = {(ui, o): x[j] for (t, *rest), j in idx.items() if t == "b" for ui, o in [rest]}
    U = np.array([x[idx[("U", ui)]] for ui in range(len(uses))])
    ss = sum(x[j] for key, j in idx.items() if key[0] == "ss")
    rs = sum(x[j] for key, j in idx.items() if key[0] == "rs")
    nr = int(round(x[idx[("n",)]])) if use_ring else 0
    svc = 0.0
    for (ui, o), v in y.items():
        svc += (0.0 if (use_ring and o == "LS") else cost[o]) * v
    for (ui, o), v in b.items():
        svc += beta * (0.0 if (use_ring and o == "LS") else cost[o]) * v
    if use_ring:
        svc += ring["F"] * nr
    return dict(obj=res.fun, cost=svc, y=y, b=b, U=U, ss=ss, rs=rs, n=nr)


def usage(r):
    """Planned capacity (primary + backup) per option, Gbps."""
    out = {o: 0.0 for o in OPTS}
    for (ui, o), v in r["y"].items():
        out[o] += v
    for (ui, o), v in r["b"].items():
        out[o] += v
    return out


def shares(r):
    tot = sum(r["y"].values())
    s = {o: 0.0 for o in OPTS}
    for (ui, o), v in r["y"].items():
        s[o] += v / tot
    return s


def sov_index(r):
    s = shares(r)
    return sum(s[o] * SOV_SCORE[o] for o in OPTS)
