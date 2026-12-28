"""Checks on data the model did not see:  python -m real.validate hidden AM 0 | junctions AM | buses AM
hidden: refit without a sixth of the counters and predict them. junctions: cars entering
281 junctions that ZDM counted in 2023-2026 and that the fit never sees. buses: same timetable, with and without cars."""
import json, sys
import numpy as np
from city import read
from real.fetch import RAW
from real.simulate import World, report, solve
from real.engine import Plan
from real.streets import metres

def errors(seen, real):
    """typical error, correlation of the logs, and total"""
    q = np.log(np.maximum(seen, 10) / real)
    return dict(places=len(q), typical_error=round(float(np.exp(np.median(abs(q))) - 1), 3), correlation=round(float(np.corrcoef(np.log(np.maximum(seen, 10)), np.log(real))[0, 1]), 3), total=round(float(np.sum(seen) / np.sum(real)), 3))


def junctions(W, flow, peak, radius=70.):
    """modelled and counted vehicles per hour that enter each counted junction, over the circle around it"""
    D, G, out = W.D, W.G, []
    for r in read("zdm_junctions_2023_2026.csv"):
        x, y = metres(float(r["lon"]), float(r["lat"]))
        into = G["cars"] & (np.hypot(D.bx - x, D.by - y) < radius) & (np.hypot(D.ax - x, D.ay - y) >= radius)
        if into.any() and float(r["am_peak" if peak == "AM" else "pm_peak"] or 0) > 0:
            out.append((r["junction"], flow[into].sum(), float(r["am_peak" if peak == "AM" else "pm_peak"])))
    return out


if __name__ == "__main__":
    what, peak = sys.argv[1:3]
    W = World()
    if what == "hidden":
        fold = int(sys.argv[3])
        names = sorted({c for *_, c in W.D.obs})
        np.random.default_rng(3).shuffle(names)
        out = set(names[fold::6])
        f = solve(W, peak, 0, set(names) - out, log=lambda *a, **k: None)
        z = np.array([(f[W.D.beside[i]].sum(), (a, p)[peak == "PM"]) for i, a, p, c in W.D.obs if c in out])
        print("SUMMARY hidden", peak, fold, json.dumps(errors(*z.T)))
        for i, a, p, c in W.D.obs:
            if c in out:
                print("HIDDEN", peak, c, (a, p)[peak == "PM"], round(f[W.D.beside[i]].sum()))
    elif what == "junctions":
        J = junctions(W, solve(W, peak, 0, log=lambda *a, **k: None), peak)
        print("SUMMARY junctions", peak, json.dumps(errors(np.array([j[1] for j in J]), np.array([j[2] for j in J]))))
    else:
        Z = np.load(RAW.parent / "runs" / f"{peak}.npz")
        plan = Plan(*(Z["plan_" + k] for k in Plan._fields))
        for name, scale in (("no cars", 0.), ("usual traffic", 1.), ("usual, another day", 1.), ("10% more cars", 1.1)):
            R = W.simulate(Z["x"], Z["ptr"], Z["E"], plan, peak, seed=100 + len(name), scale=scale)
            r = report(W, R, peak)
            print("BUSES", peak, name, json.dumps({k: r[k] for k in ("bus", "tram", "speed_centre_5km_kmh", "counted_flow_median_error")}))
