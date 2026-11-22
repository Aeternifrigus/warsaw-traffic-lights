"""Best fixed plan found for each rush hour:  python tune_fixed.py"""
import json
import numpy as np
from sim import make_trips, run_pressure, score, tune
from world import load

city, paths, x, N, R, _, _ = load()
out = {}
for p, name in enumerate(("AM", "PM")):
    pl, cyc, off, base, c = tune(N, city, R, paths, x[p], rounds=400)
    print(f"{name}: textbook {base:.1f} -> tuned {c:.1f} s/car, {cyc} s cycle", flush=True)
    out[name] = dict(plan=pl.tolist(), cycle=int(cyc), offset=off.tolist())
tr = [make_trips(paths, x[p], 900) for p in (0, 1)]
g = {s: np.mean([score(run_pressure(N, R, t, float(s))).mean() for t in tr]) for s in (4, 10, 20, 30, 40, 60, 90)}
print("max-pressure by reluctance to switch:", {k: round(v, 1) for k, v in g.items()})
out["pressure_stay"] = min(g, key=g.get)
json.dump(out, open("models/fixed_plans.json", "w"))
