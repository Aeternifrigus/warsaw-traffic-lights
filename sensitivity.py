"""Does the answer survive different lane assumptions?  python sensitivity.py 0.65   (or 0.85)
The fixed plan is re-tuned for the changed junctions; the agent is not retrained."""
import csv, sys
import numpy as np
import compare as C
from sim import tune
from world import load

if __name__ == "__main__":
    tgt = float(sys.argv[1])
    c, P, x, N, R, added, _ = load(tgt)
    plans = {"pressure_stay": 30}
    for p, k in enumerate(("AM", "PM")):
        pl, cy, off, b, t = tune(N, c, R, P, x[p], rounds=150)
        plans[k] = dict(plan=pl, cycle=cy, offset=off)
    C.init(tgt, plans)
    rows = []
    for d in (0, 1):
        for p, k in enumerate(("Morning", "Evening")):
            z = np.array([C.one((p, d, 7000 + s)) for s in range(10)])[:, :, 0]
            rows.append((tgt, added, C.DAYS[d][0], k, *z.mean(0).round(1), int((z[:, 1] > z[:, 3]).sum())))
            print(rows[-1], flush=True)
    with open(f"results/sensitivity_{tgt}.csv", "w", newline="") as h:
        csv.writer(h).writerows([("junction_load", "lanes_added", "day", "peak", *C.NAMES, "agent_beats_tuned_of_10"), *rows])
