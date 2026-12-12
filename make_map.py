"""Records queues on every road for the replay map: python make_map.py"""
import json
import numpy as np
import compare as C
from policy import _run
from sim import LOST, NP, look, make_trips, new_state, score, step

C.init()
G = C.G
c, N, R = G["c"], G["N"], G["R"]
FR = list(range(1800, 5401, 180))


def record(tr, p, agent):
    S, out, t = new_state(N, R, tr), [], 0
    plan, cyc, off = G["plans"][p]
    from sim import _run_fixed
    for t1 in FR:
        if agent:
            _run(N, S, G["w"], plan, cyc, off, t, t1)
        else:
            fixed(S, plan, cyc, off, t, t1)
        t = t1
        q = look(N, S, t1)[0].sum(1) / N.nl.sum(1)      # cars standing per stop-line lane
        out.append([int(round(min(v, 99))) for v in q])
    return out


from numba import njit


@njit
def fixed(S, plan, cyc, off, t0, t1):
    for t in range(t0, t1):
        for j in range(len(N_sig)):
            if N_sig[j]:
                u, s = (t + off[j]) % cyc, 0
                S.left[j] = 1
                for p in range(NP):
                    if plan[j, p] > 0:
                        if s <= u < s + plan[j, p]:
                            S.phase[j], S.left[j] = p, 0
                        s += plan[j, p] + LOST
        step(NN, S, t)


N_sig, NN = N.sig, N
res = {}
for d, dn in ((0, "typical"), (1, "different")):
    for p, pn in ((0, "am"), (1, "pm")):
        seeds = [5000 + 100 * d + s for s in range(20)]
        gap = [(lambda z: z[1][0] - z[3][0])(C.one((p, d, s))) for s in seeds]
        s = seeds[int(np.argsort(gap)[10])]              # the middle hour of the 20, not the best one
        _, sc, vary = C.DAYS[d]
        r = np.random.default_rng(s)
        x = G["x"][p] * (r.lognormal(-vary ** 2 / 2, vary, len(G["x"][p])) if vary else 1)
        tr = make_trips(G["P"], x, s, sc)
        z = C.one((p, d, s))
        res[dn + "_" + pn] = dict(fixed=record(tr, p, False), agent=record(tr, p, True), delay=[round(z[1][0], 1), round(z[3][0], 1)], cars=int(z[0][5]))
        print(dn, pn, s, res[dn + "_" + pn]["delay"])
links = [[int(c.frm[i]), int(c.to[i]), c.L[i][5]] for i in range(c.m)]
import csv
g = [(r["junction"], float(r["bearing"])) for r in csv.DictReader(open("data/edge_roads.csv"))]
json.dump(dict(xy=np.round(c.xy, 4).tolist(), names=c.names, sig=[int(v) for v in N.sig], links=links, gates=[b for _, b in g], runs=res), open("map/map.json", "w"), separators=(",", ":"), ensure_ascii=False)
