"""Fixed lights against the agent on identical, never-seen rush hours:  python compare.py --hours 20"""
import argparse, csv, json
from multiprocessing import Pool
import numpy as np
from policy import MODEL, run_policy
from sim import T_END, make_trips, run_fixed, run_pressure, score, tune, webster
from world import load

NAMES = ["Textbook fixed plan", "Tuned fixed plan", "Max-pressure", "City agent"]
# (label, extra traffic, how much each route's demand differs from the typical day)
DAYS = [("typical day", 1.0, 0), ("different trip pattern", 1.0, .5), ("10% more traffic", 1.1, .2), ("20% less traffic", .8, .2)]
G = {}


def init(target=.75, plans=None):
    c, P, x, N, R, added, _ = load(target)
    z = plans or json.load(open("models/fixed_plans.json"))
    G.update(c=c, P=P, x=x, N=N, R=R, stay=float(z["pressure_stay"]), w=np.load(MODEL),
             plans=[(np.array(z[k]["plan"]), z[k]["cycle"], np.array(z[k]["offset"])) for k in ("AM", "PM")])
    G["text"] = [min(((webster(N, c, P, x[p], cy), cy, np.zeros(c.n, np.int64)) for cy in (90, 100, 110, 120)),
                     key=lambda q: score(run_fixed(N, R, make_trips(P, x[p], 900), *q)[0]).mean()) for p in (0, 1)]


def one(a):
    p, day, s = a
    _, scale, vary = DAYS[day]
    r = np.random.default_rng(s)
    x = G["x"][p] * (r.lognormal(-vary ** 2 / 2, vary, len(G["x"][p])) if vary else 1)
    tr, N, R = make_trips(G["P"], x, s, scale), G["N"], G["R"]
    S = [run_fixed(N, R, tr, *G["text"][p])[0], run_fixed(N, R, tr, *G["plans"][p])[0],
         run_pressure(N, R, tr, G["stay"]), run_policy(N, R, tr, G["w"], G["plans"][p])]
    c, out = G["c"], []
    near = np.hypot(*((c.xy[np.maximum(c.to, 0)] - c.xy[c.ids.index("DMOW")]) * [68.09, 111.2]).T) < 5
    inner = np.array([all(near[list(q)]) and all(c.frm[list(q)] >= 0) and all(c.to[list(q)] >= 0) for *_, q in G["P"]])
    km = np.array([c.len[list(q)].sum() - c.len[q[0]] / 2 - c.len[q[-1]] / 2 for *_, q in G["P"]]) / 1000
    for z in S:
        k = (z.t0 >= 1800) & (z.t0 < 5400) & inner[tr[1]] & (z.done >= 0)
        flow = np.median([abs(z.passed[i] - (u, v)[p]) / (u, v)[p] for i, u, v, _ in c.obs])
        out.append((score(z).mean(), km[tr[1][k]].sum() / ((z.done[k] - z.t0[k]).sum() / 3600), flow, z.forced[0], z.carry[0], len(score(z))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=20)
    a = ap.parse_args()
    rows = []
    with Pool(2, init) as pool:
        for d, (day, *_) in enumerate(DAYS):
            for p, peak in enumerate(("Morning", "Evening")):
                z = np.array(pool.map(one, [(p, d, 5000 + 100 * d + s) for s in range(a.hours)], chunksize=1))
                rl = z[:, 3, 0]
                print(f"\n{peak}, {day}: {z[:, 0, 5].mean():,.0f} cars scored per hour, {a.hours} hours")
                for i, n in enumerate(NAMES):
                    gap = z[:, i, 0] - rl
                    ci = 1.96 * gap.std(ddof=1) / a.hours ** .5
                    rows.append((day, peak, n, *np.round([z[:, i, 0].mean(), gap.mean(), ci], 2), int((gap > 0).sum()), a.hours, round(z[:, i, 1].mean(), 1)))
                    print(f"  {n:20s} {z[:, i, 0].mean():6.1f} s/car   agent better by {gap.mean():6.2f} +/- {ci:.2f}, wins {(gap > 0).sum()}/{a.hours}"
                          f"   inner-city speed {z[:, i, 1].mean():.1f} km/h   road-count error {z[:, i, 2].mean():.1%}   squeezed {z[:, i, 3].mean():.0f} lost {z[:, i, 4].sum():.0f}")
    with open("results/comparison.csv", "w", newline="") as h:
        csv.writer(h).writerows([("day", "peak", "controller", "delay_s_per_car", "agent_better_by_s", "ci95", "agent_wins", "hours", "inner_city_kmh"), *rows])


if __name__ == "__main__":
    main()
