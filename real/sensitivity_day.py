"""Does the result survive other assumptions?  python -m real.sensitivity_day FIRST_SEED DAYS
Nothing is retuned: the same lights and agent face a city that differs from the one they were prepared for.
Writes results/sensitivity_day.csv."""
import csv, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from real import chaos, day
from real.day import Day, ROOT, load_agent, load_plans, textbook_plans

# setting: value used everywhere else, and the ones tried here
TRIES = [("as assumed", None, None), ("30% of drivers use sat-navs", "nav", .3), ("70% of drivers use sat-navs", "nav", .7),
         ("twice as many crashes block a lane", "crash", 1.), ("one detector in five is dead", "dead", .2), ("cars drive 10% slower", "speed", .9),
         ("lights start at other times", "clock", 53), ("lights take 10% longer per round", "round", 1.1)]


def main(first, days):
    t, rows = time.time(), []
    usual = day.NAVIGATED, chaos.BLOCKING, chaos.DEAD, day.FRICTION
    w, ctl, reach = load_agent()
    for name, what, v in TRIES:
        day.NAVIGATED, chaos.BLOCKING, chaos.DEAD, day.FRICTION = usual
        if what == "nav": day.NAVIGATED = v
        if what == "crash": chaos.BLOCKING = v
        if what == "dead": chaos.DEAD = v
        if what == "speed": day.FRICTION = usual[3] * v
        D = Day()
        P = {"textbook": D.pack(textbook_plans(D)), "agent": load_plans(D)}
        if what in ("clock", "round"):                          # textbook and agent alike run on this other programme
            q = textbook_plans(D, tuple(v * x for x in (1, 1, 1, .75))) if what == "round" else [(c, g, np.arange(D.J["n"]) * v % c) for c, g, _ in textbook_plans(D)]
            P["textbook"] = P["agent"] = D.pack(q)
        def one(a):
            s, fake, who = a
            S = D.window(s, 4, 28, fake, True, True)
            R = D.go(S, P[who], *((w, None, 0, 600, ctl, reach) if who == "agent" else ()))
            return D.delays(S, R).mean()
        jobs = [(s, f, k) for s in range(first, first + days) for f in (False, True) for k in P]
        with ThreadPoolExecutor(8) as pool:
            r = dict(zip(jobs, pool.map(one, jobs)))
        for f in (False, True):
            m = {k: np.array([r[s, f, k] for s in range(first, first + days)]) for k in P}
            rows.append(dict(assumption=name, traffic="10% more" if f else "ordinary", days=days, **{k: round(float(x.mean()), 1) for k, x in m.items()},
                             agent_vs_textbook=round(1 - m["agent"].sum() / m["textbook"].sum(), 3), median_day=round(float(np.median(1 - m["agent"] / m["textbook"])), 3), worst_day=round(float((1 - m["agent"] / m["textbook"]).min()), 3),
                             days_agent_beats_textbook=int((m["agent"] < m["textbook"]).sum())))
            print(f"{time.time() - t:4.0f} s", rows[-1], flush=True)
    with open(ROOT / "results/sensitivity_day.csv", "w", newline="") as h:
        o = csv.DictWriter(h, list(rows[0]))
        o.writeheader()
        o.writerows(rows)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
