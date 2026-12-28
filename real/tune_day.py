"""Tunes the four timed programmes:  python -m real.tune_day [minutes]

Practice is 24 whole days (seeds 300-323): ordinary ones, and ones with a tenth and a fifth more cars. An earlier version
practised on 8 days and scored the average: its plan won on quiet days and lost to textbook lights when the city filled up.
So the worst days now count extra (real.day.risk), and a plan is only accepted if it beats textbook lights on 16 other days
(seeds 600-615). First cycles and offsets for the whole city, then green times and offsets light by light."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from real.day import Day, PROGS, ROOT, lost, risk, textbook_plans, whole_days

FILE = ROOT / "models/real_plans.json"
DAYS, BLOCK = 24, 4                                         # a block of 4 days has every kind of day once


def read_plans(file=FILE):
    z = json.loads(file.read_text())
    return [tuple(np.array(z[p][k]) for k in ("cycle", "green", "offset")) for p in PROGS]


def write_plans(plan, file=FILE):
    file.write_text(json.dumps({p: dict(cycle=c.tolist(), green=g.tolist(), offset=o.tolist()) for p, (c, g, o) in zip(PROGS, plan)}))


def offsets(plan, other):
    """plan with the order of the lights of another plan"""
    return [(c, g, np.round(o2 * c / c2).astype(int) % c) for (c, g, _), (c2, _, o2) in zip(plan, other)]


def main(minutes=40.):
    t = time.time()
    say = lambda *a: print(f"{time.time() - t:4.0f} s", *a, flush=True)
    D = Day()
    J, n, near, r = D.J, D.J["n"], D.effect(), np.random.default_rng(0)
    W, pool = whole_days(D, 300, DAYS), ThreadPoolExecutor(8)
    text = textbook_plans(D)

    def runs(plans, days, W=W):
        """for each set of plans: cost per day, and queues around each light per programme"""
        P = [D.pack(q) for q in plans]
        def f(x):
            R = D.go(W[x[1]], P[x[0]])
            return lost(D, W[x[1]], R), np.log(R["sw"].astype(np.float32) @ near.T + 1)
        z = list(pool.map(f, [(i, k) for i in range(len(P)) for k in days]))
        return np.array([c for c, _ in z]).reshape(len(P), -1), np.array([q for _, q in z]).reshape(len(P), len(days), 4, n)
    every = np.arange(DAYS)
    c, q = runs([text], every)
    ref = c[0]
    known = {k: (c[0][k], q[0][k]) for k in every}          # what the plan so far does on each day
    say("textbook lights, 1000 hours lost per day:", (ref / 3.6e6).round(0))
    say(f"noise: textbook lights shifted by one second score {risk(runs([[(c, g, (o + r.integers(0, 2, n)) % c) for c, g, o in text]], every)[0][0] / ref):.4f}")

    old = read_plans() if FILE.exists() else text
    pick = {"textbook": text}                               # green times learned for other traffic can lock the city up, so they are not reused
    for s in (1.1, 1.2): pick[f"cycles x{s}"] = textbook_plans(D, (s, s, s, .75))
    pick["learned offsets"] = offsets(text, old)
    pick["longer evening"] = textbook_plans(D, (1, 1, 1.2, .75))
    a, b = DAYS // 2, dict(pick)
    del b["textbook"]
    c, _ = runs(list(b.values()), every[:a])                # half of the days weed out the bad ones
    s = {k: risk(v / ref[:a]) for k, v in zip(b, c)}
    for k in s: say(f"{k}: {s[k]:.4f}")
    best = sorted(s, key=s.get)[:2]
    c, q = runs([pick[k] for k in best], every)
    s = [risk(v / ref) for v in c]
    say("on all days:", dict(zip(best, np.round(s, 4))))
    name, plan, k = "textbook", text, int(np.argmin(s))
    if s[k] < 1: name, plan, known = best[k], pick[best[k]], {d: (c[k][d], q[k][d]) for d in every}
    start = plan
    say("starting from", name)

    i, wins = 0, 0
    while time.time() - t < 60 * minutes:
        i += 1
        some = np.concatenate([np.arange(b * BLOCK, (b + 1) * BLOCK) for b in r.choice(DAYS // BLOCK, 2, replace=False)])
        miss = [d for d in some if d not in known]
        if miss:
            c, q = runs([plan], miss)
            known |= {d: (c[0][j], q[0][j]) for j, d in enumerate(miss)}
        now, near1 = risk(np.array([known[d][0] for d in some]) / ref[some]), np.mean([known[d][1] for d in some], 0)
        new = []
        for cyc, g, off in plan:
            on, kind = r.random(n) < .25, r.random(n) < .5
            hi = np.maximum(cyc - 2 * J["gap"] - 15, 15)
            new.append((cyc, np.where(on & ~kind & J["two"], np.clip(g + r.integers(-8, 9, n), 15, hi), g), np.where(on & kind, (off + r.integers(-30, 31, n)) % cyc, off)))
        c, q = runs([new], some)
        s2, ok = risk(c[0] / ref[some]), q[0].mean(0) < near1 - .002      # keep the lights whose surroundings gained in that part of the day
        mix = [tuple(np.where(ok[i], x, y) for x, y in zip(new[i], plan[i])) for i in range(4)]
        c3, q3 = runs([mix], some)
        s3 = risk(c3[0] / ref[some])
        if min(s2, s3) < now:
            wins += 1
            plan, c, q = (new, c, q) if s2 < s3 else (mix, c3, q3)
            known = {d: (c[0][j], q[0][j]) for j, d in enumerate(some)}
        if i % 5 == 0: say(f"round {i}: {wins} steps kept; these 8 days {now:.4f} -> {min(now, s2, s3):.4f}")

    # the exam before the exam: days that no step above has seen
    V = whole_days(D, 600, 16)
    say("accepting on other days")
    c, _ = runs([text, start, plan], np.arange(16), V)
    s = [risk(v / c[0]) for v in c]
    say("textbook 1, start, tuned:", np.round(s, 4), "all days together:", (c.sum(1) / c[0].sum()).round(4))
    say("tuned, day by day:", (c[2] / c[0]).round(2))
    k = int(np.argmin(s))
    write_plans([text, start, plan][k])
    say("kept:", ["textbook lights", name, "the tuned plan"][k])


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 40.)
