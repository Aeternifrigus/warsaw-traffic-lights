"""Trains the lights agent for the real junctions:  python -m real.train_day [minutes]

The timed programme stays the clock. For every light and every part of the day the agent learns which behaviour works there:
keep the plan, or end greens early in one of several ways (nobody there; nobody there or arriving; queue served), and by how
much. Each run draws a behaviour for every light at random, better ones more often, and every light is judged by the queues on
the streets around it, near ones counting most, against the timed programme on the same day. So a light that empties its own
queue by filling a bottleneck next door learns not to. This is reinforcement learning in its simplest form: many bandits
that learn side by side in one city.
While streets within 1.2 km are jammed all lights share one behaviour, chosen for the whole city at the end (JAMMED): learned
light by light it once made an unseen day four times worse, because jams are rare and noisy.
Practice days are whole days with seeds 300-323. Seeds 500-515 choose which stage of the training and which jam behaviour to
keep. The score is the loss against textbook lights with the worst days counting extra (real.day.risk), so an agent that only
beats a weak timed programme gains nothing."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from real.day import Day, ROOT, load_plans, lost, risk, textbook_plans, whole_days
from real.day import WHEN
from real.day_engine import SIZE

FILE = ROOT / "models/real_agent.npz"


def rule(**k):
    x = np.zeros(SIZE)
    x[11] = 3                                               # follow the programme
    for a, b in k.items(): x[int(a[1:])] = b
    return x


# weights, seconds early, seconds late. Features: 1 own queue, 3 own arrivals, 12 street ahead full, 18 green for nobody, 20 cars due within 5 s
JUNCTION = [(rule(), 0, 0), (rule(f18=6), 8, 0), (rule(f18=6, f20=-6), 8, 0), (rule(f0=4, f1=-14, f20=-7), 8, 0),
            (rule(f0=4, f1=-14, f20=-7), 15, 0), (rule(f18=6, f20=-6), 25, 0), (rule(f0=4, f1=-14, f20=-7), 8, 5), (rule(f18=6, f20=-6, f12=6), 15, 0)]
CROSSING = [(rule(), 0, 0), (rule(f18=6, f1=-8, f3=-3), 8, 8), (rule(f18=6, f1=-8, f20=-6), 8, 8), (rule(f18=6, f1=-8, f20=-6), 15, 15),
            (rule(f18=6, f20=-6), 15, 0), (rule(f1=-8, f20=-6), 0, 15), (rule(f18=6, f20=-6), 25, 0), (rule(f18=6, f1=-4, f20=-3), 15, 8)]
K = len(JUNCTION)
# near a jam, for junctions and for crossings. 12: the first car cannot go on; 14: how full the street ahead is
JAMMED = {"timed programme": ((rule(), 0, 0), (rule(), 0, 0)),
          "skip blocked greens": ((rule(f12=6), 15, 0), (rule(), 0, 0)),
          "hold cars back": ((rule(f12=6), 15, 0), (rule(f12=6), 25, 0)),
          "hold cars back early": ((rule(f14=30, f0=-24), 25, 0), (rule(f14=30, f0=-24), 25, 0)),
          "no green for nobody": ((rule(f18=6, f20=-6), 15, 0), (rule(f18=6, f20=-6), 15, 0)),
          "both": ((rule(f12=6, f18=6, f20=-6), 15, 0), (rule(f12=6, f18=6, f20=-6), 15, 0))}


def main(minutes=25.):
    t0 = time.time()
    say = lambda *a: print(f"{time.time() - t0:4.0f} s", *a, flush=True)
    D = Day()
    P, n, G, r = load_plans(D), D.J["n"], D.W.G, np.random.default_rng(0)
    pool, kind = ThreadPoolExecutor(8), (D.net.one >= 0).astype(int)
    menu = [[np.stack([np.asarray(m[c]) for m in M]) for c in range(3)] for M in (JUNCTION, CROSSING)]
    W, V = whole_days(D, 300, 24), whole_days(D, 500, 16)
    text = D.pack(textbook_plans(D))
    near = D.effect()
    hours = np.array([np.sum(WHEN[20:96] == p) * 15 for p in range(4)])[:, None]     # minutes of each programme in a practice day

    def agent(a, jammed="timed programme"):
        """a[jam or not, programme, light] -> weights and limits per jam or not, programme and light"""
        k, a = np.tile(kind, 8), np.stack([a[0], 0 * a[1]]).ravel()
        w, e, l = (np.where(k.reshape(-1, *[1] * (menu[0][c].ndim - 1)) == 1, menu[1][c][a], menu[0][c][a]) for c in range(3))
        for h in (0, 1):                                    # one behaviour near jams for the whole city
            z = np.flatnonzero(k == h)
            z = z[z >= 4 * n]
            w[z], e[z], l[z] = JAMMED[jammed][h]
        return w, np.stack([e, l])

    def go(S, A):
        R = D.go(S, P, None if A is None else A[0], warm=1800, reach=None if A is None else A[1])
        return lost(D, S, R), R["sw"].astype(np.float32) @ near.T, R["js"] / hours
    base = list(pool.map(lambda S: go(S, None), W))
    ref = np.array(list(pool.map(lambda S: lost(D, S, D.go(S, text, warm=1800)), V)))
    timed = np.array(list(pool.map(lambda S: go(S, None)[0], V))) / ref
    say(f"ready. Choosing days, textbook lights 1: timed programme {risk(timed):.4f}", timed.round(2))
    N, C = np.zeros((2, 4, n, K)), np.zeros((2, 4, n, K))     # how often tried, summed result
    log, keep = [], np.zeros((2, 4, n), int)       # the timed programme is what there is to beat

    def values(lean):
        """expected change in the queues around each light, per behaviour, leaning on what is typical for junctions or
        crossings as if that had been seen `lean` times"""
        typical = np.stack([C[:, :, kind == h].sum(2) / np.maximum(1, N[:, :, kind == h].sum(2)) for h in (0, 1)], 2)
        return (C + lean * typical[:, :, kind]) / (N + lean)

    def check(a, jammed="timed programme"):
        A = agent(a, jammed)
        return (np.array(list(pool.map(lambda S: go(S, A)[0], V))) / ref)
    i, next_look, me = 0, 600., np.arange(n)
    best = risk(timed)
    np.savez(FILE, w=agent(keep)[0], ctl=D.net.ctl, reach=agent(keep)[1], choice=keep)
    while time.time() - t0 < 60 * minutes:
        done = min(1., (time.time() - t0) / (60 * minutes))
        Q = values(8)
        heat = .03 * (1 - done) + .004                      # explore first, settle later
        pr = np.exp(-(Q - Q.min(3, keepdims=True)) / heat) + .03
        pr /= pr.sum(3, keepdims=True)
        jobs = [(r.integers(len(W)), (pr.cumsum(3) < r.random((2, 4, n, 1))).sum(3).clip(0, K - 1)) for _ in range(16)]
        for (s, a), (cost, q, jam) in zip(jobs, pool.map(lambda z: go(W[z[0]], agent(z[1])), jobs)):
            b = base[s]
            d = np.log((q + 1) / (b[1] + 1))                # queues around each light, per part of the day
            after = np.log((q.sum(0) + 1) / (b[1].sum(0) + 1))[None]                   # and over the whole day: jams that are left behind
            d = .6 * d + .3 * after + .1 * np.log(cost / b[0])
            N *= .995; C *= .995                            # what others do changes, so old results fade
            for p in range(4):
                N[0, p, me, a[0, p]] += 1 - jam[p]          # a light answers for the time it was not on the timed programme
                C[0, p, me, a[0, p]] += (1 - jam[p]) * np.clip(d[p], -.5, .7)
            i += 1
        if time.time() - t0 > next_look or time.time() - t0 >= 60 * minutes:
            next_look += 600.
            for name, lean in (("own way", 8), ("closer to typical", 40)):
                a = values(lean).argmin(3)
                z = check(a)
                log.append((i, lean, risk(z)))
                say(f"{i} runs, {name}: choosing days {risk(z):.4f}, ordinary {z[::2].round(3)}, artificial {z[1::2].round(3)}")
                if risk(z) < best:
                    best, keep = risk(z), a
                    w, reach = agent(keep)
                    np.savez(FILE, w=w, ctl=D.net.ctl, reach=reach, choice=keep)
    say(f"best on choosing days {best:.4f}")
    jam, scores = "timed programme", {}
    for name in list(JAMMED)[1:]:
        z = check(keep, name)
        scores[name] = risk(z)
        say(f"near jams, {name}: {risk(z):.4f}", z.round(2))
        if risk(z) < best - .005:                           # a clear gain only: this picks the luckiest of several
            best, jam = risk(z), name
    w, reach = agent(keep, jam)
    np.savez(FILE, w=w, ctl=D.net.ctl, reach=reach, choice=keep, jammed=jam)
    say(f"near jams the lights use: {jam}; choosing days {best:.4f}, timed programme {risk(timed):.4f}, textbook 1")
    print("behaviours used, junctions then crossings, per part of the day:", [[np.bincount(keep[0, p][kind == q], minlength=K).tolist() for q in (0, 1)] for p in range(4)])
    np.savetxt(ROOT / "results/real_training.csv", log, delimiter=",", header="runs,lean,choosing_days", comments="", fmt="%.4f")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 40.)
