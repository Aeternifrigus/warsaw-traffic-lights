"""A whole service day, 04:00 to 04:00: demand, artificial traffic, light programmes and scores."""
import json
from pathlib import Path
import numpy as np
from real import chaos
from real.day_engine import Bus, Cars, Net, Prog, run
from real.fetch import RAW
from real.simulate import World

ROOT = RAW.parents[1]
H = 3600
# Cars per hour as a share of the morning (until 10) or evening (from 14) peak that the routes are fitted to, in between a
# mix. Measured: all 124 counters of ZDM's 2023 report, hour by hour, average weekday.
LEVEL = np.array([.108, .068, .051, .057, .100, .303, .673, .953, .964, .889, .842, .838, .845, .855, .906, .961, .944, .911, .873, .755, .617, .467, .344, .207])
PROGS = ["morning", "midday", "evening", "night"]
WHEN = np.array([3] * 24 + [0] * 16 + [1] * 18 + [2] * 22 + [3] * 16 + [3] * 32)      # per quarter hour: 06-10, 10-14:30, 14:30-20, night
NAVIGATED = .5                                             # assumed share of drivers who pick the quickest route when leaving
FRICTION = .62                                              # cars on city streets against the limit-based speed: matches TomTom's 24.5 km/h in the
                                                            # centre at rush hour. Buses keep the speed that fits their timetable.
JAM = .025                                                  # share of the road space around a light on full streets that counts as a jam
STADIUM = (21.0455, 52.2395)


def plan_from(W, J, flow, scale):
    """textbook programme: green shared by the busiest lane of each direction"""
    G, c = W.G, J["cl"]
    e = np.flatnonzero(c >= 0)
    n = J["n"]
    y = np.zeros((n, 2))
    np.maximum.at(y, (c[e], W.grp[e]), np.maximum(flow[e] / 1530 / G["endl"][e], .04))
    for k, h in J["trams"]:
        y[k, h] = max(y[k, h], .10)
    cyc = np.rint(np.where(J["major"], 120, 90) * scale).astype(int)
    lost = 2 * J["gap"]
    cyc = np.where(J["two"], np.maximum(cyc, lost + 30), np.maximum(cyc, 55))
    g0 = np.clip((cyc - lost) * y[:, 0] / np.maximum(y.sum(1), .01), 15, cyc - lost - 15).round().astype(int)
    return cyc, g0


def programme(J, cyc, g0, off):
    """start and end of green; a light with one direction only is a crossing with 25 s for people on foot"""
    two, gap = J["two"], J["gap"]
    one = J["only"]
    s = np.stack([0 * g0, np.where(two, g0 + gap, 0)], 1)
    e = np.stack([np.where(two, g0, np.where(one == 0, cyc - 25, 0)), np.where(two, cyc - gap, np.where(one == 1, cyc - 25, 0))], 1)
    return cyc, off % cyc, s, e


class Day:
    def __init__(self):
        chaos.weather_days()
        W = self.W = World()
        G = W.G
        ids, big = np.unique(W.big, return_inverse=True)
        cl = np.where(G["cluster"] >= 0, big[G["cluster"]], -1)
        n = len(ids)
        has = np.zeros((n, 2), bool)
        e = np.flatnonzero(cl >= 0)
        has[cl[e], W.grp[e]] = True
        trams = {(int(big[c]), h) for c, h in W.trams}
        for c, h in trams:
            has[c, h] = True
        major = W.kind[ids] <= 2
        two = has.all(1)
        self.J = J = dict(n=n, cl=cl, big=big, trams=trams, major=major, two=two, only=np.where(has[:, 0], 0, 1), gap=np.where(major, 10, 6))
        key = cl[e] * 2 + W.grp[e]
        o = np.argsort(key, kind="stable")
        self.net = Net(W.road.cap, W.road.rate, G["len"] / W.v, G["endl"].astype(float), cl, W.grp.astype(np.int64), G["buslane"],
                       np.r_[0, np.cumsum(np.bincount(key, minlength=2 * n))], e[o], np.full(len(o), -1), has.any(1), np.full(n, 8), J["gap"], np.where(two, -1, J["only"]), (G["len"] < 45) & (cl < 0), np.full(n, 8), *self._around(cl, n), JAM)
        A, P = (np.load(ROOT / "data/runs" / f"{p}.npz") for p in ("AM", "PM"))
        self.x = [A["x"], P["x"]]
        self.rp = np.r_[A["ptr"], P["ptr"][1:] + A["ptr"][-1]]
        self.re = np.r_[A["E"], P["E"]].astype(np.int32)
        self.flow = [A["flow"], P["flow"]]
        self.na = len(A["x"])
        # The counted cars did get through, so where the mapped lanes cannot carry them turn lanes are missing
        load = np.zeros(len(cl))
        for f, (cyc, g0) in zip(self.flow, self.textbook()[::2]):
            _, _, a, b = programme(J, cyc, g0, 0 * cyc)
            load = np.maximum(load, f / (3600 * self.net.rate * np.where(cl >= 0, (b - a)[cl, W.grp] / cyc[cl], 1)))
        city = (G["speed"] <= 60)
        self.net = self.net._replace(secs=np.where(city, self.net.secs / FRICTION, self.net.secs))
        self.widened = int((load > .9).sum())
        self.net = self.net._replace(rate=self.net.rate * np.maximum(1, load / .9))
        self.free = np.add.reduceat(self.net.secs[self.re], self.rp[:-1])
        ends = self.re[self.rp[:-1]].astype(np.int64) * len(cl) + self.re[self.rp[1:] - 1]
        _, self.od = np.unique(ends, return_inverse=True)
        self.om = np.argsort(self.od, kind="stable")
        self.op = np.r_[0, np.cumsum(np.bincount(self.od))]
        self.len = np.diff(self.rp)
        self.longest = np.maximum.reduceat(self.len[self.om], self.op[:-1])
        self.least = np.minimum.reduceat(self.free[self.om], self.op[:-1])
        self._ahead()
        g = W.D.ax, W.D.ay, W.D.bx, W.D.by
        x = (STADIUM[0] - 21.01) * 111320 * np.cos(np.radians(52.23)), (STADIUM[1] - 52.23) * 111200
        first, last = self.re[self.rp[:-1]], self.re[self.rp[1:] - 1]
        near = lambda i: np.hypot((g[0] + g[2])[i] / 2 - x[0], (g[1] + g[3])[i] / 2 - x[1]) < 1500
        self.leaves, self.comes = np.flatnonzero(near(first)), np.flatnonzero(near(last) & ~near(first))

    def _ahead(self):
        """for each street at a light: the next street of some length that most of its cars go on to"""
        x, m, n = np.concatenate(self.x), len(self.net.cap), np.diff(self.rp)
        inside = np.ones(len(self.re), bool); inside[self.rp[1:] - 1] = False
        i = np.flatnonzero(inside)
        key, inv = np.unique(self.re[i].astype(np.int64) * m + self.re[i + 1], return_inverse=True)
        w = np.bincount(inv, np.repeat(x, n)[i])
        o = np.lexsort((w, key // m))
        best = np.full(m, -1); best[key[o] // m] = key[o] % m
        L, a = self.W.G["len"], best[self.net.ap]
        for _ in range(5):
            a = np.where((a >= 0) & (L[a] < 60) & (best[a] >= 0), best[a], a)
        self.net = self.net._replace(ahead=a)
        # junctions next to each other feel each other's queues
        J, c = self.J["n"], self.J["cl"]
        self.near = np.zeros((J, J), np.float32)
        ok = a >= 0
        u, v = c[self.net.ap[ok]], c[a[ok]]
        k = (v >= 0) & (u != v)
        self.near[u[k], v[k]] = self.near[v[k], u[k]] = .5
        np.fill_diagonal(self.near, 1)

    def textbook(self, scales=(1, 1, 1, .75)):
        a, p = self.flow
        F = a, .8 * (a + p) / 2, p, .35 * p
        return [plan_from(self.W, self.J, f, s) for f, s in zip(F, scales)]

    def pack(self, plans):
        """plans: per programme (cycle, first green, offset)"""
        Q = [programme(self.J, *q) for q in plans]
        return Prog(*(np.stack([q[i] for q in Q]) for i in range(4)))

    def _around(self, cl, n, metres=1200):
        """car streets of 45 m and more within that distance of each light"""
        G = self.W.G
        a, b = G["gp"][:-1], G["gp"][1:] - 1
        x, y, on = (G["gx"][a] + G["gx"][b]) / 2, (G["gy"][a] + G["gy"][b]) / 2, cl >= 0
        c = np.maximum(1, np.bincount(cl[on], minlength=n))
        lx, ly = np.bincount(cl[on], G["gx"][b][on], n) / c, np.bincount(cl[on], G["gy"][b][on], n) / c
        near = [np.flatnonzero((np.hypot(x - u, y - v) < metres) & G["cars"].astype(bool) & (G["len"] >= 45)) for u, v in zip(lx, ly)]
        return np.r_[0, np.cumsum([len(q) for q in near])].astype(np.int64), np.concatenate(near).astype(np.int64)

    def effect(self, metres=1000.):
        """[light, street]: how much a queue there says about the light; fades with distance"""
        G, cl, n = self.W.G, self.net.junction, self.J["n"]
        a, b, on = G["gp"][:-1], G["gp"][1:] - 1, cl >= 0
        c = np.maximum(1, np.bincount(cl[on], minlength=n))
        lx, ly = np.bincount(cl[on], G["gx"][b][on], n) / c, np.bincount(cl[on], G["gy"][b][on], n) / c
        return np.exp(-np.hypot(lx[:, None] - (G["gx"][a] + G["gx"][b]) / 2, ly[:, None] - (G["gy"][a] + G["gy"][b]) / 2) / metres).astype(np.float32)

    def cars(self, seed, t0, t1, artificial, wild=False):
        """Every car of the window: route, start second, and whether it is artificial. artificial: False, or how many
        tenths more cars there are (True is one tenth); any artificial day also has a stadium night."""
        r = np.random.default_rng(seed)
        R, B, M = [], [], []
        allx = np.concatenate(self.x)
        half = np.r_[np.zeros(self.na, bool), np.ones(len(allx) - self.na, bool)]
        tot = [x.sum() for x in self.x]
        X, total, shift, wobble = self.x, 1., 0., np.ones(200)
        if wild:
            f, total, shift, wobble = chaos.demand(self, seed)
            X = [x * g for x, g in zip(self.x, (f[:self.na], f[self.na:]))]
        cdf = [np.cumsum(x) for x in X]
        def draw(cum, n):
            return np.searchsorted(cum, r.random(n) * cum[-1], side="right").clip(0, len(cum) - 1)
        for q in range(t0 // 900, -(-t1 // 900)):
            h = q / 4 + .125
            lev = total * wobble[q] * np.interp((h - shift / 60) % 24, np.arange(-1, 25) + .5, np.r_[LEVEL[-1], LEVEL, LEVEL[0]])
            b = float(np.interp(h % 24, [0, 4, 4.01, 10, 14, 24], [1, 1, 0, 0, 1, 1]))
            for s in (0, 1):
                n = r.poisson(tot[s] * lev * (b if s else 1 - b) / 4)
                R.append(draw(cdf[s], n) + s * self.na); B.append(q * 900 + r.integers(0, 900, n)); M.append(np.zeros(n, bool))
        if artificial:
            # a tenth more cars all day, on a trip pattern the lights were never set for, and a stadium night
            r = np.random.default_rng(seed + 10 ** 6)
            odd = [np.cumsum(x * r.lognormal(0, 1., len(x))) for x in self.x]
            n0 = sum(len(z) for z in R)
            for q in range(len(B)):
                s, n = q % 2, r.poisson(.1 * float(artificial) * len(B[q]))
                R.append(draw(odd[s], n) + s * self.na); B.append(B[q][r.integers(0, max(1, len(B[q])), n)] + 0 if len(B[q]) else np.zeros(0, int)); M.append(np.ones(len(B[-1]), bool))
                R[-1] = R[-1][:len(B[-1])]
            for pool, a, z in ((self.comes, 17.5, 19.5), (self.leaves, 21.75, 22.75)):
                b = (a * H + (z - a) * H * r.beta(2, 2, 6000)).astype(int)
                R.append(pool[draw(np.cumsum(allx[pool]), 6000)]); B.append(b); M.append(np.ones(6000, bool))
        R, B, M = np.concatenate(R), np.concatenate(B), np.concatenate(M)
        k = (B >= t0) & (B < t1)
        o = np.argsort(B[k], kind="stable")
        return R[k][o], B[k][o], M[k][o]

    def bus(self, t0, T):
        pick, F = self.W.transit(t0, T)
        J, i = self.J, np.int64
        sig = np.asarray(F["sig"], i)
        return pick, Bus(*(np.asarray(F[k], i) for k in ("p0", "p1", "begin")), np.asarray(F["size"], float), *(np.asarray(F[k], i) for k in ("st0", "st1", "after", "edge", "how")),
                         np.where(sig >= 0, J["big"][sig], -1), np.asarray(F["grp"], i), np.asarray(F["s1"], float), np.asarray(F["v"], float), F["at"], F["dep"], F["dwell"])

    def window(self, seed, a, b, artificial=False, wild=False, test=False):
        """everything needed to run hours a to b"""
        t0, t1 = int(a * H), int(b * H)
        r, begin, fake = self.cars(seed, t0, t1, artificial, wild)
        nav = np.random.default_rng(seed + 7).random(len(r)) < NAVIGATED
        pick, B = self.bus(t0, t1 - t0)
        sky, info = chaos.make(self, seed, t0, t1, test) if wild else chaos.calm(len(self.net.cap))
        return dict(sky=sky, info=info, t0=t0, T=t1 - t0, C=Cars(r, begin, self.rp, self.re, self.od, self.op, self.om, nav), B=B, pick=pick, fake=fake, free=self.least[self.od[r]])

    def go(self, S, prog, w=None, keep=None, warm=0, span=600, ctl=None, reach=None):
        """keep: which cars to record street by street (buses and trams always are, if keep is given)"""
        nb, nc = len(S["B"].p0), len(S["C"].route)
        e, size = np.full(nb + nc, -1, np.int64), 0
        if keep is not None:
            n = np.r_[S["B"].p1 - S["B"].p0, np.where(keep, self.longest[self.od[S["C"].route]], 0)]
            size = int(n.sum())
            e = np.where(np.r_[np.ones(nb, bool), keep], np.r_[0, np.cumsum(n)[:-1]], -1)
        mode = 0 if w is None else 2 if np.ndim(w) == 0 else 1       # timed, longest-queue rule with that margin, agent
        ww = np.zeros((1, 1)) if mode == 0 else np.full((8 * self.J["n"], 1), float(w)) if mode == 2 else np.tile(w, (8 * self.J["n"] // len(w), 1))
        z = np.asarray(8 if reach is None else reach)        # seconds a green may end before or after plan: [2,] ([jam or not x] [4 programmes x] lights)
        early, late = (np.tile(q, 8 * self.J["n"] // len(q)) for q in (np.broadcast_to(z, (2, max(self.J["n"], z.shape[-1] if z.ndim else 0)))))
        N = self.net._replace(ctl=self.net.ctl if ctl is None else ctl, reach=early, late=late)
        out = run(N, prog, S["sky"], WHEN, S["B"], S["C"], S["t0"], S["T"], span, mode, ww, e, size, warm)
        return dict(zip(("ent", "arr", "lve", "done", "ts", "tn", "jw", "squeezed", "switches", "route", "sw", "js"), out), eptr=e)

    def delays(self, S, R):
        """seconds lost per car against an empty city with no red lights; cars still out count up to the end"""
        d = R["done"][len(S["B"].p0):]
        return np.maximum(0, np.where(d >= 0, d, S["T"]) - (S["C"].begin - S["t0"]) - S["free"])

    def late(self, S, R):
        T, B = self.W.T, S["B"]
        s = np.concatenate([np.arange(a, b) for a, b in zip(B.st0, B.st1)])
        tr = np.repeat(T["tram"][S["pick"]], B.st1 - B.st0)
        ok = R["arr"][s] >= 0
        s, tr = s[ok], tr[ok]
        return (S["t0"] + R["arr"][s] - T["arr"][s]) / 60, tr, (S["t0"] + R["arr"][s]) // H


def practice(D, first, days=5):
    """Practice stretches of 4 to 6 hours that both the timed lights and the agent are prepared on: per programme,
    different days with their own weather, crashes and demand, every fifth with artificial traffic on top."""
    return [[D.window(first + 10 * i + k, a, b, k % 5 == 4, True) for k in range(days)] for i, (a, b) in enumerate(((6, 10.5), (10, 14.5), (14.5, 20.5), (20, 24.5)))]


def whole_days(D, first, days, loads=(False, 1, False, 2)):
    """Practice on whole days, so that a jam left over from the morning is still there at noon. The days take turns:
    ordinary, a tenth more cars as in the exam, ordinary, a fifth more cars."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda k: D.window(first + k, 5, 24, loads[k % len(loads)], True), range(days)))


def lost(D, S, R):
    """everybody's lost seconds: cars, plus lateness at every bus and tram stop"""
    late, *_ = D.late(S, R)
    return D.delays(S, R).sum() + 60 * np.maximum(0, late).sum()


def risk(r):
    """score of several days, each as a share of what textbook lights lose there: the average, and half as much again
    for the worst quarter of the days. 1 is as good as textbook."""
    r = np.sort(r)
    return float((r.mean() + .5 * r[-max(1, len(r) // 4):].mean()) / 1.5)


def textbook_plans(D, scales=(1, 1, 1, .75)):
    """standard green times, lights not timed to each other"""
    return [(c, g, np.arange(D.J["n"]) * 37 % c) for c, g in D.textbook(scales)]


def load_agent():
    z = np.load(ROOT / "models/real_agent.npz")
    return z["w"], z["ctl"], z["reach"]


def load_plans(D):
    z = json.loads((ROOT / "models/real_plans.json").read_text())
    return D.pack([tuple(np.array(z[p][k]) for k in ("cycle", "green", "offset")) for p in PROGS])
