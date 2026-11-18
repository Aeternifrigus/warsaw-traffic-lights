"""Warsaw's main roads, and rush-hour trips fitted to ZDM's measured counts."""
import csv, heapq, math
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def read(f):
    with open(DATA / f, encoding="utf-8") as h:
        return list(csv.DictReader(h))


class City:
    """Links are one-way. arm_in[j,d] / arm_out[j,d]: link arriving at / leaving junction j on arm d.
    Arms are numbered clockwise; leaving by the next arm clockwise is a left turn."""

    def __init__(self):
        J = read("junctions.csv")
        self.ids = [r["id"] for r in J]
        self.names = [r["name"] for r in J]
        self.xy = np.array([[float(r["lon"]), float(r["lat"])] for r in J])
        ix = {k: i for i, k in enumerate(self.ids)}
        self.n = n = len(J)
        self.count = {r["point"]: [float(v) for v in list(r.values())[2:]] for r in read("zdm_counts_2019.csv")}
        L, arms, self.obs = [], [[] for _ in J], []             # link: from, to, metres, lanes, km/h, road
        def bearing(a, b):
            d = self.xy[b] - self.xy[a]
            return math.degrees(math.atan2(d[0] * .6125, d[1])) % 360

        def add(a, b, m, lanes, v, road, cnt, brg=None):
            i = len(L)                                         # i = towards centre, i+1 = away
            L.extend([(a, b, m, lanes, v, road), (b, a, m, lanes, v, road)])
            if a >= 0:
                arms[a].append((bearing(a, b), i + 1, i))
            arms[b].append((bearing(b, a) if a >= 0 else brg, i, i + 1))
            if cnt != "-":
                c = self.count[cnt]
                self.obs += [(i, c[0], c[2], cnt), (i + 1, c[1], c[3], cnt)]
        for r in read("roads.csv"):
            a, b = ix[r["outer"]], ix[r["inner"]]
            d = (self.xy[a] - self.xy[b]) * [68090, 111200]
            add(a, b, 1.1 * math.hypot(*d), int(r["lanes"]), 70 if r["expressway"] == "1" else 45, r["road"], r["counter"])
        for r in read("edge_roads.csv"):
            add(-1, ix[r["junction"]], 1000, int(r["lanes"]), 50, r["road"], r["counter"], float(r["bearing"]))
        self.L = L
        self.m = len(L)
        self.frm, self.to = np.array([x[0] for x in L]), np.array([x[1] for x in L])
        self.len, self.lanes = np.array([x[2] for x in L]), np.array([x[3] for x in L])
        self.tt = np.maximum(5, np.rint(self.len / (np.array([x[4] for x in L]) / 3.6))).astype(np.int64)
        self.arm_in, self.arm_out = np.full((n, 4), -1), np.full((n, 4), -1)
        for j, a in enumerate(arms):
            assert len(a) <= 4, (self.ids[j], len(a))
            a.sort()
            best = None                                        # fit the arms to a cross, keeping their order
            for rot in range(0, 90, 5):
                for miss in ([()] if len(a) == 4 else [(k,) for k in range(4)] if len(a) == 3 else [(0, 2), (1, 3), (0, 1), (1, 2), (2, 3), (0, 3)]):
                    slots = [s for s in range(4) if s not in miss]
                    for sh in range(len(a)):
                        o = a[sh:] + a[:sh]
                        e = sum(min(abs(x[0] - s * 90 - rot), 360 - abs(x[0] - s * 90 - rot)) ** 2 for x, s in zip(o, slots))
                        if best is None or e < best[0]:
                            best = (e, o, slots)
            for (_, i, o), s in zip(best[1], best[2]):
                self.arm_in[j, s], self.arm_out[j, s] = i, o
        self.dir_in, self.dir_out = np.full(self.m, -1), np.full(self.m, -1)
        for j in range(n):
            for d in range(4):
                if self.arm_in[j, d] >= 0:
                    self.dir_in[self.arm_in[j, d]], self.dir_out[self.arm_out[j, d]] = d, d
        self.signal = np.array([r["signals"] == "1" for r in J]) & (np.array([len(a) for a in arms]) > 2)

    def turn(self, a, b):
        """0 left, 1 straight, 2 right between consecutive links."""
        return (self.dir_out[b] - self.dir_in[a]) % 4 - 1

    # --- trips ------------------------------------------------------------------
    def routes(self, seed=0, variants=3):
        """Shortest routes between all start and end links under slightly varied travel times."""
        r = np.random.default_rng(seed)
        nxt = [[] for _ in range(self.m)]
        for a in range(self.m):
            j = self.to[a]
            if j >= 0:
                nxt[a] = [b for b in self.arm_out[j] if b >= 0 and b != (a ^ 1)]
        gates_in = [i for i in range(self.m) if self.frm[i] < 0]
        gates_out = [i for i in range(self.m) if self.to[i] < 0]
        self.gates_in, self.gates_out = gates_in, gates_out
        paths, seen = [], set()
        for k in range(variants):
            w = self.tt * (r.lognormal(0, .18, self.m) if k else 1)
            def cost(a, b):
                j = self.to[a]
                return w[b] + ([25, 15, 10][self.turn(a, b)] if self.signal[j] else 3)
            for o in range(self.n + len(gates_in)):
                D, P, h = {}, {}, []
                src = [gates_in[o - self.n]] if o >= self.n else [i for i in self.arm_out[o] if i >= 0 and self.to[i] >= 0]
                for s in src:
                    D[s] = w[s] / 2
                    heapq.heappush(h, (D[s], s))
                while h:
                    d, a = heapq.heappop(h)
                    if d > D[a]:
                        continue
                    for b in nxt[a]:
                        e = d + cost(a, b)
                        if e < D.get(b, 1e18):
                            D[b], P[b] = e, a
                            heapq.heappush(h, (e, b))
                for t in range(self.n + len(gates_out)):
                    end = [gates_out[t - self.n]] if t >= self.n else [i for i in self.arm_in[t] if i >= 0 and self.frm[i] >= 0]
                    end = [i for i in end if i in D]
                    if o == t or not end:
                        continue
                    b = min(end, key=D.get)
                    p = [b]
                    while p[-1] in P:
                        p.append(P[p[-1]])
                    p = tuple(int(x) for x in p[::-1])
                    if len(p) < 2 or p in seen:
                        continue
                    seen.add(p)
                    paths.append((o, t, p))
        return paths

    def fit(self, paths, peak, use=None, iters=400):
        """Trips per hour on every route: a distance-based first guess, then scaled until the
        roads with a counter carry what was measured. `use` limits which counters are seen."""
        x = np.empty(len(paths))
        gi = {self.n + k: g for k, g in enumerate(self.gates_in)}
        go = {self.n + k: g for k, g in enumerate(self.gates_out)}
        cnt = {i: (a, p)[peak] for i, a, p, _ in self.obs}
        for k, (o, t, p) in enumerate(paths):
            km = self.len[list(p)].sum() / 1000
            wo = cnt.get(gi[o], 3000) / 700 if o in gi else 1
            wt = cnt.get(go[t], 3000) / 700 if t in go else 1
            x[k] = wo * wt * math.exp(-km / 7) * min(1, km / 3)
        rows = np.concatenate([p for _, _, p in paths])
        cols = np.repeat(np.arange(len(paths)), [len(p) for _, _, p in paths])
        obs = [(i, (a, q)[peak]) for i, a, q, c in self.obs if use is None or c in use]
        oi, oc = np.array([o[0] for o in obs]), np.array([o[1] for o in obs])
        flow = lambda: np.bincount(rows, x[cols], self.m)
        x *= oc.sum() / flow()[oi].sum()
        for _ in range(iters):
            f = flow()
            lg = np.zeros(self.m)
            lg[oi] = np.log(oc / np.maximum(f[oi], 1))
            on = np.zeros(self.m)
            on[oi] = 1
            s, c = np.bincount(cols, lg[rows], len(x)), np.bincount(cols, on[rows], len(x))
            x *= np.exp(.5 * s / np.maximum(c, 1))
        return x, flow()


def make_trips(paths, x, seed, scale=1.0, horizon=7200):
    """Individual cars. Half an hour of build-up, the scored rush hour, half an hour after."""
    r = np.random.default_rng(seed)
    n = r.poisson(x * scale * horizon / 3600)
    k = np.repeat(np.arange(len(x)), n)
    t = r.uniform(0, horizon, len(k))
    keep = ((t > 1800) & (t < 5400)) | (r.random(len(k)) < .8)
    k, t = k[keep], t[keep]
    o = np.argsort(t)
    return t[o].astype(np.int64), k[o]
