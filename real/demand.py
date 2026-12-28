"""Car trips on the real street network, scaled until counted roads carry what ZDM measured."""
import math, re, unicodedata
import numpy as np
from numba import njit, prange
from city import read
from real.streets import metres

ZONE = 1300.
REACH, BUSY = 7., .7                                       # first guess at trips: fade with km, and grow with an area's bus and tram stops
COUNTS = 2023                                              # yearly counts of the road authority the cars are fitted to: 2019 or 2023


@njit(cache=True)
def _tree(src, w, tp, tv, m):
    """quickest way from street src to every street; binary heap"""
    D, prev = np.full(m, 1e18), np.full(m, -1, np.int32)
    H, K, n = np.zeros(8 * m), np.zeros(8 * m, np.int32), 1
    D[src] = w[src]
    H[0], K[0] = D[src], src
    while n:
        d, a = H[0], K[0]
        n -= 1
        x, y, i = H[n], K[n], 0
        while True:
            c = 2 * i + 1
            if c >= n: break
            if c + 1 < n and H[c + 1] < H[c]: c += 1
            if H[c] >= x: break
            H[i], K[i] = H[c], K[c]
            i = c
        H[i], K[i] = x, y
        if d > D[a]:
            continue
        for b in tv[tp[a]:tp[a + 1]]:
            e = d + w[b]
            if e < D[b]:
                D[b], prev[b] = e, a
                i = n; n += 1
                while i and H[(i - 1) // 2] > e:
                    H[i], K[i] = H[(i - 1) // 2], K[(i - 1) // 2]
                    i = (i - 1) // 2
                H[i], K[i] = e, b
    return D, prev


@njit(cache=True, parallel=True)
def _all(src, dst, w, tp, tv, m):
    n = len(src)
    count = np.zeros((n, len(dst)), np.int64)
    P = np.zeros((n, m), np.int32)
    for i in prange(n):
        D, P[i] = _tree(src[i], w, tp, tv, m)
        for j in range(len(dst)):
            if D[dst[j]] < 1e17 and dst[j] != src[i]:
                b, c = dst[j], 1
                while b != src[i]:
                    b = P[i, b]; c += 1
                count[i, j] = c
    return count, P


@njit(cache=True, parallel=True)
def _write(src, dst, count, start, P, out):
    for i in prange(len(src)):
        for j in range(len(dst)):
            k, b = start[i, j] + count[i, j], dst[j]
            for _ in range(count[i, j]):
                k -= 1
                out[k] = b
                b = P[i, b]


@njit(cache=True, parallel=True)
def _scale(x, ptr, E, watch, counted, lim, rounds, team, cap):
    """nudges every route by the average log error of the watched streets it uses"""
    n, m, parts = len(x), len(lim), 8
    for _ in range(rounds):
        f = np.zeros((parts, m))
        for h in prange(parts):
            for i in range(h * n // parts, (h + 1) * n // parts):
                for q in range(ptr[i], ptr[i + 1]):
                    if watch[E[q]]:
                        f[h, E[q]] += x[i]
        g, tot = np.zeros(m), np.zeros(m)
        for e in range(m):
            tot[team[e]] += f[:, e].sum()
        for e in range(m):
            if watch[e]:
                g[e] = math.log(lim[e] / max(1., tot[team[e]]))
                if not counted[e]:
                    g[e] = min(g[e], 0.)
                elif team[e] != e or tot[e] > f[:, e].sum() + .5:   # one of several: none may overfill
                    g[e] = min(g[e], math.log(cap[e] / max(1., f[:, e].sum())))
        for i in prange(n):
            s, c = 0., 0
            for q in range(ptr[i], ptr[i + 1]):
                e = E[q]
                if watch[e] and (counted[e] or g[e] < 0):
                    s += g[e]; c += 1
            if c:
                x[i] *= math.exp(.5 * s / c)


plain = lambda s: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFKD", s.lower().replace("ł", "l")).encode("ascii", "ignore").decode())


# the road authority's name for a stretch, and the name on the map
SAME = {"Most Grota-Roweckiego": "Grota-Roweckiego Torunska", "Most Siekierkowski": "Siekierkowski Becka", "al. KEN": "Komisji Edukacji",
        "Bronislawa Czecha": "Czecha Plowiecka", "al. Witosa": "Witosa", "Dywizjonu 303": "Dywizjonu"}


class Demand:
    def __init__(self, G, T):
        self.G, self.m = G, len(G["len"])
        gp = G["gp"]
        self.ax, self.ay, self.bx, self.by = G["gx"][gp[:-1]], G["gy"][gp[:-1]], G["gx"][gp[1:] - 1], G["gy"][gp[1:] - 1]
        self.w0 = G["len"] / (G["speed"] / 3.6) + np.where(G["cluster"] >= 0, 18, 2)
        self.w0[~G["cars"]] = 1e9
        self.tag = np.random.default_rng(1).integers(1, 2 ** 62, self.m).astype(np.uint64)
        self._zones(T)
        self._counters()

    def _zones(self, T):
        """Trips start and end on ordinary streets, more often where more buses and trams stop, and on the
        main roads that leave the map."""
        G, mx, my = self.G, (self.ax + self.bx) / 2, (self.ay + self.by) / 2
        r = np.random.default_rng(0)
        calls = np.bincount(T["stop"], minlength=len(T["stop_x"]))
        cell = lambda x, y: np.floor(np.asarray(x) / ZONE).astype(int) * 1000 + np.floor(np.asarray(y) / ZONE).astype(int)
        busy = dict(zip(*(lambda u, i: (u, np.bincount(i, calls)))(*np.unique(cell(T["stop_x"], T["stop_y"]), return_inverse=True))))
        ok = G["cars"] & (G["kind"] >= 3) & ~G["link"] & (G["len"] > 80)
        c = cell(mx, my)
        S, D, W, X = [], [], [], []
        for z in np.unique(c[ok]):
            e = np.flatnonzero(ok & (c == z))
            k = max(1, min(2, len(e) // 4))
            a, b = r.choice(e, k, replace=len(e) < k), r.choice(e, k, replace=len(e) < k)
            w = 40 + busy.get(z, 0) ** BUSY
            for i, j in zip(a, b):
                S.append(i); D.append(j); W.append(w / k); X.append((mx[i], my[i]))
        self.inner = len(S)
        x0, x1 = metres([20.85, 21.28], [52.09, 52.37])[0]
        y0, y1 = metres([20.85, 21.28], [52.09, 52.37])[1]
        edge = lambda x, y: (x < x0 + 900) | (x > x1 - 900) | (y < y0 + 900) | (y > y1 - 900)
        big = G["cars"] & (G["kind"] <= 3) & ~G["link"]
        ins = [i for i in np.flatnonzero(big & edge(self.ax, self.ay)) if not edge(self.bx[i], self.by[i]) or G["len"][i] > 1200]
        for i in ins:
            o = np.flatnonzero(big & edge(self.bx, self.by) & (np.hypot(self.bx - self.ax[i], self.by - self.ay[i]) < 400))
            if len(o):
                S.append(i); D.append(o[np.argmin(np.hypot(self.bx[o] - self.ax[i], self.by[o] - self.ay[i]))])
                W.append([5000, 3000, 2500, 900][G["kind"][i]]); X.append((self.ax[i], self.ay[i]))
        self.src, self.dst, self.W, self.X = np.array(S), np.array(D), np.array(W, float), np.array(X)

    def _counters(self):
        """Finds the street behind each ZDM counter: on the way between the two junctions it lies between."""
        G = self.G
        J = {r["id"]: metres(float(r["lon"]), float(r["lat"])) for r in read("junctions.csv")}
        C = {r["point"]: [float(v) for v in list(r.values())[2:]] for r in read("zdm_counts_2019.csv")} if COUNTS == 2019 else {}
        names = [plain(str(s)) for s in G["names"]]
        mx, my = (self.ax + self.bx) / 2, (self.ay + self.by) / 2
        L, main = G["len"], G["cars"] & ~G["link"]
        ux, uy = (self.bx - self.ax) / np.maximum(1, np.hypot(self.bx - self.ax, self.by - self.ay)), (self.by - self.ay) / np.maximum(1, np.hypot(self.bx - self.ax, self.by - self.ay))
        def words(road):
            road = SAME.get(road, road)
            return [w for w in re.split(r"[ \-/]", plain(road.replace("-", " "))) if len(w) > 3 and w not in ("most", "trasa", "wybrzeze", "aleja")]
        def find(p, q, road, spot):
            """street that runs from p towards q, near `spot`, with the right name if there is one"""
            d = np.array(q) - p
            l = np.hypot(*d); d = d / l
            along = (mx - p[0]) * d[0] + (my - p[1]) * d[1]
            off = abs((mx - p[0]) * d[1] - (my - p[1]) * d[0])
            named = np.array([any(w[:6] in n for w in words(road)) for n in names])
            near = np.maximum(0, np.hypot(mx - spot[0], my - spot[1]) - L / 2)
            ok = main & (ux * d[0] + uy * d[1] > .6) & (L > 25) & (along > -200) & (along < l + 200) & (off < 350 + .15 * l)
            s = near + 60 * G["kind"] - 100 * G["lanes"] + np.where(named, 0, 900)
            s[~ok] = 1e9
            i = int(np.argmin(s))
            return (i, named[i]) if s[i] < 1e8 else (None, False)
        self.obs, self.found = [], []
        rows = [(r["counter"], r["road"], J[r["outer"]], J[r["inner"]]) for r in read("roads.csv")]
        for r in read("edge_roads.csv"):
            q, b = np.array(J[r["junction"]]), math.radians(float(r["bearing"]))
            rows.append((r["counter"], r["road"], q + 2000 * np.array([math.sin(b), math.cos(b)]), q))
        for c, road, a, b in rows:
            if c not in C:
                continue
            a, b = np.array(a), np.array(b)
            for way, (p, q) in enumerate(((a, b), (b, a))):
                i, named = find(p, q, road, (a + b) / 2)
                if not named:
                    self.found.append((c, road, way, "NOT FOUND", False)); continue
                self.obs.append((i, C[c][way], C[c][way + 2], c))
                self.found.append((c, road, way, str(G["names"][i]), bool(named)))
        if COUNTS != 2019:
            self._placed(names, words)
        by = {}
        for i, a, p, c in self.obs:                        # two counters on one street: average
            by.setdefault(i, []).append((a, p, c))
        self.obs = [(i, np.mean([v[0] for v in z]), np.mean([v[1] for v in z]), z[0][2]) for i, z in by.items()]
        # a count covers the whole road: add carriageways that run beside the street in the same direction
        self.beside, taken = {}, {q[0] for q in self.obs}
        for i, *_ in self.obs:
            lo = (self.ax - mx[i]) * ux[i] + (self.ay - my[i]) * uy[i]
            hi = (self.bx - mx[i]) * ux[i] + (self.by - my[i]) * uy[i]
            f = np.clip(-lo / np.where(abs(hi - lo) < 1, 1, hi - lo), 0, 1)
            side = abs((self.ax + f * (self.bx - self.ax) - mx[i]) * uy[i] - (self.ay + f * (self.by - self.ay) - my[i]) * ux[i])
            same = np.array([n == names[i] for n in names]) | (G["kind"] <= min(1, G["kind"][i]))
            k = G["cars"] & (ux * ux[i] + uy * uy[i] > .94) & (lo < 0) & (hi > 0) & (side < 70) & same
            self.beside[i] = [i] + [int(j) for j in np.flatnonzero(k) if j != i and j not in taken]
            taken |= set(self.beside[i])

    def _placed(self, names, words, reach=300.):
        """The 2023 counters come with coordinates: the nearest street with the right name, once per direction. A road that
        runs across the way to the centre has no clear inbound side; there both directions get the average."""
        G, gp = self.G, self.G["gp"]
        ax, ay = np.delete(G["gx"], gp[1:] - 1), np.delete(G["gy"], gp[1:] - 1)
        bx, by = np.delete(G["gx"], gp[:-1]), np.delete(G["gy"], gp[:-1])
        first = gp[:-1] - np.arange(self.m)                 # first straight bit of each street
        ux, uy = self.bx - self.ax, self.by - self.ay
        l = np.maximum(1, np.hypot(ux, uy))
        ux, uy = ux / l, uy / l
        ok = G["cars"] & ~G["link"] & (G["len"] > 25)
        for r in read("zdm_counts_2023.csv"):
            c, road = r["point"], re.sub(r"\(.*\)", "", r["road"])
            x, y = metres(float(r["lon"]), float(r["lat"]))
            f = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / np.maximum(1e-9, (bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
            d = np.minimum.reduceat(np.hypot(ax + f * (bx - ax) - x, ay + f * (by - ay) - y), first)
            named = np.array([any(w[:6] in n for w in words(road)) for n in names])
            s = np.where(ok & named & (d < reach), d, 1e9)
            i = int(np.argmin(s))
            if s[i] > 1e8:
                self.found.append((c, road, 0, "NOT FOUND", False))
                continue
            s = np.where(ux * ux[i] + uy * uy[i] < -.7, s, 1e9)
            j = int(np.argmin(s)) if s.min() < 1e8 else None
            n = np.array([[float(r[f"{w}{h}"]) for h in range(24)] for w in ("in", "out")])
            am, pm = 6 + int(n.sum(0)[6:10].argmax()), 14 + int(n.sum(0)[14:19].argmax())
            to = -(ux[i] * x + uy[i] * y) / max(1, np.hypot(x, y))                     # the map's origin is the centre
            v = n[:, [am, pm]] if abs(to) > .35 else n[:, [am, pm]].mean(0) * np.ones((2, 1))
            for e, way in ((i, int(to < 0)), (j, int(to >= 0))):
                if e is None:
                    self.found.append((c, road, way, "ONE WAY ONLY", False))
                    continue
                self.obs.append((e, v[way, 0], v[way, 1], c))
                self.found.append((c, road, way, str(G["names"][e]), True))

    def paths(self, w):
        """quickest route between all zones for street times w -> (origin zone, end zone, offsets, streets)"""
        G = self.G
        w = np.where(G["cars"], w, 1e9)
        n, P = _all(self.src, self.dst, w, G["tp"], G["tv"], self.m)
        X = self.X
        n[np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1]) < 700] = 0
        s = np.concatenate([[0], np.cumsum(n.ravel())])
        out = np.zeros(s[-1], np.int32)
        _write(self.src, self.dst, n, s[:-1].reshape(n.shape), P, out)
        o, d = np.nonzero(n)
        k = n.ravel() > 0
        return o, d, np.r_[0, np.cumsum(n.ravel()[k])], out

    def merge(self, old, new):
        """adds new routes to the known ones, each route once"""
        if old is None:
            return new
        o, d = np.r_[old[0], new[0]], np.r_[old[1], new[1]]
        n = np.r_[np.diff(old[2]), np.diff(new[2])]
        E, ptr = np.r_[old[3], new[3]], np.r_[0, np.cumsum(n)]
        h = np.add.reduceat(self.tag[E], ptr[:-1])
        _, first = np.unique(np.stack([(o * len(self.src) + d).astype(np.uint64), h]), axis=1, return_index=True)
        keep = np.zeros(len(o), bool); keep[first] = True
        return self.only((o, d, ptr, E), keep)

    @staticmethod
    def only(s, keep):
        o, d, ptr, E = s
        n = np.diff(ptr)
        return o[keep], d[keep], np.r_[0, np.cumsum(n[keep])], E[np.repeat(keep, n)]

    def fit(self, S, w, peak, cap, use=None, rounds=160):
        """Trips per hour on every route. Drivers split over the known routes by travel time. Then routes are
        scaled until counted streets match, while no other street gets more cars than it can let through."""
        o, d, ptr, E = S
        n, nz = np.diff(ptr), len(self.src)
        add = lambda v: np.add.reduceat(v[E], ptr[:-1])
        time, km, od = add(w), add(self.G["len"]) / 1000, o * nz + d
        best = np.full(nz * nz, 1e18)
        np.minimum.at(best, od, time)
        u = np.exp(-(time - best[od]) / (.08 * best[od] + 20))
        u /= np.bincount(od, u, nz * nz)[od]
        S = self.only(S, u > .01)                           # nobody uses these
        time, km, od, u = time[u > .01], km[u > .01], od[u > .01], u[u > .01]
        o, d, ptr, E = S
        n = np.diff(ptr)
        x = u * self.W[o] * self.W[d] * np.exp(-km / REACH) * np.minimum(1, km / 3)
        obs = [(i, (a, p)[peak]) for i, a, p, c in self.obs if use is None or c in use]
        goal = np.full(self.m, np.inf)
        oi = np.array([q[0] for q in obs]); goal[oi] = [q[1] for q in obs]
        team = np.arange(self.m)                            # carriageways that share one count
        for i in oi:
            for j in self.beside[i]:
                goal[j], team[j] = goal[i], i
        counted = np.isfinite(goal)
        full = lambda: np.bincount(E, np.repeat(x, n), self.m)
        x *= goal[oi].sum() / full()[counted].sum()
        for _ in range(4):                                  # streets that are too full change as trips move
            lim = np.where(counted, goal, .88 * cap)
            watch = counted | (full() > .7 * cap)
            _scale(x, ptr, E, watch, counted, lim, rounds // 4, team, cap)
        return S, x, full()
