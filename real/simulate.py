"""Runs a weekday peak with cars, buses and trams together:  python -m real.simulate AM|PM"""
import json, sys, time
import numpy as np
from real.demand import Demand
from real.engine import Plan, Road, Veh, run
from real.fetch import RAW
from real.match import pieces

DATA = RAW.parent
PEAK = {"AM": (6, 9), "PM": (15, 18)}
SPAN = 300                                                 # seconds per time slice of street speeds


def axes(G):
    """Lights within 120 m work as one junction: shared cycle, and two directions that take turns."""
    C, m = G["cxy"], len(G["len"])
    n = len(C)
    big = np.arange(n)
    near = np.hypot(C[:, None, 0] - C[None, :, 0], C[:, None, 1] - C[None, :, 1]) < 90
    for i in range(n):
        for j in np.flatnonzero(near[i]):
            big[big == big[j]] = big[i]
    gp, e = G["gp"], np.flatnonzero(G["cluster"] >= 0)
    end = gp[e + 1] - 1
    back = np.maximum(gp[e], end - 3)
    dx, dy = G["gx"][end] - G["gx"][back], G["gy"][end] - G["gy"][back]
    ang = np.arctan2(dy, dx)
    main, kind = np.zeros(n), np.full(n, 9)
    for b in np.unique(big):
        k = big[G["cluster"][e]] == b
        if k.any():
            w = 1. * G["endl"][e][k] * (5 - G["kind"][e][k])
            main[b] = ang[k][np.argmax(w)]
            kind[b] = G["kind"][e][k].min()
    def group(c, x, y):
        return int(abs(np.cos(np.arctan2(y, x) - main[big[c]])) < .7071)
    g = np.zeros(m, int)
    for i, a in zip(e, ang):
        g[i] = group(G["cluster"][i], np.cos(a), np.sin(a))
    return big, kind[big], g, group


def signals(G, big, kind, g, flow, trams):
    """Green shared out by the busiest lane in each direction. Warsaw's own plans are not public."""
    n = len(big)
    y = np.zeros((n, 2))
    e = np.flatnonzero(G["cluster"] >= 0)
    np.maximum.at(y, (big[G["cluster"][e]], g[e]), np.maximum(flow[e] / 1530 / G["endl"][e], .04))
    for c, h in trams:
        y[big[c], h] = max(y[big[c], h], .10)
    y = y[big]
    two = (y > 0).all(1)
    y = np.where(y > 0, y, .0)
    cyc = np.where(kind <= 2, 120, 90)
    lost = np.where(two, np.where(kind <= 2, 20, 12), 25)      # single direction: a pedestrian crossing
    g0 = np.where(two, np.clip((cyc - lost) * y[:, 0] / np.maximum(y.sum(1), .01), 15, cyc - lost - 15), np.where(y[:, 0] > 0, cyc - lost, 0)).round().astype(int)
    start = np.stack([np.zeros(n, int), np.where(two, g0 + lost // 2, 0)], 1)
    end = np.stack([g0, np.where(two, cyc - lost // 2, np.where(y[:, 1] > 0, cyc - lost, 0))], 1)
    end[~two & (y.sum(1) == 0), 0] = 65                  # lights nobody here drives through
    return Plan(cyc.astype(int), (big * 37) % cyc, start, end)


class World:
    def __init__(self):
        self.G, self.T = dict(np.load(DATA / "streets.npz")), dict(np.load(DATA / "transit.npz"))
        G = self.G
        self.big, self.kind, self.grp, self.group = axes(G)
        self.shape_pieces, self.on_street = pieces(G, self.T, self.group)
        self.D = Demand(G, self.T)
        m = len(G["len"])
        self.v = np.minimum(G["speed"], 110) / 3.6 * np.where(G["speed"] > 60, .95, .9)
        # a side road waits for gaps in the bigger one
        top, rnd = np.full(G["to"].max() + 1, 9), np.array(["rondo" in str(s).lower() for s in G["names"]])
        car = G["cars"]
        np.minimum.at(top, G["to"][car], G["kind"][car])
        inn = np.bincount(G["to"][car], minlength=len(top))
        minor = (inn[G["to"]] > 1) & (G["kind"] > top[G["to"]])
        equal = (inn[G["to"]] > 1) & (G["kind"] == top[G["to"]]) & (G["kind"] >= 3)
        rate = np.where(G["speed"] >= 70, .56, .5)
        rate = np.where(G["cluster"] >= 0, .425, np.where(minor & ~rnd, .28, np.where(equal, .42, rate)))
        # short pieces inside a junction let through what the green light sends into them
        rate = rate * G["endl"]
        short = (G["len"] < 45) & (G["cluster"] < 0) & ~minor
        up = np.repeat(np.arange(m), np.diff(G["tp"]))
        for _ in range(4):
            most = np.zeros(m)
            np.maximum.at(most, G["tv"], rate[up])
            rate = np.where(short, np.maximum(rate, most), rate)
        self.road = Road(np.maximum(G["len"] * G["lanes"] / 7, 0) + 3 + 2 * G["endl"], rate, G["cluster"], self.grp, G["to"])
        self.trams = {(p[4], p[5]) for P in self.shape_pieces for p in P if p[3] == 3}

    def transit(self, t0, T):
        """All bus and tram trips under way in the window; ones already running start at their next stop."""
        Z, G = self.T, self.G
        ptr = Z["ptr"]
        last = Z["arr"][ptr[1:] - 1]
        first = Z["dep"][ptr[:-1]]
        pick = np.flatnonzero((last > t0) & (first < t0 + T))
        ix = np.full(len(first), -1); ix[pick] = np.arange(len(pick))
        F = {k: [] for k in Veh._fields}
        np_ = 0
        for i in pick:
            P, a, b = self.shape_pieces[Z["shape"][i]], ptr[i], ptr[i + 1]
            s0 = a + int(np.argmax(Z["dep"][a:b] >= t0))
            tram = Z["tram"][i]
            m0, m1 = Z["at"][s0], Z["at"][b - 1]
            Q = [p for p in P if p[2] > m0 and p[1] < m1] or [P[-1]]
            F["p0"].append(np_); np_ += len(Q); F["p1"].append(np_)
            F["begin"].append(max(t0, Z["dep"][s0]))
            F["size"].append(0 if tram else 2.5 if Z["long"][i] else 1.8)
            F["st0"].append(s0); F["st1"].append(b)
            n = ix[Z["after"][i]] if Z["after"][i] >= 0 else -1
            F["after"].append(n if n >= 0 and Z["dep"][ptr[pick[n]]] >= t0 else -1)
            for e, _, x1, h, c, g in Q:
                F["edge"].append(e); F["s1"].append(x1); F["sig"].append(c); F["grp"].append(g)
                F["how"].append(2 if h == 1 and G["buslane"][e] else h)
                # trams run on their own track; buses on small streets average 25 km/h between stops
                F["v"].append(10.5 if tram else min(self.v[e], 13.9 if G["speed"][e] <= 60 else 19.4) * .92 if e >= 0 else 7.)
        F["at"], F["dep"] = Z["at"], Z["dep"]
        F["dwell"] = np.where(np.repeat(Z["tram"], np.diff(ptr)), 28., np.where(Z["request"], 10., 22.))   # with braking and pulling away
        F["secs"] = np.zeros(np_)
        return pick, F

    def cars(self, x, ptr, t0, T, seed, scale=1.):
        """Poisson departures. Demand climbs to the measured hourly level over the first 75 minutes."""
        r = np.random.default_rng(seed)
        level = lambda t: np.interp(t, [0, 4500, 8700, 10800], [.55, 1, 1, .85])
        k = np.repeat(np.arange(len(x)), r.poisson(x * scale * T / 3600))
        t = r.integers(0, T, len(k))
        keep = r.random(len(k)) < level(t)
        return k[keep], t[keep] + t0

    def simulate(self, x, ptr, E, plan, peak, seed=0, scale=1., transit=True):
        t0, t1 = (h * 3600 for h in PEAK[peak])
        T = t1 - t0
        k, begin = self.cars(x, ptr, t0, T, seed, scale)
        pick, F = self.transit(t0, T) if transit else (np.zeros(0, int), None)
        nb, npb = len(pick), len(F["edge"]) if transit else 0
        # cars on the same route share its pieces; unused routes are left out
        used, k = np.unique(k, return_inverse=True)
        n = np.diff(ptr)[used]
        E = E[np.repeat(np.isin(np.arange(len(x)), used), np.diff(ptr))]
        ptr = np.r_[0, np.cumsum(n)]
        ne = len(E)
        A = lambda f, d, t=np.int64: np.concatenate([np.asarray(F[f], t) if transit else np.zeros(0, t), d]).astype(t)
        z = np.zeros(len(k), np.int64)
        how = np.ones(ne, np.int64)
        V = Veh(A("p0", ptr[k] + npb), A("p1", ptr[k + 1] + npb), A("begin", begin), A("size", z + 1., float), A("edge", E), A("how", how),
                A("sig", E * 0 - 1), A("grp", E * 0), A("secs", (self.G["len"] / self.v)[E], float), A("v", E * 0. + 1, float), A("s1", E * 0., float),
                A("st0", z), A("st1", z), self.T["at"], self.T["dep"], F["dwell"] if transit else np.zeros(len(self.T["at"])), A("after", z - 1))
        ep = np.r_[0, np.cumsum(V.p1 - V.p0)]
        ent, arr, lve, done, ts, tn, sq = run(self.road, plan, V, t0, T, T // SPAN, SPAN, ep)
        return dict(V=V, ent=ent, ep=ep, arr=arr, lve=lve, done=done, ts=ts, tn=tn, squeezed=sq, pick=pick, nb=nb, begin=V.begin - t0, t0=t0, T=T)

    def times(self, R):
        """mean seconds per street during the busy part"""
        a = R["ts"][:, 9:].sum(1); n = R["tn"][:, 9:].sum(1)
        return np.where(n > 0, a / np.maximum(n, 1), self.G["len"] / self.v + np.where(self.G["cluster"] >= 0, 15, 1))


def report(W, R, peak):
    G, T, nb = W.G, W.T, R["nb"]
    lo, hi = 4500, 8100                                    # the hour at full demand
    e0, ep, V = R["ent"], R["ep"], R["V"]
    nc = len(V.p0) - nb
    veh = np.repeat(np.arange(len(V.p0)), np.diff(ep))
    ed = V.edge[np.repeat(V.p0, np.diff(ep)) + np.arange(len(e0)) - np.repeat(ep[:-1], np.diff(ep))]
    k = (veh >= nb) & (e0 >= lo) & (e0 < hi)
    fl = np.bincount(ed[k], minlength=len(G["len"]))
    ob = np.array([(i, (a, p)[peak == "PM"]) for i, a, p, _ in W.D.obs])
    seen = np.array([fl[W.D.beside[int(i)]].sum() for i in ob[:, 0]])
    q = seen / ob[:, 1] - 1
    ts, tn = R["ts"][:, 15:27].sum(1), R["tn"][:, 15:27].sum(1)
    mx, my = (W.D.ax + W.D.bx) / 2, (W.D.ay + W.D.by) / 2
    c = np.hypot(mx, my) < 5000
    sp = lambda s: 3.6 * (G["len"] * tn)[s].sum() / max(1, ts[s].sum())
    st = np.concatenate([np.arange(a, b) for a, b in zip(V.st0[:nb], V.st1[:nb])])
    st = st[(R["arr"][st] >= lo) & (R["arr"][st] < hi)]
    late = R["t0"] + R["arr"][st] - T["arr"][st]
    tr = np.repeat(T["tram"], np.diff(T["ptr"]))[st]
    d = {"cars_started_in_hour": int(((R["begin"][nb:] >= lo) & (R["begin"][nb:] < hi)).sum()), "cars_total": nc, "still_driving_at_end": int((R["done"][nb:] < 0).sum()),
         "counted_flow_total": round(seen.sum() / ob[:, 1].sum(), 3), "counted_flow_median_error": round(float(np.median(abs(q))), 3),
         "speed_all_kmh": round(sp(slice(None)), 1), "speed_centre_5km_kmh": round(sp(c), 1), "squeezed": int(R["squeezed"]),
         "bus_trips": int((~T["tram"][R["pick"]]).sum()), "tram_trips": int(T["tram"][R["pick"]].sum()),
         "max_on_road": int(max(((R["begin"][nb:] <= s) & ((R["done"][nb:] < 0) | (R["done"][nb:] > s))).sum() for s in range(0, R["T"], 600)))}
    for n, s in (("bus", ~tr), ("tram", tr)):
        z = late[s] / 60
        d[n] = dict(stop_calls=int(s.sum()), median_late_min=round(float(np.median(z)), 1), p90_late_min=round(float(np.percentile(z, 90)), 1),
                    within_3_min=round(float((z < 3).mean()), 3))
    return d


def capacity(W, plan):
    """cars an hour each street can let out at its end"""
    c, g = W.G["cluster"], W.grp
    share = np.where(c >= 0, ((plan.end - plan.start)[c, g]) / plan.cyc[c], 1)
    return 3600 * W.road.rate * share


def solve(W, peak, rounds=3, use=None, log=print):
    """First spread drivers over routes with a simple delay formula, then let them learn the simulated queues."""
    p, t = int(peak == "PM"), time.time()
    S, w = None, W.D.w0.copy()
    plan = signals(W.G, W.big, W.kind, W.grp, np.ones(len(w)) * 300, W.trams)
    flow = None
    for k in range(6):
        S = W.D.merge(S, W.D.paths(w))
        S, x, f = W.D.fit(S, w, p, capacity(W, plan), use, 80)
        flow = f if flow is None else .5 * flow + .5 * f
        plan = signals(W.G, W.big, W.kind, W.grp, flow, W.trams)
        w = W.D.w0 * (1 + 1.5 * np.minimum(flow / capacity(W, plan), 1.6) ** 4)
    ob = np.array([i for i, *_ in W.D.obs])
    r = f / capacity(W, plan)
    log(f"{peak} spread out in {time.time() - t:.0f} s: {x.sum():.0f} trips/h, {len(x)} routes, streets over capacity {(r > 1).sum()}, "
        f"of which counted {(r[ob] > 1).sum()}, worst {np.sort(r)[-5:].round(1)}", flush=True)
    if not rounds:
        return f
    for k in range(rounds):
        t = time.time()
        if k:
            S = W.D.merge(S, W.D.paths(w))
            S, x, f = W.D.fit(S, w, p, capacity(W, plan), use)
            flow = .5 * flow + .5 * f
            plan = signals(W.G, W.big, W.kind, W.grp, flow, W.trams)
        a = time.time()
        R = W.simulate(x, S[2], S[3], plan, peak, seed=k)
        log(f"{peak} round {k + 1}: routes {a - t:.0f} s, simulation {time.time() - a:.0f} s, {len(x)} routes", json.dumps(report(W, R, peak)), flush=True)
        w = .6 * w + .4 * np.minimum(W.times(R), 15 * W.D.w0)
    return x, S[2], S[3], plan, f, R


if __name__ == "__main__":
    peak = sys.argv[1]
    t = time.time()
    W = World()
    print(f"ready in {time.time() - t:.0f} s; {W.D.inner} zones inside, {len(W.D.src) - W.D.inner} roads in and out, {len(W.D.obs)} counted directions")
    if "-v" in sys.argv:
        for f in W.D.found: print("  ", *f)
    x, ptr, E, plan, flow, R = solve(W, peak)
    (DATA / "runs").mkdir(exist_ok=True)
    V = R["V"]
    np.savez(DATA / "runs" / f"{peak}.npz", x=x, ptr=ptr, E=E, flow=flow, **{"plan_" + k: v for k, v in plan._asdict().items()},
             **{k: R[k] for k in ("ent", "ep", "arr", "lve", "done", "ts", "tn", "pick", "nb", "begin", "t0", "T")},
             **{k: getattr(V, k) for k in ("p0", "p1", "edge", "s1", "st0", "st1")})
    (DATA.parent / "results" / f"real_{peak}.json").write_text(json.dumps(report(W, R, peak), indent=1))
    print(f"total {time.time() - t:.0f} s")
