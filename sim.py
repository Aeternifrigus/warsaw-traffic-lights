"""Second-by-second simulation of every car on Warsaw's main roads.

A car drives each road at constant speed, then queues in the left-turn lanes or the
straight/right lanes. Each lane lets out one car every 2 seconds on green. A full road blocks the
junction behind it. Signals have up to four stages: straight+right and protected left, per axis.
"""
from collections import namedtuple
import numpy as np
from numba import njit
from city import City, make_trips

T_END, SCORE = 7200, (1800, 5400)
MIN_GREEN, LOST, MAX_RED, TICK, NP = np.array([12, 6, 12, 6]), 6, 150, 5, 4
QCAP = 4096

Net = namedtuple("Net", "to dir_in tt cap nl arm_in arm_out sig stage has")
State = namedtuple("State", "q arr head size occ nf carry route rlen pos t0 done free ptr start wait "
                            "phase nextp left age red passed forced nq")


def build(city, paths, xs, target=.75):
    """Lane numbers at stop lines. Measured traffic really got through, so where the mapped lanes
    could not carry it, turn lanes are added until green demand is at most `target` of the time."""
    m, n = city.m, city.n
    tl = np.zeros((2, m, 3))
    for p, x in enumerate(xs):
        for (_, _, r), y in zip(paths, x):
            for a, b in zip(r, r[1:]):
                tl[p, a, city.turn(a, b)] += y
    stage = np.zeros((n, NP, 4, 2), np.bool_)               # junction, stage, arm, group (0 left, 1 rest)
    nl = np.stack([np.where(city.lanes > 2, 2, 1), city.lanes], 1)
    has = np.zeros((n, NP), np.bool_)
    for j in range(n):
        e = city.arm_in[j] >= 0
        dem = lambda d, g: e[d] and city.arm_out[j, (d + 1) % 4] >= 0 if g == 0 else e[d] and (
            city.arm_out[j, (d + 2) % 4] >= 0 or city.arm_out[j, (d + 3) % 4] >= 0)
        for h in (0, 1):
            a, b = h, h + 2
            for d in (a, b):
                stage[j, 2 * h, d, 1] = dem(d, 1)
                stage[j, 2 * h + 1, d, 0] = dem(d, 0)
            la, lb = dem(a, 0), dem(b, 0)
            if not (e[a] and e[b]):                          # nothing opposite: one stage does it all
                stage[j, 2 * h] |= stage[j, 2 * h + 1]
                stage[j, 2 * h + 1] = False
            elif la != lb:                                   # only one arm turns left: let its whole road go
                d = a if la else b
                stage[j, 2 * h + 1, d, 1] = dem(d, 1)
        has[j] = stage[j].any((1, 2))

    def load(j, p):
        y, crit = 0, []
        for h in (0, 1):
            a, b = h, h + 2
            v = np.zeros((4, 2))
            for d in (a, b):
                i = city.arm_in[j, d]
                if i >= 0:
                    v[d] = tl[p, i, 0] / 1800 / nl[i, 0], tl[p, i, 1:].sum() / 1800 / nl[i, 1]
            if not (city.arm_in[j, a] >= 0 and city.arm_in[j, b] >= 0):
                d = max((a, b), key=lambda d: v[d].max())
                y += v[d].max(); crit.append((v[d].max(), city.arm_in[j, d], int(v[d].argmax())))
            else:
                for g in (0, 1):
                    d = a if v[a, g] >= v[b, g] else b
                    y += v[d, g]; crit.append((v[d, g], city.arm_in[j, d], g))
        return y, crit
    added = 0
    for j in np.flatnonzero(city.signal):
        for p in (0, 1):
            while True:
                y, crit = load(j, p)
                if y <= target:
                    break
                # add the lane that relieves the junction most
                _, i, g = max(crit, key=lambda c: c[0] / (nl[c[1], c[2]] + 1))
                nl[i, g] += 1
                added += 1
    cap = np.maximum(4, (city.len * city.lanes / 7).astype(np.int64))
    cap[city.frm < 0] = 10 ** 9
    net = Net(city.to.astype(np.int64), city.dir_in.astype(np.int64), city.tt, cap, nl.astype(np.int64),
              city.arm_in.astype(np.int64), city.arm_out.astype(np.int64), city.signal, stage, has)
    return net, added, np.array([[load(j, p)[0] if city.signal[j] else 0 for j in range(n)] for p in (0, 1)])


def pack(city, paths):
    n = max(len(p) for *_, p in paths)
    R = np.full((len(paths), n), -1, np.int64)
    for i, (*_, p) in enumerate(paths):
        R[i, :len(p)] = p
    ln = (R >= 0).sum(1)
    tt = city.tt.astype(float)
    free = np.array([sum(tt[list(p)]) - (tt[p[0]] / 2 if city.frm[p[0]] >= 0 else 0) -
                     (tt[p[-1]] / 2 if city.to[p[-1]] >= 0 else 0) for *_, p in paths])
    return R, ln, free


def new_state(net, routes, trips):
    R, ln, free = routes
    t, k = trips
    m, n, v = len(net.to), len(net.sig), len(t)
    Z = lambda *s, d=np.int64: np.zeros(s, d)
    has0 = net.has.argmax(1)
    return State(Z(m, 2, QCAP), Z(m, 2, QCAP), Z(m, 2), Z(m, 2), Z(m), Z(m, 2, d=np.float64), Z(1), R, ln[k],
                 Z(v), t, Z(v) - 1, free[k], Z(1), k, Z(v), has0.copy(), has0.copy(), Z(n), Z(n), Z(n, NP), Z(m), Z(1), Z(m, 2))


@njit(cache=True)
def _enter(N, S, v, i, t, tt):
    """Car v starts driving road i. On its last road it is simply finished at the end."""
    last = S.pos[v] == S.rlen[v] - 1
    if S0(t):
        S.passed[i] += 1
    if last:
        S.done[v] = t + (tt if N.to[i] < 0 else tt // 2)
        return
    b = S.route[S.start[v], S.pos[v] + 1]
    j = N.to[i]
    e = 0
    for d in range(4):
        if N.arm_out[j, d] == b:
            e = d
    g = 0 if (e - N.dir_in[i]) % 4 == 1 else 1
    if S.size[i, g] >= QCAP - 1:                       # never reached in practice; checked by the tests
        S.carry[0] += 1
        S.done[v] = t
        return
    k = (S.head[i, g] + S.size[i, g]) % QCAP
    S.q[i, g, k], S.arr[i, g, k] = v, t + tt
    S.size[i, g] += 1
    S.occ[i] += 1


@njit(cache=True)
def S0(t):
    return 1800 <= t < 5400


@njit(cache=True)
def step(N, S, t):
    while S.ptr[0] < len(S.t0) and S.t0[S.ptr[0]] <= t:
        v = S.ptr[0]
        i = S.route[S.start[v], 0]
        _enter(N, S, v, i, t, N.tt[i] if N.cap[i] > 10 ** 8 else N.tt[i] // 2)
        S.ptr[0] += 1
    for j in range(len(N.sig)):
        for d in range(4):
            i = N.arm_in[j, d]
            if i < 0:
                continue
            for g in range(2):
                go = not N.sig[j] or (S.left[j] == 0 and N.stage[j, S.phase[j], d, g])
                if not go:
                    continue
                gap = 2.0 / N.nl[i, g]
                S.nf[i, g] = max(S.nf[i, g], t)
                while S.size[i, g] > 0 and S.nf[i, g] < t + 1:
                    h = S.head[i, g]
                    if S.arr[i, g, h] > t:
                        break
                    v = S.q[i, g, h]
                    b = S.route[S.start[v], S.pos[v] + 1]
                    if S.occ[b] >= N.cap[b]:
                        if t - max(S.arr[i, g, h], S.wait[v]) < 180:
                            break                       # road ahead is full
                        S.forced[0] += 1                # stuck 3 minutes at the front: squeeze through
                    S.head[i, g] = (h + 1) % QCAP
                    S.size[i, g] -= 1
                    S.occ[i] -= 1
                    S.nf[i, g] += gap
                    S.pos[v] += 1
                    _enter(N, S, v, b, t, N.tt[b])
                    if S.size[i, g] > 0:
                        S.wait[S.q[i, g, S.head[i, g]]] = t
        if N.sig[j]:
            for p in range(NP):
                S.red[j, p] = 0 if (S.left[j] == 0 and S.phase[j] == p) else S.red[j, p] + 1
            if S.left[j] > 0:
                S.left[j] -= 1
                if S.left[j] == 0:
                    S.phase[j], S.age[j] = S.nextp[j], 0
            else:
                S.age[j] += 1


@njit(cache=True)
def request(N, S, a):
    for j in range(len(N.sig)):
        if N.sig[j] and S.left[j] == 0 and a[j] != S.phase[j]:
            S.nextp[j], S.left[j] = a[j], LOST


@njit(cache=True)
def look(N, S, t):
    """Detectors: cars queued per stop-line group, front car's wait, cars due within 10 s."""
    m = len(N.to)
    q, c, w = np.zeros((m, 2)), np.zeros((m, 2)), np.zeros((m, 2))
    for i in range(m):
        for g in range(2):
            h, n = S.head[i, g], S.size[i, g]
            lo, hi = 0, n
            while lo < hi:
                k = (lo + hi) // 2
                if S.arr[i, g, (h + k) % QCAP] <= t:
                    lo = k + 1
                else:
                    hi = k
            q[i, g] = lo
            if lo:
                w[i, g] = t - S.arr[i, g, h]
            for k in range(lo, n):
                if S.arr[i, g, (h + k) % QCAP] > t + 10:
                    break
                c[i, g] += 1
    return q, w, c


@njit(cache=True)
def legal(N, S, q):
    n = len(N.sig)
    M = np.zeros((n, NP), np.bool_)
    for j in range(n):
        if not N.sig[j]:
            M[j, 0] = True
        elif S.left[j] > 0:
            M[j, S.nextp[j]] = True
        elif S.age[j] < MIN_GREEN[S.phase[j]]:
            M[j, S.phase[j]] = True
        else:
            worst, wr = -1, MAX_RED - 20
            for p in range(NP):
                M[j, p] = N.has[j, p]
                if N.has[j, p] and S.red[j, p] >= wr:
                    for d in range(4):
                        i = N.arm_in[j, d]
                        if i >= 0 and ((N.stage[j, p, d, 0] and q[i, 0] > 0) or (N.stage[j, p, d, 1] and q[i, 1] > 0)):
                            worst, wr = p, S.red[j, p]
            if worst >= 0:                               # someone has faced red too long
                M[j] = False
                M[j, worst] = True
    return M


@njit(cache=True)
def pressure(N, S, q, M, stay=4.0):
    """Max-pressure: serve the stage with most queue here minus queue ahead, by lane flow."""
    n = len(N.sig)
    a = np.zeros(n, np.int64)
    tot = q.sum(1)
    for j in range(n):
        best = -1e18
        for p in range(NP):
            if not M[j, p]:
                continue
            v = 0.0
            for d in range(4):
                i = N.arm_in[j, d]
                if i < 0:
                    continue
                for g in range(2):
                    if N.stage[j, p, d, g]:
                        if g == 0:
                            o = N.arm_out[j, (d + 1) % 4]
                        else:
                            o = N.arm_out[j, (d + 2) % 4]
                            if o < 0:
                                o = N.arm_out[j, (d + 3) % 4]
                        dn = tot[o] / max(1, N.nl[o].sum()) if o >= 0 else 0
                        v += N.nl[i, g] * (q[i, g] / N.nl[i, g] - dn)
            if p == S.phase[j]:
                v += stay
            if v > best:
                best, a[j] = v, p
    return a


@njit(cache=True)
def _run_fixed(N, S, plan, cyc, off, jw):
    """plan[j]: green seconds per stage, each followed by the all-red gap."""
    for t in range(T_END):
        for j in range(len(N.sig)):
            if N.sig[j]:
                u, s = (t + off[j]) % cyc, 0
                S.left[j] = 1
                for p in range(NP):
                    if plan[j, p] > 0:
                        if s <= u < s + plan[j, p]:
                            S.phase[j], S.left[j] = p, 0
                        s += plan[j, p] + LOST
        step(N, S, t)
        if t % 10 == 0 and t >= 1800:
            q, _, _ = look(N, S, t)
            for i in range(len(N.to)):
                if N.to[i] >= 0:
                    jw[N.to[i]] += q[i].sum()


@njit(cache=True)
def _run_pressure(N, S, stay):
    for t in range(T_END):
        if t % TICK == 0:
            q, w, c = look(N, S, t)
            request(N, S, pressure(N, S, q, legal(N, S, q), stay))
        step(N, S, t)


def score(S):
    """Delay (s) and speed for cars that set off in the scored hour; unfinished ones count to the end."""
    k = (S.t0 >= SCORE[0]) & (S.t0 < SCORE[1])
    end = np.where(S.done >= 0, S.done, T_END)
    return np.maximum(0, end[k] - S.t0[k] - S.free[k])


def run_fixed(N, routes, trips, plan, cyc, off):
    S, jw = new_state(N, routes, trips), np.zeros(len(N.sig))
    _run_fixed(N, S, plan, cyc, off, jw)
    return S, jw


def run_pressure(N, routes, trips, stay=40.0):
    S = new_state(N, routes, trips)
    _run_pressure(N, S, stay)
    return S


def webster(N, city, paths, x, cyc):
    """Textbook fixed plan: green in proportion to the busiest lane of each stage."""
    tl = np.zeros((len(N.to), 2))
    for (_, _, r), y in zip(paths, x):
        for a, b in zip(r, r[1:]):
            tl[a, 0 if city.turn(a, b) == 0 else 1] += y
    y = tl / N.nl
    plan = np.zeros((len(N.sig), NP), np.int64)
    for j in np.flatnonzero(N.sig):
        v = np.array([max([y[N.arm_in[j, d], g] for d in range(4) for g in range(2) if N.stage[j, p, d, g]] or [0]) for p in range(NP)])
        on = N.has[j]
        g = np.where(on, np.maximum(MIN_GREEN, np.round((cyc - LOST * on.sum()) * v / v.sum())), 0).astype(int)
        while g.sum() + LOST * on.sum() != cyc:
            s = 1 if g.sum() + LOST * on.sum() < cyc else -1
            k = np.argmax(np.where(on & (g + s >= MIN_GREEN), g, -1))
            g[k] += s
        plan[j] = g
    return plan


def tune(N, city, routes, paths, x, seeds=(900, 901), rounds=220, seed=0):
    """Improve greens and offsets at all junctions at once: keep a junction's change if its own
    queues shrink, then keep the round only if the whole city got better."""
    r = np.random.default_rng(seed)
    trips = [make_trips(paths, x, s) for s in seeds]
    def cost(pl, cyc, off):
        z = [run_fixed(N, routes, tr, pl, cyc, off) for tr in trips]
        return np.mean([score(S).mean() for S, _ in z]), sum(j for _, j in z)
    best = None
    for cyc in (72, 80, 90, 100, 110, 120):
        pl, off = webster(N, city, paths, x, cyc), np.zeros(len(N.sig), np.int64)
        c, jw = cost(pl, cyc, off)
        print(f"   textbook plan, {cyc} s cycle: {c:.1f} s/car", flush=True)
        if best is None or c < best[0]:
            best = (c, jw, pl, cyc, off)
    c, jw, pl, cyc, off = best
    base = c
    for k in range(rounds):
        p2, o2 = pl.copy(), off.copy()
        for j in np.flatnonzero(N.sig):
            if r.random() > .3:
                continue
            on = np.flatnonzero(pl[j])
            if r.random() < .5 or len(on) < 2:
                o2[j] = (off[j] + r.integers(-25, 26)) % cyc
            else:
                a, b = r.choice(on, 2, replace=False)
                g = min(int(r.integers(1, 7)), pl[j, a] - MIN_GREEN[a])
                if g > 0:
                    p2[j, a] -= g
                    p2[j, b] += g
        c2, jw2 = cost(p2, cyc, o2)
        if c2 < c:
            c, jw, pl, off = c2, jw2, p2, o2
            continue
        ok = jw2 < jw                                       # keep only the junctions that gained
        p3, o3 = np.where(ok[:, None], p2, pl), np.where(ok, o2, off)
        c3, jw3 = cost(p3, cyc, o3)
        if c3 < c:
            c, jw, pl, off = c3, jw3, p3, o3
    return pl, cyc, off, base, c
