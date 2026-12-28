"""The clockwork. Every car, bus and tram is one object. It drives a street at that street's speed, then
queues at the end of it. Queues empty at a limited rate per lane, only on green, and only while the next
street has room. Buses share those queues unless the street has a bus lane."""
from collections import namedtuple
import numpy as np
from numba import njit

# street data; plan data; vehicle data (route pieces, stops)
Road = namedtuple("Road", "cap rate cluster group to")
Plan = namedtuple("Plan", "cyc off start end")              # per junction and group: green from start to end
Veh = namedtuple("Veh", "p0 p1 begin size edge how sig grp secs v s1 st0 st1 at dep dwell after")
STUCK = 20                                                  # a car blocked this long squeezes in


@njit(cache=True)
def green(P, c, g, t):
    u = (t + P.off[c]) % P.cyc[c]
    return P.start[c, g] <= u < P.end[c, g]


@njit(cache=True)
def run(R, P, V, t0, T, bins, span, ent_ptr):
    """ent: second at which each vehicle starts each piece. arr/lve: arrival and departure at each stop."""
    m, nv = len(R.cap), len(V.p0)
    ent = np.full(ent_ptr[-1], -1, np.int32)
    arr, lve = np.full(len(V.at), -1, np.int32), np.full(len(V.at), -1, np.int32)
    done = np.full(nv, -1, np.int32)
    nxt = np.full(nv, -1, np.int32)
    piece, stop, metre, since = V.p0.copy(), V.st0.copy(), np.zeros(nv), np.zeros(nv, np.int32)
    qh, qt = np.full(2 * m, -1, np.int32), np.full(2 * m, -1, np.int32)
    credit, occ = np.zeros(2 * m), np.zeros(m)
    front = np.zeros(2 * m, np.int32)
    tsum, tn = np.zeros((m, bins)), np.zeros((m, bins))
    alarm = np.full(T + 1, -1, np.int32)                    # vehicles to look at, per second
    squeezed = 0

    def_chain = np.zeros(nv, np.bool_)
    for v in range(nv):
        if V.after[v] >= 0:
            def_chain[V.after[v]] = True
    fresh = np.ones(nv, np.bool_)
    for v in range(nv):
        if not def_chain[v]:
            s = V.begin[v] - t0
            if 0 <= s < T:
                nxt[v] = alarm[s]; alarm[s] = v

    def enter(v, t):
        k = piece[v]
        e = V.edge[k]
        if e >= 0:
            occ[e] += V.size[v]
        ent[ent_ptr[v] + k - V.p0[v]] = t
        if V.st1[v] == V.st0[v]:
            r = int(t + V.secs[k] + .5)
        else:                                               # bus or tram: call at the stops on this piece
            x = float(t)
            while stop[v] < V.st1[v] and (V.at[stop[v]] < V.s1[k] or k == V.p1[v] - 1):
                s = stop[v]
                x += max(0., V.at[s] - metre[v]) / V.v[k]
                metre[v] = max(metre[v], V.at[s])
                arr[s] = int(x)
                x = max(x + V.dwell[s], float(V.dep[s] - t0))  # never leaves ahead of the timetable
                lve[s] = int(x)
                stop[v] += 1
            x += max(0., V.s1[k] - metre[v]) / V.v[k]
            metre[v] = max(metre[v], V.s1[k])
            r = int(x + .5)
        r = max(r, t + 1)
        if r < T:
            nxt[v] = alarm[r]; alarm[r] = v

    def leave(v, t):
        """off the current piece and on to the next, or finished"""
        k = piece[v]
        e = V.edge[k]
        if e >= 0:
            occ[e] -= V.size[v]
            if V.st1[v] == V.st0[v] and k > V.p0[v]:
                b = min(t // span, bins - 1)
                tsum[e, b] += t - ent[ent_ptr[v] + k - V.p0[v]]
                tn[e, b] += 1
        if k + 1 == V.p1[v]:
            done[v] = t
            w = V.after[v]
            if w >= 0:                                      # same vehicle, next trip
                s = max(t + 60, V.begin[w] - t0)
                if s < T:
                    nxt[w] = alarm[s]; alarm[s] = w
        else:
            piece[v] = k + 1
            enter(v, t)

    for t in range(T):
        v = alarm[t]
        while v >= 0:
            w = nxt[v]
            nxt[v] = -1
            if fresh[v]:
                fresh[v] = False
                metre[v] = V.at[V.st0[v]] if V.st1[v] > V.st0[v] else 0.
                enter(v, t)
            else:
                k = piece[v]
                h = V.how[k]
                if h == 3 and not green(P, V.sig[k], V.grp[k], t + t0):
                    if t + 1 < T:
                        nxt[v] = alarm[t + 1]; alarm[t + 1] = v
                elif h == 1 or h == 2:
                    q = 2 * V.edge[k] + h - 1
                    if qh[q] < 0:
                        qh[q] = v; front[q] = t
                    else:
                        nxt[qt[q]] = v
                    qt[q] = v
                else:
                    leave(v, t)
            v = w
        for z in range(m):
            e = (z + t * 7919) % m
            for q in (2 * e, 2 * e + 1):
                if qh[q] < 0:
                    credit[q] = min(credit[q] + R.rate[e], 1.)
                    continue
                if R.cluster[e] >= 0 and not green(P, R.cluster[e], R.group[e], t + t0):
                    credit[q] = 0.
                    continue
                r = R.rate[e] if q % 2 == 0 else .45
                credit[q] = min(credit[q] + r, max(1., r))
                while qh[q] >= 0 and credit[q] > 0:
                    v = qh[q]
                    k = piece[v]
                    if k + 1 < V.p1[v]:
                        b = V.edge[k + 1]
                        if b >= 0 and occ[b] >= R.cap[b]:
                            if t - front[q] < STUCK:
                                break
                            squeezed += 1
                    qh[q] = nxt[v]
                    nxt[v] = -1
                    front[q] = t
                    credit[q] -= V.size[v]
                    leave(v, t)
    return ent, arr, lve, done, tsum, tn, squeezed
