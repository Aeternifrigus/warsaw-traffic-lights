"""The clockwork of engine.py for a whole day, with lights that follow either timed programmes or the agent.
Three things that hardly matter in a short run but decide whether a jam ever clears over a day are added:
on streets with several lanes a car whose way is free gets past a blocked one, cars wait off the street until there is
room to pull out, and part of the drivers pick the quickest known route when they set off."""
from collections import namedtuple
import numpy as np
from numba import njit

Net = namedtuple("Net", "cap rate secs lanes junction group buslane ap_ptr ap ahead ctl reach gap one inner late nb_ptr nb jam")     # ap: approaches per junction and direction
Prog = namedtuple("Prog", "cyc off start end")                                   # programme, junction(, direction)
Bus = namedtuple("Bus", "p0 p1 begin size st0 st1 after edge how jun grp s1 v at dep dwell")
Cars = namedtuple("Cars", "route begin rp re od op om nav")            # od: trip pair of a route; om[op[k]:op[k+1]]: its known routes
WALK, STUCK, MIN_GREEN, MAX_GREEN, NF, NH = 25, 20, 15, 100, 24, 8
SIZE = NF + NF * NH + 2 * NH


@njit(cache=True, nogil=True)
def run(N, P, Y, prog, B, C, t0, T, span, agent, w, eptr, size, score0):
    """prog[t // 900]: programme in force. eptr[v] >= 0: where to store the entry times of vehicle v."""
    m, nb, nv, J = len(N.cap), len(B.p0), len(B.p0) + len(C.route), len(N.ctl)
    bins = (T + span - 1) // span
    route = C.route.copy()
    rate, spd = N.rate.copy(), np.ones(1)                  # as weather and crashes leave them
    ent = np.full(size, -1, np.int32)
    arr, lve = np.full(len(B.at), -1, np.int32), np.full(len(B.at), -1, np.int32)
    done, nxt, since = np.full(nv, -1, np.int32), np.full(nv, -1, np.int32), np.zeros(nv, np.int32)
    piece, stop, metre = np.zeros(nv, np.int32), B.st0.copy(), np.zeros(nb)
    qh, qt, qn = np.full(2 * m, -1, np.int32), np.full(2 * m, -1, np.int32), np.zeros(2 * m, np.int32)
    credit, occ, front = np.zeros(2 * m), np.zeros(m), np.zeros(2 * m, np.int32)
    ts, tn = np.zeros((m, bins), np.float32), np.zeros((m, bins), np.float32)
    alarm = np.full(T + 1, -1, np.int32)
    squeezed, switches = 0, 0
    jw = np.zeros(J)
    gr = np.zeros((J, 2), np.bool_)
    phase, age, gap = np.zeros(J, np.int64), np.zeros(J, np.int64), np.zeros(J, np.int64)
    due = np.zeros(J, np.int64)
    tw, bw = np.zeros((J, 2)), np.zeros((J, 2))
    f, ar = np.zeros(NF), np.zeros((J, 2))
    linked = np.zeros(nb, np.bool_)
    for v in range(nb):
        if B.after[v] >= 0:
            linked[B.after[v]] = True
    for v in range(nv - 1, -1, -1):
        s = (B.begin[v] if v < nb else C.begin[v - nb]) - t0
        if 0 <= s < T and (v >= nb or not linked[v]):
            nxt[v] = alarm[s]; alarm[s] = v
        piece[v] = -1

    def street(v, k):
        if v < nb:
            return B.edge[B.p0[v] + k]
        return C.re[C.rp[route[v - nb]] + k]

    def pieces(v):
        if v < nb:
            return B.p1[v] - B.p0[v]
        r = route[v - nb]
        return C.rp[r + 1] - C.rp[r]

    js = np.zeros((4, J))                                   # minutes with a jam near by, per programme
    state = np.zeros(J, np.int64)                           # 1 while streets around a light are jammed
    sw = np.zeros((4, m))                                   # queue on every street per programme, summed every 10 s
    ring = np.zeros((m, 512), np.uint8)                     # cars due at each stop line, by second: what detectors upstream tell

    def enter(v, k, t):
        piece[v] = k
        since[v] = t
        if eptr[v] >= 0:
            ent[eptr[v] + k] = t
        e = street(v, k)
        if v >= nb:
            occ[e] += 1
            r = int(t + N.secs[e] / spd[0] + .5)
        else:
            if e >= 0:
                occ[e] += B.size[v]
            q = B.p0[v] + k
            x = float(t)
            while stop[v] < B.st1[v] and (B.at[stop[v]] < B.s1[q] or q == B.p1[v] - 1):
                s = stop[v]
                x += max(0., B.at[s] - metre[v]) / (B.v[q] * spd[0])
                metre[v] = max(metre[v], B.at[s])
                arr[s] = int(x)
                x = max(x + B.dwell[s], float(B.dep[s] - t0))
                lve[s] = int(x)
                stop[v] += 1
            x += max(0., B.s1[q] - metre[v]) / (B.v[q] * spd[0])
            metre[v] = max(metre[v], B.s1[q])
            r = int(x + .5)
        r = max(r, t + 1)
        if e >= 0 and r - t < 512:
            ring[e, r % 512] = min(ring[e, r % 512] + 1, 250)
        if r < T:
            nxt[v] = alarm[r]; alarm[r] = v

    def leave(v, t):
        k = piece[v]
        e = street(v, k)
        if e >= 0:
            occ[e] -= B.size[v] if v < nb else 1.
            if v >= nb and k > 0:
                b = t // span
                ts[e, b] += t - since[v]
                tn[e, b] += 1
        if k + 1 == pieces(v):
            done[v] = t
            if v < nb and B.after[v] >= 0:
                u = B.after[v]
                s = max(t + 60, B.begin[u] - t0)
                if s < T:
                    nxt[u] = alarm[s]; alarm[s] = u
        else:
            enter(v, k + 1, t)

    def room(v, e):
        """may the car at the end of street e go on? Junctions and roundabouts are kept clear: a car goes in only if the
        street it leaves by has room, and once inside it is never held up by the next piece of the junction"""
        k = piece[v] + 1
        if k >= pieces(v):
            return True
        b = street(v, k)
        if b < 0:
            return True
        if N.inner[e]:
            return N.inner[b] or occ[b] < N.cap[b] + 4
        if occ[b] >= N.cap[b]:
            return False
        for _ in range(8):
            if b < 0 or not N.inner[b] or k + 1 >= pieces(v):
                break
            k += 1
            b = street(v, k)
        return b < 0 or occ[b] < N.cap[b]

    now = np.zeros(m, np.float32)                           # seconds per street as sat-navs see it, refreshed every 10 s

    def quickest(r):
        """the known route for this trip with the least driving and queueing time right now"""
        best, br = 1e18, r
        for z in range(C.op[C.od[r]], C.op[C.od[r] + 1]):
            y, x = C.om[z], 0.
            for i in range(C.rp[y], C.rp[y + 1]):
                x += now[C.re[i]]
            if x < best:
                best, br = x, y
        return br

    def divert(v, e):
        """a sat-nav driver held up at the front looks for another known route that also uses this street and has room"""
        old, k0, best, bk, br = route[v - nb], piece[v], 1e18, -1, -1
        nx = street(v, k0 + 1)
        for z in range(C.op[C.od[old]], C.op[C.od[old] + 1]):
            y = C.om[z]
            for i in range(C.rp[y], C.rp[y + 1] - 1):
                if C.re[i] == e:
                    b = C.re[i + 1]
                    if b != nx and occ[b] < N.cap[b]:
                        x = 0.
                        for u in range(i + 1, C.rp[y + 1]):
                            x += now[C.re[u]]
                        if x < best:
                            best, bk, br = x, i - C.rp[y], y
                    break
        if br >= 0:
            route[v - nb], piece[v] = br, bk
            return True
        return False

    for j in range(J):                                      # start in step with the programme
        p = prog[t0 // 900]
        u = (t0 + P.off[p, j]) % P.cyc[p, j]
        if N.ctl[j] and N.one[j] >= 0:
            phase[j] = N.one[j]
            if u >= P.end[p, j, N.one[j]]:
                gap[j] = P.cyc[p, j] - u
        elif N.ctl[j]:
            if P.start[p, j, 1] <= u < P.end[p, j, 1]:
                phase[j] = 1
            elif P.end[p, j, 0] <= u < P.start[p, j, 1]:
                phase[j], gap[j] = 0, P.start[p, j, 1] - u
            elif u >= P.end[p, j, 1]:
                phase[j], gap[j] = 1, P.cyc[p, j] - u
    for t in range(T):
        if t % 60 == 0:                                      # weather and crashes
            h = (t + t0) // 900
            spd[0] = Y.speed[h]
            for e in range(m):
                rate[e] = N.rate[e] * Y.flow[h]
            for i in range(len(Y.ie)):
                if Y.ia[i] <= t + t0 < Y.iz[i]:
                    rate[Y.ie[i]] *= Y.ix[i]
        if t % 60 == 0 and agent == 1:                       # share of the road space around each light that is on jammed streets
            for j in range(J):
                full = space = 0.
                for z in range(N.nb_ptr[j], N.nb_ptr[j + 1]):
                    e = N.nb[z]
                    space += N.cap[e]
                    if occ[e] > .7 * N.cap[e] and not Y.dead[e]:
                        full += N.cap[e]
                share = full / max(space, 1.)
                state[j] = 1 if share > N.jam * (.6 if state[j] else 1.) else 0        # slower to call it over than to call it
        if t % 60 == 0 and t >= score0:
            for j in range(J):
                js[prog[(t + t0) // 900], j] += state[j]
        if t % 10 == 0:
            for e in range(m):
                now[e] = N.secs[e] / spd[0] + qn[2 * e] / rate[e] * (2.2 if N.junction[e] >= 0 else 1.) + (120. if occ[e] >= N.cap[e] else 0.)
        for e in range(m):
            ring[e, t % 512] = 0
        p = prog[(t + t0) // 900]
        for j in range(J):                                  # lights
            ar[j, 0] *= .87; ar[j, 1] *= .87
            u = (t + t0 + P.off[p, j]) % P.cyc[p, j]
            if t % 10 == 0 and t >= score0:                 # a waiting bus or tram counts like ten cars
                jw[j] += 10 * (tw[j, 0] + tw[j, 1] + bw[j, 0] + bw[j, 1])
            a, b = P.start[p, j, 0] <= u < P.end[p, j, 0], P.start[p, j, 1] <= u < P.end[p, j, 1]
            if agent == 0 or not N.ctl[j]:
                gr[j, 0], gr[j, 1] = a, b
                continue
            if gap[j] > 0:
                gap[j] -= 1
                if gap[j] == 0:
                    age[j] = 0
                    if N.one[j] < 0:                         # a crossing goes back to the same street
                        phase[j] = 1 - phase[j]
            else:
                age[j] += 1
                c = phase[j]
                l = (p + 4 * state[j]) * J + j               # own weights and limits per light, programme and jam or no jam near by
                # The agent keeps the programme's clock: it may end a green up to `reach` seconds early or `late` seconds late.
                if t == 0 or age[j] == 1 or p != prog[(t + t0 - 1) // 900]:      # when the programme will end this green
                    due[j] = t + (P.end[p, j, c] - u) % P.cyc[p, j]
                left, over = max(0, due[j] - t), max(0, t - due[j])
                hold = N.late[l] if N.one[j] >= 0 else min(N.late[l], P.end[p, j, 1 - c] - P.start[p, j, 1 - c] - MIN_GREEN)       # the other side keeps 15 s
                may = age[j] >= MIN_GREEN if agent == 2 else (left == 0 or left <= N.reach[l] and age[j] >= MIN_GREEN)
                if may:
                    f[:] = 0
                    push = 0.                                # longest-queue rule: queue here minus queue ahead, per direction
                    for h in range(2):
                        g = c if h == 0 else 1 - c
                        o, tot = 1 + 4 * h, 0
                        for z in range(N.ap_ptr[2 * j + g], N.ap_ptr[2 * j + g + 1]):
                            e, a2 = N.ap[z], N.ahead[z]
                            q = 0 if Y.dead[e] else qn[2 * e]
                            tot += q
                            if not Y.dead[e]:
                                for u2 in range(1, 16):      # cars about to arrive, per lane
                                    c1 = ring[e, (t + u2) % 512] / N.lanes[e]
                                    if u2 <= 5:
                                        f[20 + h] += c1
                                    else:
                                        f[22 + h] += c1 / 2
                            f[o] = max(f[o], min(q / N.lanes[e] / 10, 3.))
                            if a2 >= 0:
                                push += (1 if h else -1) * (q - qn[2 * a2] * N.lanes[e] / N.lanes[a2])
                                if q:
                                    f[14 + h] = max(f[14 + h], min(occ[a2] / N.cap[a2], 1.))
                            else:
                                push += (1 if h else -1) * q
                            if q and h == 1:
                                f[9] = max(f[9], min((t - since[qh[2 * e]] - N.secs[e]) / 60, 3.)) if qh[2 * e] >= 0 else f[9]
                            elif q and qh[2 * e] >= 0:       # green, but the street ahead is full
                                v = qh[2 * e]
                                if piece[v] + 1 < pieces(v):
                                    y = street(v, piece[v] + 1)
                                    if y >= 0 and occ[y] >= N.cap[y]:
                                        f[12] = 1
                        f[o + 1] = min(tot / 40, 3.)
                        f[o + 2] = min(ar[j, g] / 5, 3.)
                        f[o + 3] = min((tw[j, g] + bw[j, g]) / 2, 2.)
                    f[0] = 1
                    f[10] = age[j] / 40
                    f[11] = -1 if left > 0 else 1
                    f[13] = N.gap[j] / 10
                    f[16] = left / 20 if left > 0 else -min(over, 40) / 20
                    f[17] = Y.wet[(t + t0) // 900]
                    if N.one[j] >= 0 and f[1] == 0 and f[3] < .1 and f[4] == 0:
                        f[18] = 1
                    if f[1] == 0 and f[4] == 0 and f[5] + f[8] > 0:                               # green for nobody
                        f[18] = 1
                    f[19] = 1 if f[5] + f[7] + f[8] == 0 else 0
                    y = 0.
                    if agent == 2:
                        y = push - w[0, 0]
                    else:
                        for k in range(NF):
                            y += w[l, k] * f[k]
                        for h in range(NH):
                            z = w[l, NF + NF * NH + h]
                            for k in range(NF):
                                z += w[l, NF + h * NF + k] * f[k]
                            y += w[l, NF + NF * NH + NH + h] * np.tanh(z)
                    if y > 0 or (age[j] >= MAX_GREEN if agent == 2 else left == 0 and over >= hold):
                        gap[j] = N.gap[j] if N.one[j] < 0 else WALK      # people on foot always get their full time
                        switches += 1
            gr[j, 0], gr[j, 1] = gap[j] == 0 and phase[j] == 0, gap[j] == 0 and phase[j] == 1
        v = alarm[t]
        while v >= 0:
            u = nxt[v]
            nxt[v] = -1
            k = piece[v]
            if k < 0:
                if v < nb:
                    metre[v] = B.at[B.st0[v]]
                else:
                    if C.nav[v - nb]:
                        route[v - nb] = quickest(route[v - nb])
                    e = street(v, 0)
                    if occ[e] >= N.cap[e]:                   # no room to pull out yet
                        if t + 10 < T:
                            nxt[v] = alarm[t + 10]; alarm[t + 10] = v
                        v = u
                        continue
                enter(v, 0, t)
            else:
                h = 1
                if v < nb:
                    q = B.p0[v] + k
                    h = B.how[q]
                    if h == 3:
                        j, g = B.jun[q], B.grp[q]
                        if not gr[j, g]:
                            if metre[v] >= 0:                # start waiting: the detector sees the tram
                                tw[j, g] += 1
                                metre[v] = -metre[v] - 1
                            if t + 1 < T:
                                nxt[v] = alarm[t + 1]; alarm[t + 1] = v
                            v = u
                            continue
                        if metre[v] < 0:
                            tw[j, g] -= 1
                            metre[v] = -metre[v] - 1
                if h == 1 or h == 2:
                    q = 2 * street(v, k) + h - 1
                    if qh[q] < 0:
                        qh[q] = v; front[q] = t
                    else:
                        nxt[qt[q]] = v
                    qt[q] = v
                    qn[q] += 1
                    if N.junction[q // 2] >= 0 and not Y.dead[q // 2]:
                        ar[N.junction[q // 2], N.group[q // 2]] += 1
                    if v < nb and N.junction[q // 2] >= 0:
                        bw[N.junction[q // 2], N.group[q // 2]] += 1
                else:
                    leave(v, t)
            v = u
        first = (t * 7919) % m
        for z in range(m):
            if qh[2 * (z + first if z + first < m else z + first - m)] < 0 and qh[2 * (z + first if z + first < m else z + first - m) + 1] < 0 and credit[2 * (z + first if z + first < m else z + first - m)] >= 1. and credit[2 * (z + first if z + first < m else z + first - m) + 1] >= 1.:
                continue
            e = z + first if z + first < m else z + first - m
            j = N.junction[e]
            for q in (2 * e, 2 * e + 1):
                if qh[q] < 0:
                    credit[q] = min(credit[q] + rate[e], 1.)
                    continue
                if t % 10 == 0 and t >= score0:
                    sw[p, e] += qn[q]
                    if j >= 0:
                        jw[j] += qn[q]
                if j >= 0 and not gr[j, N.group[e]]:
                    credit[q] = 0.
                    continue
                r = rate[e] if q % 2 == 0 else .45 * Y.flow[(t + t0) // 900]
                credit[q] = min(credit[q] + r, max(1., r))
                while qh[q] >= 0 and credit[q] > 0:
                    v, before = qh[q], -1
                    k = piece[v]
                    if not room(v, e):
                            wait = STUCK if q % 2 else STUCK / max(1., N.lanes[e])      # every lane has its own first car
                            if t - front[q] >= wait:
                                if not (v >= nb and C.nav[v - nb] and eptr[v] < 0 and divert(v, e) and room(v, e)):
                                    squeezed += 1
                            else:                            # other lanes: is anyone near the front free to go?
                                x, y, found = v, nxt[v], False
                                for _ in range(int(3 * (N.lanes[e] - 1)) if q % 2 == 0 else 0):
                                    if y < 0:
                                        break
                                    if room(y, e):
                                        found = True
                                        break
                                    x, y = y, nxt[y]
                                if not found:
                                    break
                                v, before = y, x
                    if before < 0:
                        qh[q] = nxt[v]
                        front[q] = t
                    else:
                        nxt[before] = nxt[v]
                        if qt[q] == v:
                            qt[q] = before
                    nxt[v] = -1
                    qn[q] -= 1
                    if v < nb:
                        credit[q] -= B.size[v]
                        if j >= 0:
                            bw[j, N.group[e]] -= 1
                    else:
                        credit[q] -= 1.
                    leave(v, t)
    return ent, arr, lve, done, ts, tn, jw, squeezed, switches, route, sw, js
