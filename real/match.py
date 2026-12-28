"""Lays each bus route onto the streets and finds the lights each tram route crosses."""
import math
import numpy as np
from numba import njit, prange

STEP, CELL, NC = 15.0, 60.0, 6


@njit(cache=True)
def _grid(gx, gy, gp, x0, y0, nx, ny):
    """cell -> street segments that touch its surroundings"""
    n = np.zeros(nx * ny + 1, np.int64)
    for fill in (False, True):
        if fill:
            ptr = np.zeros(nx * ny + 1, np.int64)
            ptr[1:] = np.cumsum(n[:-1])
            pos, se, sk = ptr.copy(), np.zeros(ptr[-1], np.int64), np.zeros(ptr[-1], np.int64)
        for e in range(len(gp) - 1):
            for k in range(gp[e], gp[e + 1] - 1):
                a, b = sorted((gx[k], gx[k + 1])), sorted((gy[k], gy[k + 1]))
                for i in range(int((a[0] - 25 - x0) / CELL), int((a[1] + 25 - x0) / CELL) + 1):
                    for j in range(int((b[0] - 25 - y0) / CELL), int((b[1] + 25 - y0) / CELL) + 1):
                        if 0 <= i < nx and 0 <= j < ny:
                            c = i * ny + j
                            if fill:
                                se[pos[c]], sk[pos[c]] = e, k
                                pos[c] += 1
                            else:
                                n[c] += 1
    return ptr, se, sk


@njit(cache=True)
def _path(px, py, bx, by, ptr, se, sk, gx, gy, gd, x0, y0, nx, ny, tp, tv):
    """Cheapest sequence of streets under the samples; -1 where the bus is on a small street."""
    n = len(px)
    ce, cd, cc = np.full((n, NC + 1), -1), np.zeros((n, NC + 1)), np.full((n, NC + 1), 1e18)
    cost, back = np.full((n, NC + 1), 1e18), np.zeros((n, NC + 1), np.int64)
    for s in range(n):
        cc[s, NC] = 2.2
        i, j = int((px[s] - x0) / CELL), int((py[s] - y0) / CELL)
        if 0 <= i < nx and 0 <= j < ny:
            for q in range(ptr[i * ny + j], ptr[i * ny + j + 1]):
                e, k = se[q], sk[q]
                ux, uy = gx[k + 1] - gx[k], gy[k + 1] - gy[k]
                l = math.hypot(ux, uy)
                if l < .01 or (ux * bx[s] + uy * by[s]) / l < .75:
                    continue
                f = min(1, max(0, ((px[s] - gx[k]) * ux + (py[s] - gy[k]) * uy) / l / l))
                d = math.hypot(gx[k] + f * ux - px[s], gy[k] + f * uy - py[s])
                if d > 22:
                    continue
                c, slot = (d / 9) ** 2, -1
                for z in range(NC):
                    if ce[s, z] == e:
                        slot = z
                if slot < 0:
                    slot = int(np.argmax(cc[s, :NC]))
                if c < cc[s, slot]:
                    ce[s, slot], cc[s, slot], cd[s, slot] = e, c, gd[k] + f * l
        for z in range(NC + 1):
            if cc[s, z] > 1e17:
                continue
            if s == 0:
                cost[s, z] = cc[s, z]
                continue
            for y in range(NC + 1):
                if cost[s - 1, y] > 1e17:
                    continue
                a, b = ce[s - 1, y], ce[s, z]
                if a == b:
                    t = 0. if a < 0 or cd[s, z] >= cd[s - 1, y] - 5 else 6.
                elif a < 0 or b < 0:
                    t = 2.5
                else:
                    t = 5.
                    for u in tv[tp[a]:tp[a + 1]]:
                        if u == b:
                            t = .2
                            break
                        for w in tv[tp[u]:tp[u + 1]]:
                            if w == b:
                                t = min(t, .6)
                if cost[s - 1, y] + t + cc[s, z] < cost[s, z]:
                    cost[s, z], back[s, z] = cost[s - 1, y] + t + cc[s, z], y
    re, rd = np.full(n, -1), np.zeros(n)
    z = int(np.argmin(cost[-1]))
    for s in range(n - 1, -1, -1):
        re[s], rd[s] = ce[s, z], cd[s, z]
        z = back[s, z]
    return re, rd


def pieces(G, T, group):
    """For every shape a list of (street or -1, from metre, to metre, how it ends, signal junction, signal group).
    Ends: 0 rolls on, 1 joins the queue at the end of the street, 3 tram light."""
    gx, gy, gp = G["gx"], G["gy"], G["gp"]
    gd = np.concatenate([np.r_[0, np.cumsum(np.hypot(np.diff(gx[a:b]), np.diff(gy[a:b])))] for a, b in zip(gp, gp[1:])])
    x0, y0 = gx.min() - 100, gy.min() - 100
    nx, ny = int((gx.max() - x0) / CELL) + 3, int((gy.max() - y0) / CELL) + 3
    ptr, se, sk = _grid(gx, gy, gp, x0, y0, nx, ny)
    tram = np.zeros(len(T["sp"]) - 1, bool)
    tram[T["shape"][T["tram"]]] = True
    out, on, tot = [], 0., 0.
    for s in range(len(tram)):
        a, b = T["sp"][s], T["sp"][s + 1]
        x, y, d = T["sx"][a:b], T["sy"][a:b], T["sd"][a:b]
        q = np.r_[np.arange(0, d[-1], STEP), d[-1]]
        px, py = np.interp(q, d, x), np.interp(q, d, y)
        bx, by = np.gradient(px), np.gradient(py)
        l = np.maximum(np.hypot(bx, by), .01)
        P = []
        if tram[s]:
            D = np.hypot(px[:, None] - G["cxy"][:, 0], py[:, None] - G["cxy"][:, 1])
            hit = sorted((int(D[:, c].argmin()), c) for c in np.flatnonzero(D.min(0) < 32))
            last, p0 = -1e9, 0.
            for k, c in hit:
                at = max(q[k] - 20, 0)
                if at - last < 130 or at < 20:             # lights of one large junction work together
                    continue
                P.append((-1, p0, at, 3, c, group(c, bx[k] / l[k], by[k] / l[k])))
                last = p0 = at
            P.append((-1, p0, d[-1], 0, -1, 0))
        else:
            e, ed = _path(px, py, bx / l, by / l, ptr, se, sk, gx, gy, gd, x0, y0, nx, ny, G["tp"], G["tv"])
            cut = np.flatnonzero(np.diff(e)) + 1
            for i, j in zip(np.r_[0, cut], np.r_[cut, len(e)]):
                m0, m1 = q[i] if i else 0., q[j] if j < len(q) else d[-1]
                w = int(e[i])
                full = w >= 0 and j < len(q) and G["len"][w] - ed[j - 1] < 45
                P.append((w, m0, m1, 1 if full else 0, -1, 0))
                tot += m1 - m0
                on += (m1 - m0) * (w >= 0)
        out.append(P)
    return out, on / tot
