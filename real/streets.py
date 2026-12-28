"""Turns raw OpenStreetMap data into a directed road graph:  python -m real.streets"""
import json, math
from collections import Counter, defaultdict
import numpy as np
from real.fetch import RAW

OUT = RAW.parent / "streets.npz"
KIND = ["motorway", "trunk", "primary", "secondary", "tertiary"]
SPEED = [100, 80, 50, 50, 50]
LAT0, LON0 = 52.23, 21.01
KX, KY = 111320 * math.cos(math.radians(LAT0)), 111200


def metres(lon, lat):
    return (np.asarray(lon) - LON0) * KX, (np.asarray(lat) - LAT0) * KY


def num(s, d):
    try:
        return int(float(str(s).split(";")[0]))
    except ValueError:
        return d


def way_info(t):
    """For each direction: (general lanes, has bus lane, open to cars), or None if closed."""
    hw = t["highway"].replace("_link", "")
    k, link = KIND.index(hw), t["highway"].endswith("_link")
    ow = t.get("oneway")
    one = ow in ("yes", "1", "true", "-1") or t.get("junction") in ("roundabout", "circular") or (hw == "motorway" and ow != "no")
    if t.get("access") in ("no", "private") and not any(t.get(a) in ("yes", "designated") for a in ("bus", "psv", "motor_vehicle")):
        return None
    cars = not (t.get("motor_vehicle", t.get("vehicle", t.get("access", "yes"))) in ("no", "private") or t.get("motorcar") == "no")
    v = num(t.get("maxspeed"), 40 if link else SPEED[k])
    total = num(t.get("lanes"), (1 if link or k > 2 else 2) * (1 if one else 2))
    res = []
    for d, side in (("forward", "right"), ("backward", "left")):
        if one and d == "backward":
            res.append(None)
            continue
        n = total if one else num(t.get("lanes:" + d), max(1, total // 2))
        psv = 0
        for key in ("bus:lanes", "psv:lanes"):
            s = t.get(key if one else f"{key}:{d}") or (t.get(key + ":" + d) if one else None)
            if s:
                psv = max(psv, s.split("|").count("designated"))
        for key in ("lanes:psv", "lanes:bus"):
            psv = max(psv, num(t.get(key if one else f"{key}:{d}"), 0))
        if any(t.get(x) == "lane" for x in ("busway", "busway:both", "busway:" + side)):
            psv = max(psv, 1)
        res.append((max(1, n - psv), psv > 0, cars))
    if ow == "-1":
        res = [None, res[0]]
    return k, link, v, res


def largest_component(a, b, m):
    """Edges of the largest strongly connected part, so every car can get everywhere."""
    out, inn = defaultdict(list), defaultdict(list)
    for i in range(m):
        out[a[i]].append(b[i]); inn[b[i]].append(a[i])
    def reach(s, g):
        seen, st = {s}, [s]
        while st:
            for y in g[st.pop()]:
                if y not in seen:
                    seen.add(y); st.append(y)
        return seen
    best = set()
    for s in list(out)[::max(1, len(out) // 20)]:
        if s not in best:
            c = reach(s, out) & reach(s, inn)
            best = max(best, c, key=len)
    return best


def main():
    load = lambda f: json.load(open(RAW / f, encoding="utf-8"))["elements"]
    el = load("roads.json")
    pos = {e["id"]: (e["lon"], e["lat"]) for e in el if e["type"] == "node"}
    extra = load("extra.json")
    lights = {e["id"] for e in extra if e["type"] == "node"}
    seg, tags, nb = {}, {}, defaultdict(set)              # directed node pair -> way
    for e in el:
        if e["type"] != "way" or not (w := way_info(e["tags"])):
            continue
        tags[e["id"]] = (w, e["tags"].get("name") or e["tags"].get("ref") or "")
        for a, b in zip(e["nodes"], e["nodes"][1:]):
            if a == b:
                continue
            nb[a].add(b); nb[b].add(a)
            if w[3][0]: seg[a, b] = e["id"]
            if w[3][1]: seg[b, a] = e["id"]
    out = defaultdict(list)
    for a, b in seg:
        out[a].append(b)
    def through(n):
        """a node where the road simply carries on"""
        if len(nb[n]) != 2:
            return False
        x, y = nb[n]
        return ((x, n) in seg) == ((n, y) in seg) and ((y, n) in seg) == ((n, x) in seg)
    E = []
    for a, b in seg:
        if through(a):
            continue
        p = [a, b]
        while through(p[-1]) and p[-1] != a:
            x, y = nb[p[-1]]
            p.append(y if x == p[-2] else x)
        E.append(p)
    ways = [[seg[x] for x in zip(p, p[1:])] for p in E]
    carable = [all(tags[w][0][3][0 if tags[w][0][3][0] else 1][2] for w in ws) for ws in ways]
    keep = [i for i, c in enumerate(carable) if c]
    comp = largest_component([E[i][0] for i in keep], [E[i][-1] for i in keep], len(keep))
    cars = np.array([c and p[0] in comp and p[-1] in comp for c, p in zip(carable, E)])
    ids = {n: i for i, n in enumerate(dict.fromkeys(n for p in E for n in (p[0], p[-1])))}
    m = len(E)
    frm, to = np.array([ids[p[0]] for p in E]), np.array([ids[p[-1]] for p in E])
    L, lanes, endl, speed, kind, link, busl = (np.zeros(m) for _ in range(7))
    names, gx, gy, gp = [], [], [], [0]
    sig = np.full(m, -1.)                                  # metres before the end of the light, -1 none
    for i, (p, ws) in enumerate(zip(E, ways)):
        x, y = metres(*np.array([pos[n] for n in p]).T)
        d = np.hypot(np.diff(x), np.diff(y))
        L[i] = d.sum()
        info = []
        for w, a, b in zip(ws, p, p[1:]):
            k, lk, v, r = tags[w][0]
            fw = r[0] if r[1] is None else r[1] if r[0] is None else None
            if fw is None:                                 # two-way: which way are we going along it?
                fw = r[0] if DIR[w].get((a, b)) else r[1]
            info.append((k, lk, v, *fw))
        A = np.array(info, float)
        o = np.argsort(A[:, 3]); c = np.cumsum(d[o])
        lanes[i] = A[o[np.searchsorted(c, c[-1] / 2)], 3]
        endl[i] = A[-1, 3]
        speed[i] = L[i] / (d / A[:, 2]).sum()
        kind[i], link[i] = A[:, 0].min(), A[:, 1].max()
        busl[i] = (A[:, 4] * d).sum() / L[i] > .4
        names.append(Counter({tags[w][1]: 0 for w in ws}).most_common(1)[0][0] if len(set(ws)) == 1 else max(set(ws), key=lambda w: sum(q for q, u in zip(d, ws) if u == w)))
        if not isinstance(names[-1], str):
            names[-1] = tags[names[-1]][1]
        at = [k for k, n in enumerate(p) if n in lights and k > 0]
        if at:
            sig[i] = d[at[-1]:].sum()
        gx += list(x); gy += list(y); gp.append(len(gx))
    # one junction often has several lights: group those closer than 45 m, chained, within 90 m
    pts = []
    for i in np.flatnonzero(sig >= 0):
        pts.append((gx[gp[i + 1] - 1], gy[gp[i + 1] - 1], i))
    order = np.argsort([kind[i] for *_, i in pts])
    cl, cx = np.full(m, -1), []
    for q in order:
        x, y, i = pts[q]
        best = min(((math.hypot(x - u, y - v), j) for j, (u, v) in enumerate(cx)), default=(1e9, 0))
        if best[0] < 50:
            cl[i] = best[1]
        else:
            cl[i] = len(cx); cx.append((x, y))
    C = np.array(cx)
    # short pieces inside a junction do not stop again
    inside = np.array([cl[i] >= 0 and L[i] < 60 and math.hypot(gx[gp[i]] - C[cl[i], 0], gy[gp[i]] - C[cl[i], 1]) < 45 for i in range(m)])
    cl[inside] = -1
    # turns
    by_end, by_start = defaultdict(list), defaultdict(list)
    for i, p in enumerate(E):
        by_end[p[-1], ways[i][-1]].append(i); by_start[p[0], ways[i][0]].append(i)
    ban, only = set(), {}
    for r in load("turns.json"):
        t = r["tags"].get("restriction", "")
        if any(x in r["tags"].get("except", "") for x in ("motorcar",)):
            continue
        role = defaultdict(list)
        for q in r["members"]:
            role[q["role"]].append(q)
        if [q["type"] for q in role["via"]] != ["node"] or not role["from"] or not role["to"]:
            continue
        n = role["via"][0]["ref"]
        f = [i for q in role["from"] for i in by_end[n, q["ref"]]]
        g = [i for q in role["to"] for i in by_start[n, q["ref"]]]
        if t.startswith("no_"):
            ban |= {(a, b) for a in f for b in g}
        elif t.startswith("only_") and g:
            for a in f:
                only.setdefault(a, set()).update(g)
    ins = defaultdict(list)
    for i in range(m):
        ins[frm[i]].append(i)
    tp, tv, nban = [0], [], 0
    for i in range(m):
        o = [b for b in ins[to[i]] if not (E[b][-1] == E[i][0] and E[b][1] == E[i][-2])]
        ok = [b for b in o if (i, b) not in ban and (i not in only or b in only[i])]
        nban += len(o) - len(ok)
        tv += ok or o or ins[to[i]]
        tp.append(len(tv))
    np.savez_compressed(OUT, frm=frm, to=to, len=L, lanes=lanes.astype(int), endl=endl.astype(int), speed=speed, kind=kind.astype(int),
                        link=link.astype(bool), buslane=busl.astype(bool), cars=cars, cluster=cl, cxy=C, gx=np.array(gx), gy=np.array(gy),
                        gp=np.array(gp), tp=np.array(tp), tv=np.array(tv), names=np.array(names))
    print(f"{m} one-way road pieces, {L.sum() / 1000:.0f} km, {len(ids)} nodes, {cars.sum()} open to cars, {len(C)} signal junctions, "
          f"{(cl >= 0).sum()} signal approaches, bus lanes {L[busl > 0].sum() / 1000:.0f} km, {nban} turns banned")
    print("lengths", np.percentile(L, [5, 25, 50, 75, 95]).round(), "kinds", Counter(kind.astype(int)), "lanes", Counter(endl.astype(int)))


class _Dir(dict):
    """way id -> set of node pairs in the way's own direction"""
    def __missing__(self, w):
        return self.setdefault(w, {})


DIR = _Dir()


def _index():
    for e in json.load(open(RAW / "roads.json", encoding="utf-8"))["elements"]:
        if e["type"] == "way":
            DIR[e["id"]] = {p: True for p in zip(e["nodes"], e["nodes"][1:])}


if __name__ == "__main__":
    _index()
    main()
