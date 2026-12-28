"""Packs the map and both simulated peaks for the live map:  python -m real.export map|AM|PM"""
import base64, gzip, json, sys
import numpy as np
from real.fetch import RAW
from real.streets import metres

ROOT = RAW.parents[1]
KEEP = .06                                                 # share of cars shown as dots


def b64(a, t):
    a = np.asarray(a)
    i = np.iinfo(t)
    assert a.size == 0 or (a.min() >= i.min and a.max() <= i.max), (a.min(), a.max(), t)
    return [np.dtype(t).name, base64.b64encode(gzip.compress(np.rint(a).astype(t).tobytes(), 6, mtime=0)).decode()]


def thin(x, y, tol):
    """Douglas-Peucker: which points to keep"""
    keep, st = np.zeros(len(x), bool), [(0, len(x) - 1)]
    keep[[0, -1]] = True
    while st:
        a, b = st.pop()
        if b - a < 2:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]
        l = np.hypot(dx, dy)
        px, py = x[a + 1:b] - x[a], y[a + 1:b] - y[a]
        d = np.hypot(px, py) if l < 1 else abs(px * dy - py * dx) / l
        k = int(d.argmax())
        if d[k] > tol:
            keep[a + 1 + k] = True
            st += [(a, a + 1 + k), (a + 1 + k, b)]
    return keep


def lines(L, tol):
    P = [(x[k], y[k]) for x, y in L for k in [thin(x, y, tol)]]
    return dict(n=b64([len(p[0]) for p in P], np.uint16), x=b64(np.concatenate([p[0] for p in P]), np.int16), y=b64(np.concatenate([p[1] for p in P]), np.int16))


def save(name, d):
    f = ROOT / "live" / f"{name}.json"
    f.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f.name, f"{f.stat().st_size / 1e6:.1f} MB")


def main(what):
    G, T = dict(np.load(ROOT / "data/streets.npz")), dict(np.load(ROOT / "data/transit.npz"))
    if what == "map":
        geo = lambda g: metres([p["lon"] for p in g if p], [p["lat"] for p in g if p])
        tracks = [geo(e["geometry"]) for e in json.load(open(RAW / "extra.json", encoding="utf-8"))["elements"] if e["type"] == "way" and e["tags"].get("railway") == "tram"]
        water = [geo(m["geometry"]) for e in json.load(open(RAW / "water.json", encoding="utf-8"))["elements"] for m in e["members"] if m["type"] == "way" and m["role"] != "inner"]
        clip = lambda L: [(np.clip(x, -32000, 32000), np.clip(y, -32000, 32000)) for x, y in L if len(x) > 1]
        nm = {n: i for i, n in enumerate(dict.fromkeys(G["names"].tolist()))}
        gp = G["gp"]
        used = np.unique(T["stop"])
        save("map", dict(roads=lines([(G["gx"][a:b], G["gy"][a:b]) for a, b in zip(gp, gp[1:])], 3), kind=b64(G["kind"], np.uint8),
            name=b64([nm[n] for n in G["names"].tolist()], np.uint16), names=list(nm), tracks=lines(clip(tracks), 3), water=lines(clip(water), 8),
            stops=T["stop_name"].tolist(), sx=b64(np.clip(T["stop_x"], -32000, 32000), np.int16), sy=b64(np.clip(T["stop_y"], -32000, 32000), np.int16)))
        return
    Z = dict(np.load(ROOT / "data/runs" / f"{what}.npz"))
    nb, ent, ep, done, t0, TT = int(Z["nb"]), Z["ent"], Z["ep"], Z["done"], int(Z["t0"]), int(Z["T"])
    V = {k: Z[k] for k in ("p0", "p1", "edge", "s1", "st0", "st1")}
    v = np.minimum(G["speed"], 110) / 3.6 * .9
    free = G["len"] / v
    ratio = np.where(Z["tn"] > 0, free[:, None] / np.maximum(Z["ts"] / np.maximum(Z["tn"], 1), 1), 1)
    pick = Z["pick"]
    shp = {s: i for i, s in enumerate(dict.fromkeys(T["shape"][pick].tolist()))}
    kn, kt, kd, sn, si, ss, sa = [], [], [], [], [], [], []
    for i in range(nb):
        a, b = ep[i], ep[i + 1]
        e = ent[a:b]
        n = int((e >= 0).sum())
        q = np.arange(V["st0"][i], V["st1"][i])
        ar, lv = Z["arr"][q], Z["lve"][q]
        ok = ar >= 0
        end = V["s1"][V["p0"][i]:V["p1"][i]]
        s0 = np.r_[T["at"][q[0]], end[:-1]]
        ev = list(zip(e[:n], s0[:n])) + list(zip(ar[ok], T["at"][q[ok]])) + list(zip(lv[ok], T["at"][q[ok]]))
        for k in range(n):                                 # reaches the back of the queue, then waits
            t1 = e[k + 1] if k + 1 < n else done[i]
            s = q[ok & (T["at"][q] >= s0[k]) & (T["at"][q] < end[k])]
            u, d = (Z["lve"][s[-1]], T["at"][s[-1]]) if len(s) else (e[k], s0[k])
            r = u + (end[k] - d) / 9
            if t1 > 0 and r < t1 - 2:
                ev.append((r, end[k]))
        ev = np.array(sorted(ev), float).reshape(-1, 2)
        ev = ev[ev[:, 0] < TT]
        kn.append(len(ev)); kt.append(ev[:, 0]); kd.append(np.maximum.accumulate(ev[:, 1]) / 2 if len(ev) else ev[:, 1])
        sn.append(len(q)); si.append(T["stop"][q]); ss.append((T["dep"][q] - t0) // 60)
        sa.append(np.where(ok, lv, 65535))
    ln = {l: i for i, l in enumerate(dict.fromkeys(T["line"][pick].tolist()))}
    to = {l: i for i, l in enumerate(dict.fromkeys(T["to"][pick].tolist()))}
    S, SD = [], []
    for s in shp:
        a, b = T["sp"][s], T["sp"][s + 1]
        x, y = np.clip(T["sx"][a:b], -32000, 32000), np.clip(T["sy"][a:b], -32000, 32000)
        k = thin(x, y, 4)
        S.append((x[k], y[k])); SD.append(T["sd"][a:b][k] / 2)
    r = np.random.default_rng(0)
    c = nb + np.flatnonzero((r.random(len(ep) - 1 - nb) < KEEP) & (ent[ep[nb:-1]] >= 0))
    ce, ct, cn = [], [], []
    for i in c:
        e = ent[ep[i]:ep[i + 1]]
        n = int((e >= 0).sum())
        fin = done[i] if done[i] >= 0 else TT
        ce.append(V["edge"][V["p0"][i]:V["p0"][i] + n]); ct.append(np.r_[e[0], np.diff(np.r_[e[:n], fin])]); cn.append(n)
    rep = json.loads((ROOT / "results" / f"real_{what}.json").read_text())
    save(what, dict(t0=t0, T=TT, share=KEEP, report=rep, ratio=b64(np.clip(ratio, 0, 1).T * 100, np.uint8),
        lines=list(ln), to=list(to), line=b64([ln[l] for l in T["line"][pick].tolist()], np.uint16), dest=b64([to[l] for l in T["to"][pick].tolist()], np.uint16),
        tram=b64(T["tram"][pick], np.uint8), shape=b64([shp[s] for s in T["shape"][pick].tolist()], np.uint16),
        shapes=lines_raw(S, SD), kn=b64(kn, np.uint16), kt=b64(np.concatenate(kt), np.uint16), kd=b64(np.concatenate(kd), np.uint16),
        sn=b64(sn, np.uint16), si=b64(np.concatenate(si), np.uint16), ss=b64(np.concatenate(ss), np.int16), sa=b64(np.concatenate(sa), np.uint16),
        cn=b64(cn, np.uint16), ce=b64(np.concatenate(ce), np.uint16), ct=b64(np.concatenate(ct), np.uint16)))


def lines_raw(P, D):
    return dict(n=b64([len(p[0]) for p in P], np.uint16), x=b64(np.concatenate([p[0] for p in P]), np.int16), y=b64(np.concatenate([p[1] for p in P]), np.int16), d=b64(np.concatenate(D), np.uint16))


if __name__ == "__main__":
    main(sys.argv[1])
