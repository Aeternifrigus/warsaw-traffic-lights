"""Packs one unseen day for the 24-hour map:  python -m real.export_day trips | ordinary_fixed | ordinary_rl | artificial_fixed | artificial_rl"""
import glob, json, sys
import numpy as np
from numba import njit
from real.day import Day, ROOT, load_agent, load_plans
from real.export import b64, lines_raw, thin

SEED, KEEP = 5000, .015
u16 = np.uint16


def put(name, d):
    f = ROOT / "live24" / f"{name}.json"
    f.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f.name, f"{f.stat().st_size / 1e6:.1f} MB")


@njit(cache=True)
def slim(t, d, ptr, tol):
    """drops points of a time-distance line that a straight line hits within tol metres"""
    keep = np.zeros(len(t), np.bool_)
    for i in range(len(ptr) - 1):
        a, e = ptr[i], ptr[i + 1]
        if e <= a:
            continue
        keep[a] = keep[e - 1] = True
        while a < e - 1:
            b, lo, hi = a + 1, -1e18, 1e18
            last = b
            while b < e:
                dt = t[b] - t[a]
                if dt <= 0:
                    ok = abs(d[b] - d[a]) <= tol
                else:
                    s = (d[b] - d[a]) / dt
                    ok = lo <= s <= hi
                    lo, hi = max(lo, (d[b] - tol - d[a]) / dt), min(hi, (d[b] + tol - d[a]) / dt)
                if not ok:
                    break
                last = b
                b += 1
            keep[last] = True
            a = last
    return keep


def trips(D):
    T = D.W.T
    pick, B = D.bus(4 * 3600, 24 * 3600)
    ix = lambda v: {s: i for i, s in enumerate(dict.fromkeys(v))}
    line, to, shp = ix(T["line"][pick].tolist()), ix(T["to"][pick].tolist()), ix(T["shape"][pick].tolist())
    q = np.concatenate([np.arange(a, b) for a, b in zip(B.st0, B.st1)])
    S, SD = [], []
    for s in shp:
        a, b = T["sp"][s], T["sp"][s + 1]
        x, y = np.clip(T["sx"][a:b], -32000, 32000), np.clip(T["sy"][a:b], -32000, 32000)
        k = thin(x, y, 5)
        S.append((x[k], y[k])); SD.append(T["sd"][a:b][k] / 2)
    put("trips", dict(lines=list(line), to=list(to), line=b64([line[v] for v in T["line"][pick].tolist()], u16), dest=b64([to[v] for v in T["to"][pick].tolist()], u16),
        tram=b64(T["tram"][pick], np.uint8), shape=b64([shp[v] for v in T["shape"][pick].tolist()], u16), shapes=lines_raw(S, SD),
        sn=b64(B.st1 - B.st0, u16), si=b64(T["stop"][q], u16), ss=b64((T["dep"][q] - 4 * 3600) // 60, u16)))


def main(what):
    D = Day()
    if what == "trips":
        return trips(D)
    if what == "summary":
        Z = [json.loads(open(f).read()) for d in ("exam", "later_days") for f in sorted(glob.glob(str(ROOT / f"results/{d}/day_*.json")))]          # only days of the city as it is now
        num = lambda k, f: [z[k][f] for z in Z]
        return put("summary", {k: {f: (np.mean(num(k, f), 0).round(3).tolist()) for f in Z[0][k] if not isinstance(Z[0][k][f], str)} | dict(days=len(Z), each=[round(v, 1) for v in num(k, "delay")]) for k in Z[0]})
    fake, rl = what.startswith("artificial"), what.endswith("_rl")
    S = D.window(SEED, 4, 28, fake)
    nb, nc, TT = len(S["B"].p0), len(S["C"].route), S["T"]
    keep = np.random.default_rng(5).random(nc) < KEEP
    w, ctl, reach = load_agent() if rl else (None, None, None)
    R = D.go(S, load_plans(D), w, keep, span=900, ctl=ctl, reach=reach)
    B, C, ent, ep, done, at = S["B"], S["C"], R["ent"], R["eptr"], R["done"], D.W.T["at"]
    # transit: points of time and distance
    kt, kd, kn = [], [], []
    for i in range(nb):
        n0 = B.p1[i] - B.p0[i]
        e = ent[ep[i]:ep[i] + n0]
        n = int((e >= 0).sum())
        q = np.arange(B.st0[i], B.st1[i])
        q = q[R["arr"][q] >= 0]
        end = B.s1[B.p0[i]:B.p1[i]][:n]
        s0 = np.r_[at[B.st0[i]], end[:-1]][:n]
        t1 = np.r_[e[1:n], done[i]][:n]
        k = np.searchsorted(at[q], end) - 1                # last stop on each piece, then the drive to the queue
        has = (k >= 0) & (at[q[np.maximum(k, 0)]] >= s0) if len(q) else np.zeros(n, bool)
        u = np.where(has, R["lve"][q[np.maximum(k, 0)]], e[:n]) if len(q) else e[:n]
        d = np.where(has, at[q[np.maximum(k, 0)]], s0) if len(q) else s0
        r = u + (end - d) / 9
        w = (t1 > 0) & (r < t1 - 2)
        t = np.r_[e[:n], R["arr"][q], R["lve"][q], r[w], done[i] if done[i] >= 0 else TT]
        x = np.r_[s0, at[q], at[q], end[w], end[-1] if n else 0]
        o = np.lexsort((x, t)); o = o[t[o] <= TT] if n else o[:0]
        kt.append(t[o]); kd.append(np.maximum.accumulate(x[o]) if n else x[:0]); kn.append(len(o))
    t, d, p = np.concatenate(kt), np.concatenate(kd), np.r_[0, np.cumsum(kn)]
    k = slim(t, d, p, 12.)
    kn = np.add.reduceat(np.r_[k, False].astype(int), p[:-1]) * (np.diff(p) > 0)
    q = np.concatenate([np.arange(a, b) for a, b in zip(B.st0, B.st1)])
    c = np.flatnonzero(keep & (ent[np.maximum(ep[nb:], 0)] >= 0))
    n0 = np.diff(C.rp)[R["route"][c]]
    ce, ct, cn, cs = [], [], [], []
    for i, n1 in zip(c, n0):
        a = ep[nb + i]
        e = ent[a:a + n1]
        n = int((e >= 0).sum())
        r = C.rp[R["route"][i]]
        ce.append(C.re[r:r + n]); ct.append(np.minimum(65535, np.diff(np.r_[e[:n], done[nb + i] if done[nb + i] >= 0 else TT]))); cn.append(n); cs.append(e[0])
    n = R["tn"].astype(float)
    ratio = np.where(n > 0, D.net.secs[:, None] / np.maximum(R["ts"] / np.maximum(n, 1), 1), 1)
    ratio[n < 3] = 1
    put(what, dict(t0=4 * 3600, T=TT, share=KEEP, ratio=b64(np.clip(ratio.T * 20, 0, 20), np.uint8),
        kn=b64(kn, u16), kt=b64(t[k] / 2, u16), kd=b64(d[k] / 2, u16), sa=b64(np.where(R["arr"][q] >= 0, np.minimum(R["lve"][q] // 2, 65534), 65535), u16),
        cn=b64(cn, u16), cs=b64(cs, np.uint32), ce=b64(np.concatenate(ce), u16), ct=b64(np.concatenate(ct), u16), cf=b64(S["fake"][c], np.uint8)))


if __name__ == "__main__":
    main(sys.argv[1])
