"""What makes one real day different from another.

Weather    a real Warsaw day, hour by hour (Open-Meteo archive, 2023-2025). FHWA gives, for streets with lights, 10-25% lower
           speed on wet and 30-40% on snowy roads, and 2-21% less flow at the stop line; the steps within those ranges are mine.
Crashes    24,383 collisions in Warsaw in 2024 (police figures in ZDM's report), 67 a day. Assumed: half of them block a lane on a
           modelled street, for about 35 minutes; a third more per hour in rain or snow.
Demand     assumed: totals differ by 5% between days, the start and end areas by 15% (which moves counted roads by 5-6%),
           quarter hours by 8%, and the peaks move by 10 minutes.
Detectors  assumed: one street in twenty has a dead detector all day. Only the agent suffers from that."""
import json
from collections import namedtuple
import numpy as np
from real.fetch import RAW

Sky = namedtuple("Sky", "speed flow wet ie ia iz ix dead")     # per quarter hour from midnight; crashes: street, from, to, flow left; dead detectors
CRASHES, BLOCKING, MINUTES, DEAD = 24383 / 366, .5, 35, .05
_days = {}


def weather_days():
    """weekdays with all 24 hours from 04:00, by year"""
    if not _days:
        from datetime import date
        h = json.loads((RAW.parent / "weather/warsaw_hourly.json").read_text())["hourly"]
        n = len(h["time"]) // 24
        g = lambda k: np.array([v or 0. for v in h[k]])
        P, S, C, D = g("precipitation"), g("snowfall"), g("temperature_2m"), g("snow_depth")
        for d in range(n - 2):
            t = h["time"][d * 24][:10]
            if date.fromisoformat(t).weekday() < 5:
                s = slice(d * 24, d * 24 + 54)
                _days.setdefault(int(t[:4]), []).append((t, P[s], S[s], C[s], D[s]))
    return _days


def make(D, seed, t0, t1, test=False):
    r = np.random.default_rng([seed, 77])
    Y = weather_days()
    pool = Y[2025] if test else Y[2023] + Y[2024]
    day, P, S, C, depth = pool[r.integers(len(pool))]
    speed, flow = np.ones(54), np.ones(54)
    for lo, v, q in ((.1, .90, .96), (1, .84, .92), (4, .76, .85)):
        speed[P >= lo], flow[P >= lo] = v, q
    snow = (S > 0) | (depth >= .02) & (C < 1)
    speed[snow], flow[snow] = np.minimum(speed[snow], .68), np.minimum(flow[snow], .82)
    after = np.r_[False, (P >= .1)[:-1]] & (P < .1) & ~snow                # still wet
    speed[after], flow[after] = .95, .98
    G, F = D.W.G, (D.flow[0] + D.flow[1]) * D.W.G["len"] * D.W.G["cars"]
    from real.day import LEVEL
    rate = LEVEL[np.arange(48) % 24] / LEVEL.sum() * np.where(speed[:48] < .93, 1.33, 1) * CRASHES * BLOCKING
    n = r.poisson(rate[4:28])
    ia = (np.repeat(np.arange(4, 28), n) * 3600 + r.integers(0, 3600, n.sum())).astype(np.int64)
    iz = ia + (60 * MINUTES * r.lognormal(-.125, .5, len(ia))).astype(np.int64)
    ie = r.choice(len(F), len(ia), p=F / F.sum())
    lanes = D.net.lanes[ie]
    ix = np.where(lanes > 1, (lanes - 1) / lanes, .4)
    q = np.arange(200) // 4
    dead = r.random(len(F)) < DEAD
    info = dict(date=day, rain_mm=round(float(P[4:28].sum()), 1), snow_hours=int(snow[4:28].sum()), wet_hours=int((speed[4:28] < .93).sum()), crashes=len(ia))
    return Sky(speed[q], flow[q], (1 - speed[q]) * 3, ie, ia, iz, ix, dead), info


def calm(m):
    z = np.zeros(0, np.int64)
    return Sky(np.ones(200), np.ones(200), np.zeros(200), z, z, z, np.zeros(0), np.zeros(m, bool)), dict(date="calm")


def demand(D, seed):
    """factor per route, day total, and minutes the peaks move"""
    r = np.random.default_rng([seed, 78])
    m = len(D.net.cap)
    a, b = r.lognormal(-.011, .15, m), r.lognormal(-.011, .15, m)
    f = a[D.re[D.rp[:-1]]] * b[D.re[D.rp[1:] - 1]]
    return f, float(np.clip(r.normal(1, .05), .88, 1.12)), float(np.clip(r.normal(0, 10), -25, 25)), r.lognormal(0, .08, 200)
