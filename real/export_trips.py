"""Packs what the trip planner on the website needs into live24:  python -m real.export_trips     (about 2 minutes)
graph.json     which street leads to which, lengths, free driving times and the ticket zone of every stop
times_*.json   average time cars spend on every street, per quarter hour, on the same day as real.export_day shows"""
import base64, csv, gzip, io, json, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from real.day import Day, ROOT, load_agent, load_plans
from real.export import b64
from real.export_day import KEEP, SEED, put
from real.fetch import RAW
from real.streets import KX, KY, LAT0, LON0, metres

u16 = np.uint16
DAYS = ("ordinary_fixed", "ordinary_rl", "artificial_fixed", "artificial_rl")


def zones(T):
    """ticket zone of every stop, from the nearest stop in the timetable feed: 1, 2, 3 for the border of both, 0 unknown"""
    with zipfile.ZipFile(RAW / "warsaw.zip") as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), encoding="utf-8-sig")))
    x, y = metres(np.array([float(r["stop_lon"]) for r in rows]), np.array([float(r["stop_lat"]) for r in rows]))
    zone = np.array([{"1": 1, "2": 2, "1+2": 3}.get(r.get("zone_id", ""), 0) for r in rows])
    out = []
    for a, b in zip(T["stop_x"], T["stop_y"]):
        d = np.hypot(x - a, y - b)
        out.append(zone[d.argmin()] if d.min() < 5 else 0)
    return np.array(out)


def unpack(packed):
    return gzip.decompress(base64.b64decode(packed[1]))


def times(D, what):
    """seconds per street and quarter hour; streets nobody used get the free time plus a short wait at a light"""
    w, ctl, reach = load_agent() if what.endswith("_rl") else (None, None, None)
    S = D.window(SEED, 4, 28, what.startswith("artificial"))
    keep = np.random.default_rng(5).random(len(S["C"].route)) < KEEP      # as real.export_day does: without it the day comes out slightly different
    R = D.go(S, load_plans(D), w, keep, span=900, ctl=ctl, reach=reach)
    n, free = R["tn"].astype(float), D.net.secs[:, None]
    mean = R["ts"] / np.maximum(n, 1)
    ratio = np.where(n >= 3, free / np.maximum(mean, 1), 1)
    shown = json.loads((ROOT / f"live24/{what}.json").read_text(encoding="utf-8"))["ratio"]
    same = unpack(b64(np.clip(ratio.T * 20, 0, 20), np.uint8)) == unpack(shown)
    print(what, "is the same day as on the map" if same else "DIFFERS from the day on the map: run real.export_day again")
    quiet = free + np.where(D.W.G["cluster"] >= 0, 15, 1)[:, None]
    put(f"times_{what}", dict(half=b64(np.clip(np.where(n > 0, mean, quiet) * 2, 1, 65535), u16)))


def main():
    D = Day()
    G, T = D.W.G, D.W.T
    put("graph", dict(kx=KX, ky=KY, lat0=LAT0, lon0=LON0, metres=b64(np.maximum(G["len"], 1), u16), free=b64(np.maximum(D.net.secs * 10, 1), u16),
        cars=b64(G["cars"], np.uint8), turns=b64(np.diff(G["tp"]), u16), to=b64(G["tv"], u16), zone=b64(zones(T), np.uint8)))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda w: times(D, w), DAYS))


if __name__ == "__main__":
    main()
