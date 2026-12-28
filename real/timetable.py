"""Extracts one real weekday of bus and tram trips from the ZTM timetable:  python -m real.timetable [YYYYMMDD]
Writes data/transit.npz for the simulator and results/timetable_<day>.csv.gz, the full list of times."""
import csv, gzip, io, json, sys, zipfile
from collections import defaultdict
import numpy as np
from real.fetch import RAW
from real.streets import metres

ROOT = RAW.parents[1]
hms = lambda s: int(s[:-6]) * 3600 + int(s[-5:-3]) * 60 + int(s[-2:])


def main(day="20270112"):
    z = zipfile.ZipFile(RAW / "warsaw.zip")
    text = lambda f: io.TextIOWrapper(z.open(f), "utf-8-sig", newline="")
    rows = lambda f: csv.DictReader(text(f))
    service = {r["service_id"] for r in rows("calendar_dates.txt") if r["date"] == day and r["exception_type"] == "1"}
    assert service, f"no timetable for {day}"
    route = {r["route_id"]: r for r in rows("routes.txt") if r["route_type"] in "03"}
    trips = {r["trip_id"]: r for r in rows("trips.txt") if r["service_id"] in service and r["route_id"] in route}
    stop = {r["stop_id"]: r for r in rows("stops.txt")}
    st = defaultdict(list)
    pre = tuple({t.split(":")[0] + ":" for t in trips})
    with text("stop_times.txt") as h:
        head = next(h).strip().split(",")
        c = {k: head.index(k) for k in ("trip_id", "stop_sequence", "stop_id", "arrival_time", "departure_time", "pickup_type", "shape_dist_traveled")}
        for line in h:
            if not line.startswith(pre):
                continue
            v = line.rstrip("\r\n").split(",")
            if v[c["trip_id"]] in trips:
                st[v[c["trip_id"]]].append((int(v[c["stop_sequence"]]), v[c["stop_id"]], hms(v[c["arrival_time"]]), hms(v[c["departure_time"]]),
                                           v[c["pickup_type"]], float(v[c["shape_dist_traveled"]] or 0)))
    T = sorted((t for t in trips if len(st[t]) > 1), key=lambda t: min(st[t])[3])
    shapes = {s: i for i, s in enumerate(dict.fromkeys(trips[t]["shape_id"] for t in T))}
    pts = defaultdict(list)
    for r in rows("shapes.txt"):
        if r["shape_id"] in shapes:
            pts[r["shape_id"]].append((int(r["shape_pt_sequence"]), float(r["shape_pt_lon"]), float(r["shape_pt_lat"]), float(r["shape_dist_traveled"]) * 1000))
    sx, sy, sd, sp = [], [], [], [0]
    for s in shapes:
        p = np.array(sorted(pts[s]))
        x, y = metres(p[:, 1], p[:, 2])
        sx.append(x); sy.append(y); sd.append(p[:, 3]); sp.append(sp[-1] + len(p))
    used = {s: i for i, s in enumerate(dict.fromkeys(q[1] for t in T for q in st[t]))}
    S = np.array([q[2:4] + (used[q[1]], q[4] == "3", round(q[5] * 1000, 1)) for t in T for q in sorted(st[t])], float)
    ptr = np.cumsum([0] + [len(st[t]) for t in T])
    # the next trip of the same vehicle
    blocks, after = defaultdict(list), np.full(len(T), -1)
    for i, t in enumerate(T):
        if trips[t]["block_id"]:
            blocks[trips[t]["block_id"]].append(i)
    for b in blocks.values():
        for i, k in zip(b, b[1:]):
            if S[ptr[k], 1] >= S[ptr[i + 1] - 1, 0]:
                after[i] = k
    x, y = metres([float(stop[s]["stop_lon"]) for s in used], [float(stop[s]["stop_lat"]) for s in used])
    np.savez_compressed(ROOT / "data" / "transit.npz", day=day, tram=np.array([route[trips[t]["route_id"]]["route_type"] == "0" for t in T]),
        line=np.array([route[trips[t]["route_id"]]["route_short_name"] for t in T]), to=np.array([trips[t]["trip_headsign"] for t in T]),
        long=np.array(["M-np18" in trips[t]["fleet_type"] or "18" in trips[t]["fleet_type"] for t in T]), after=after,
        shape=np.array([shapes[trips[t]["shape_id"]] for t in T]), ptr=ptr, arr=S[:, 0].astype(int), dep=S[:, 1].astype(int), stop=S[:, 2].astype(int),
        request=S[:, 3].astype(bool), at=S[:, 4], sx=np.concatenate(sx), sy=np.concatenate(sy), sd=np.concatenate(sd), sp=np.array(sp),
        stop_name=np.array([f'{stop[s]["stop_name"]} {stop[s]["platform_code"] or stop[s]["stop_code"]}' for s in used]), stop_x=x, stop_y=y)
    clock = lambda s: f"{int(s) // 3600:02d}:{int(s) % 3600 // 60:02d}"
    with gzip.open(ROOT / "results" / f"timetable_{day}.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=6) as h:
        w = csv.writer(h)
        w.writerow(("line", "vehicle", "towards", "trip", "stop_number", "stop", "departure", "on_request"))
        for i, t in enumerate(T):
            r = route[trips[t]["route_id"]]
            for k, q in enumerate(sorted(st[t])):
                s = stop[q[1]]
                w.writerow((r["route_short_name"], "tram" if r["route_type"] == "0" else "bus", trips[t]["trip_headsign"], i, k + 1,
                            f'{s["stop_name"]} {s["platform_code"] or s["stop_code"]}', clock(q[3]), int(q[4] == "3")))
    tram = sum(route[trips[t]["route_id"]]["route_type"] == "0" for t in T)
    print(f"{day}: {len(T) - tram} bus and {tram} tram trips, {len(S)} timed stops, {len(used)} stops, {len(shapes)} different routes, "
          f"{(after >= 0).sum()} trips linked to the vehicle's next one; no shape: {sum(not pts[s] for s in shapes)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
