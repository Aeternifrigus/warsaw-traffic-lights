"""Downloads the raw sources into data/raw:  python -m real.fetch
Timetable: ZTM Warszawa via mkuran.pl (GTFS). Streets, signals, tram tracks: OpenStreetMap."""
import urllib.parse, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BOX = "(52.09,20.85,52.37,21.28)"
KINDS = "motorway|trunk|primary|secondary|tertiary"
QUERIES = {
    "roads.json": f'way["highway"~"^({KINDS}|({KINDS})_link)$"]{BOX};out body;>;out skel qt;',
    "extra.json": f'(node["highway"="traffic_signals"]{BOX};way["railway"="tram"]{BOX};way["natural"="water"]["water"="river"]{BOX};);out geom qt;',
    "water.json": f'relation["natural"="water"]["water"="river"]{BOX};out geom;',
    "turns.json": f'relation["type"="restriction"]{BOX};out body;',
}


def get(url, to, data=None):
    if to.exists():
        return print("have", to.name)
    part = to.with_suffix(".part")
    q = urllib.request.Request(url, data, {"User-Agent": "city-sim/1.0"})
    with urllib.request.urlopen(q, timeout=300) as r, open(part, "wb") as h:
        while b := r.read(1 << 20):
            h.write(b)
    part.replace(to)
    print("got", to.name, to.stat().st_size)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    get("https://mkuran.pl/gtfs/warsaw.zip", RAW / "warsaw.zip")
    for f, q in QUERIES.items():
        get("https://overpass-api.de/api/interpreter", RAW / f,
            urllib.parse.urlencode({"data": "[out:json][timeout:240];" + q}).encode())
