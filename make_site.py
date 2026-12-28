"""Collects the data the website needs into site/data:  python make_site.py
Then look at it with:  python -m http.server -d site
The moving map and the trip planner use the files that real.export_day and real.export_trips wrote to live24; the charts use results/."""
import base64, csv, gzip, json, shutil
from array import array
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "site" / "data"
MAP_FILES = ("map", "trips", "ordinary_fixed", "ordinary_rl", "artificial_fixed", "artificial_rl",
             "graph", "times_ordinary_fixed", "times_ordinary_rl", "times_artificial_fixed", "times_artificial_rl")


def rows(name):
    with open(ROOT / "results" / name, newline="", encoding="utf-8") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def number(v):
    try:
        return float(v)
    except ValueError:
        return v


def unpack(packed):
    kind, text = packed
    return array({"uint8": "B", "uint16": "H"}[kind], gzip.decompress(base64.b64decode(text)))


def kind_of(name, is_tram):
    if is_tram:
        return "tram"
    if name.startswith("N"):
        return "night"
    if name.startswith("L"):
        return "local"
    return "suburban" if name[0] in "78" and len(name) == 3 else "city"


def lines():
    """every line with its kind and its number of trips in the day"""
    t = json.loads((ROOT / "live24/trips.json").read_text(encoding="utf-8"))
    line, tram = unpack(t["line"]), unpack(t["tram"])
    trips, trams = Counter(line), {l for l, x in zip(line, tram) if x}
    return [dict(name=n, kind=kind_of(n, i in trams), trips=trips[i]) for i, n in enumerate(t["lines"])]


def days():
    """delay per car on every unseen day, exam days first"""
    out = []
    for folder in ("exam", "later_days"):
        for f in sorted((ROOT / "results" / folder).glob("day_*.json")):
            z = json.loads(f.read_text())
            out.append(dict(seed=int(f.stem[4:]), later=folder == "later_days") |
                       {k: [round(z[f"{k}_{w}"]["delay"], 1) for w in ("textbook", "rl")] for k in ("ordinary", "artificial")})
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in MAP_FILES:
        shutil.copyfile(ROOT / "live24" / f"{name}.json", OUT / f"{name}.json")
    data = dict(lines=lines(), days=days(), hours=rows("delay_by_hour.csv"), exam=rows("exam.csv"), sensitivity=rows("sensitivity_day.csv"))
    (OUT / "results.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(data["lines"]), "lines,", sum(l["trips"] for l in data["lines"]), "trips,", len(data["days"]), "days;",
          f"{sum(f.stat().st_size for f in OUT.iterdir()) / 1e6:.0f} MB in {OUT}")
