"""Delay by hour, all days nobody practised on:  python -m real.chart_day   writes results/delay_by_hour.svg and .csv"""
import csv, json
import numpy as np
from real.day import ROOT

NAMES = {"textbook": ("Textbook lights", "#257de0"), "fixed": ("Tuned timed lights", "#00b894"), "rl": ("Agent", "#f47230")}
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
W, PW, PH, TOP, LEFT, GAP = 920, 390, 250, 120, 52, 40


def main():
    Z = [json.loads(f.read_text()) for d in ("exam", "later_days") for f in sorted((ROOT / "results" / d).glob("day_*.json"))]
    def hours(k):
        d, n = (np.array([z[k][q] for z in Z], float) for q in ("hour_delay", "hour_cars"))
        return (d * n).sum(0) / n.sum(0)
    V = {(f, k): hours(f"{f}_{k}") for f in ("ordinary", "artificial") for k in NAMES}
    same = all(np.array_equal(V[f, "fixed"], V[f, "textbook"]) for f in ("ordinary", "artificial"))
    show = [k for k in NAMES if not (same and k == "fixed")]
    label = {k: n for k, (n, _) in NAMES.items()} | ({"textbook": "Textbook lights = timed lights (tuning found nothing better)"} if same else {})
    top = max(v.max() for v in V.values())
    step = next(s for s in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if top / s <= 6)
    top = step * int(np.ceil(top / step))
    y = lambda v: TOP + PH * (1 - v / top)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {TOP + PH + 56}" font-family="Arial, sans-serif" font-size="13" role="img" aria-label="Average delay per car by hour of the day, {len(Z)} unseen days. Values in results/delay_by_hour.csv">',
         f'<rect width="100%" height="100%" fill="#ffffff"/><text x="{LEFT}" y="28" font-size="18" font-weight="700" fill="{INK}">Delay per car, by the hour the car sets off</text>',
         f'<text x="{LEFT}" y="48" fill="{SOFT}">Seconds lost against an empty city with no red lights, average of {len(Z)} simulated days nobody practised on</text>']
    x0 = LEFT
    for k in show:
        o.append(f'<path d="M{x0} 70h22" stroke="{NAMES[k][1]}" stroke-width="2"/><text x="{x0 + 28}" y="74" fill="{INK}">{label[k]}</text>')
        x0 += 50 + 7 * len(label[k])
    for i, (f, name) in enumerate((("ordinary", "Ordinary days"), ("artificial", "10% more cars and a stadium night"))):
        a = LEFT + i * (PW + GAP)
        x = lambda h: a + PW * (h + .5) / 24
        o.append(f'<text x="{a}" y="{TOP - 14}" font-weight="700" fill="{INK}">{name}</text>')
        for v in range(0, top + 1, step):
            o.append(f'<path d="M{a} {y(v):.1f}h{PW}" stroke="{GRID}"/>' + (f'<text x="{a - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="{SOFT}">{v:,}</text>' if i == 0 else ""))
        for h in range(0, 24, 4):
            o.append(f'<text x="{x(h):.1f}" y="{TOP + PH + 20}" text-anchor="middle" fill="{SOFT}">{(h + 4) % 24:02d}:00</text>')
        for k in show:
            o.append(f'<polyline fill="none" stroke="{NAMES[k][1]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{" ".join(f"{x(h):.1f},{y(v):.1f}" for h, v in enumerate(V[f, k]))}"/>')
    o.append(f'<text x="{LEFT}" y="{TOP + PH + 44}" fill="{SOFT}">Both panels use the same scale.</text></svg>')
    (ROOT / "results/delay_by_hour.svg").write_text("\n".join(o), encoding="utf-8")
    with open(ROOT / "results/delay_by_hour.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["hour"] + [f"{f}_{k}" for f, k in V])
        for i in range(24):
            w.writerow([f"{(i + 4) % 24:02d}:00"] + [round(v[i], 1) for v in V.values()])


if __name__ == "__main__":
    main()
