"""24 hours, 04:00 to 04:00, under textbook, timed and learning lights, on ordinary days and with artificial traffic added:
python -m real.compare_day FIRST_SEED DAYS   writes results/exam/day_<seed>.json for each unseen day, then the table
python -m real.compare_day FIRST_SEED DAYS later   the same into results/later_days
python -m real.compare_day table             the table again, from the days already there"""
import csv, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from real.day import Day, H, ROOT, load_agent, load_plans, textbook_plans

EXAM, LATER = ROOT / "results/exam", ROOT / "results/later_days"


def summary(D, S, R):
    nb = len(S["B"].p0)
    d, hr = D.delays(S, R), S["C"].begin // H - 4
    late, tram, lh = D.late(S, R)
    lh = np.clip(lh - 4, 0, 23)
    G = D.W.G
    c = (np.hypot((D.W.D.ax + D.W.D.bx) / 2, (D.W.D.ay + D.W.D.by) / 2) < 5000)
    ts, tn = R["ts"][c].reshape(c.sum(), 24, -1).sum(2).sum(0), (R["tn"][c] * G["len"][c][:, None]).reshape(c.sum(), 24, -1).sum(2).sum(0)
    per = lambda v, k: (np.bincount(k, v, 24) / np.maximum(1, np.bincount(k, minlength=24))).round(2).tolist()
    bus = ~tram
    return dict(cars=len(d), artificial=int(S["fake"].sum()), delay=float(d.mean()), delay_real=float(d[~S["fake"]].mean()), worst5=float(np.percentile(d, 95)),
                unfinished=int((R["done"][nb:] < 0).sum()), squeezed=int(R["squeezed"]), switches=int(R["switches"]),
                bus_late3=float((late[bus] > 3).mean()), bus_late=float(np.maximum(0, late[bus]).mean()), tram_late3=float((late[tram] > 3).mean()), tram_late=float(np.maximum(0, late[tram]).mean()),
                hour_delay=per(d, hr), hour_cars=np.bincount(hr, minlength=24).tolist(), hour_bus_late3=per((late[bus] > 3) * 100., lh[bus]), hour_speed=(3.6 * tn / np.maximum(ts, 1)).round(1).tolist())


T95 = [np.nan, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13] + [2.1] * 50          # 95% range from few days


def versus(b, a):
    """delay b against delay a, day by day: what each day saves, and the 95% range of all days together from redrawing the days"""
    g = 1 - b / a
    k = np.random.default_rng(0).integers(0, len(a), (20000, len(a)))
    lo, hi = np.percentile(1 - b[k].sum(1) / a[k].sum(1), (2.5, 97.5))
    half = T95[len(g) - 1] * g.std(ddof=1) / len(g) ** .5 if len(g) > 1 else np.nan
    return dict(days=len(g), before=a.mean(), after=b.mean(), together=1 - b.sum() / a.sum(), together_low=lo, together_high=hi, average_day=g.mean(), average_day_low=g.mean() - half,
                average_day_high=g.mean() + half, median_day=np.median(g), better_on=int((g > 0).sum()), worst_day=g.min(), best_day=g.max())


def table():
    rows = []
    for days, folders in (("exam", [EXAM]), ("exam and later days", [EXAM, LATER])):
        Z = [json.loads(f.read_text()) for d in folders for f in sorted(d.glob("day_*.json"))]
        for f in ("ordinary", "artificial") if Z else ():
            v = {k: np.array([z[f"{f}_{k}"]["delay"] for z in Z]) for k in ("textbook", "fixed", "rl")}
            for k, name in (("textbook", "textbook"), ("fixed", "timed")):
                if k == "fixed" and (v[k] == v["textbook"]).all():          # the timed programme is the textbook one
                    continue
                r = versus(v["rl"], v[k])
                rows.append(dict(set=days, traffic=f, against=name) | {a: round(float(b), 4) for a, b in r.items()})
                print(f"{days}, {f}, agent against {name} lights, {r['days']} days: {r['before']:.1f} -> {r['after']:.1f} s per car. All days together {r['together']:+.1%} saved (95% range {r['together_low']:+.1%} to {r['together_high']:+.1%}); "
                      f"average day {r['average_day']:+.1%} ({r['average_day_low']:+.1%} to {r['average_day_high']:+.1%}), median {r['median_day']:+.1%}; better on {r['better_on']}, worst day {r['worst_day']:+.1%}, best {r['best_day']:+.1%}")
    with open(ROOT / "results/exam.csv", "w", newline="") as h:
        o = csv.DictWriter(h, list(rows[0]))
        o.writeheader()
        o.writerows(rows)


def main(first, days, folder=EXAM):
    t, D = time.time(), Day()
    folder.mkdir(exist_ok=True)
    P, (w, ctl, reach) = load_plans(D), load_agent()
    old = D.pack(textbook_plans(D))
    same = all(np.array_equal(a, b) for a, b in zip(P, old))          # tuning may have found nothing better than textbook
    def one(a):
        s, fake, who = a
        rl = who == "rl"
        S = D.window(s, 4, 28, fake, True, True)              # weather from 2025, which nobody practised on
        z = S["info"] | summary(D, S, D.go(S, old if who == "textbook" else P, w if rl else None, **(dict(ctl=ctl, reach=reach) if rl else {})))
        print(f"  {time.time() - t:4.0f} s  day {s} {'artificial' if fake else 'ordinary':10s} {who:8s} {z['delay']:7.1f} s/car, worst hour {max(z['hour_delay']):.0f}, still out {z['unfinished']}", flush=True)
        return a, z
    jobs = [(s, f, r) for s in range(first, first + days) for f in (False, True) for r in (("textbook", "rl") if same else ("textbook", "fixed", "rl"))]
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for (s, f, r), z in pool.map(one, jobs):
            q, name = out.setdefault(s, {}), "artificial" if f else "ordinary"
            q[f"{name}_{r}"] = z
            if same and r == "textbook":
                q[name + "_fixed"] = z
            if len(q) == 6:
                (folder / f"day_{s}.json").write_text(json.dumps(q))
    table()
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    table() if sys.argv[1:] == ["table"] else main(*map(int, sys.argv[1:3]), LATER if sys.argv[3:] == ["later"] else EXAM)
