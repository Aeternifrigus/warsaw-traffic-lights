"""Train the city agent:  python train_agent.py --rounds 80"""
import argparse, csv, json, time
from multiprocessing import Pool
import numpy as np
from policy import MODEL, SIZE, run_policy, start
from sim import make_trips, score
from world import load

W = {}


def init(plans_file="models/fixed_plans.json"):
    c, P, x, N, R, _, _ = load()
    z = json.load(open(plans_file))
    W.update(P=P, x=x, N=N, R=R, plans=[(np.array(z[k]["plan"]), z[k]["cycle"], np.array(z[k]["offset"])) for k in ("AM", "PM")])


def job(a):
    w, seeds, vary = a
    out = []
    for p in (0, 1):
        for s in seeds:
            r = np.random.default_rng(s + 7)
            x = W["x"][p] * (r.lognormal(0, .2, len(W["x"][p])) if vary else 1)
            tr = make_trips(W["P"], x, s, r.uniform(.85, 1.05) if vary else 1)
            out.append(score(run_policy(W["N"], W["R"], tr, w, W["plans"][p])).mean())
    return np.array(out).reshape(2, -1).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=.12)
    ap.add_argument("--lr", type=float, default=.08)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    w = np.load(MODEL) if a.resume else start()
    m, v, best, log, t0 = np.zeros(SIZE), np.zeros(SIZE), 1e9, [], time.time()
    with Pool(a.workers, init) as pool:
        for r in range(a.rounds + 1):
            if r % 5 == 0:
                z = np.mean(pool.map(job, [(w, [s], False) for s in (800, 801, 802, 803)]), 0)   # not used in compare.py
                log.append((r, *z.round(2)))
                if z.sum() < best:
                    best = z.sum()
                    np.save(MODEL, w)
                print(f"round {r}  AM {z[0]:.1f}  PM {z[1]:.1f} s/car  {time.time()-t0:.0f}s", flush=True)
            e = rng.normal(size=(a.pairs, SIZE))
            seed = [20_000 + 1000 * a.seed + r]
            c = np.array(pool.map(job, [(w + s * a.sigma * n, seed, True) for n in e for s in (1, -1)], chunksize=1)).sum(1).reshape(-1, 2)
            rank = c.ravel().argsort().argsort().reshape(c.shape) / (c.size - 1) - .5
            g = ((rank[:, 0] - rank[:, 1])[:, None] * e).mean(0) / a.sigma
            m, v = .9 * m + .1 * g, .99 * v + .01 * g * g
            w = w - a.lr * (1 - .7 * r / a.rounds) * (m / (1 - .9 ** (r + 1))) / (np.sqrt(v / (1 - .99 ** (r + 1))) + 1e-8)
    with open("results/training.csv", "w", newline="") as h:
        csv.writer(h).writerows([("round", "valid_am_s", "valid_pm_s"), *log])


if __name__ == "__main__":
    main()
