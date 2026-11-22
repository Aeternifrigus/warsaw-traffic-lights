"""The city agent: one small network, shared by all junctions, scores each stage every 2 seconds.

It is trained by evolution strategies, a form of reinforcement learning that nudges the
network's weights towards lower total delay for the whole city. It starts as a copy of the tuned
fixed plan and learns when to leave it.
"""
from pathlib import Path
import numpy as np
from numba import njit
from sim import LOST, NP, T_END, legal, look, new_state, request, step

MODEL = Path(__file__).resolve().parent / "models" / "city_agent.npy"
EVERY = 2                                               # seconds between decisions
NF, NH = 13, 8
SIZE = NF + NF * NH + NH + NH


def start():
    w = np.zeros(SIZE)
    w[6] = 1.5                                          # "do what the fixed plan does"
    w[NF:NF + NF * NH] = np.random.default_rng(0).normal(0, .4, NF * NH)
    return w


@njit(cache=True)
def choose(N, S, t, w, plan, cyc, off, q, wt, c, M, a):
    f = np.zeros(NF)
    for j in range(len(N.sig)):
        if not N.sig[j]:
            continue
        a[j] = S.phase[j]
        if S.left[j] > 0:
            continue
        best, u, s = -1e18, (t + off[j]) % cyc, 0
        for p in range(NP):
            f[:] = 0
            if plan[j, p] > 0:                           # where the fixed plan stands
                if s - LOST <= u < s + plan[j, p] or u >= s - LOST + cyc:
                    f[6], f[7] = 1, min(((s + plan[j, p] - u) % cyc) / 60, 1.5)
                s += plan[j, p] + LOST
            if not M[j, p]:
                continue
            tot = lanes = 0.0
            for d in range(4):
                i = N.arm_in[j, d]
                if i < 0:
                    continue
                for g in range(2):
                    if not N.stage[j, p, d, g]:
                        continue
                    f[0] = max(f[0], min(q[i, g] / N.nl[i, g] / 10, 3))
                    f[2] = max(f[2], c[i, g] / N.nl[i, g] / 5)
                    f[11] = max(f[11], min(wt[i, g] / 60, 3))
                    tot += min(q[i, g], 30.0 * N.nl[i, g])
                    lanes += N.nl[i, g]
                    for e in range(1 if g == 0 else 2, 2 if g == 0 else 4):
                        o = N.arm_out[j, (d + e) % 4]
                        if o >= 0:
                            f[3] = max(f[3], S.occ[o] / N.cap[o])
            f[1] = tot / 60
            if p == S.phase[j]:
                f[4], f[5], f[9] = 1, min(S.age[j], 90) / 30, tot / max(lanes, 1) / 10
            f[8] = min(S.red[j, p], 150) / 60
            f[10] = p % 2
            f[12] = lanes / 8
            v = 0.0
            for k in range(NF):
                v += w[k] * f[k]
            for h in range(NH):
                z = w[NF + NF * NH + h]
                for k in range(NF):
                    z += w[NF + h * NF + k] * f[k]
                v += w[NF + NF * NH + NH + h] * np.tanh(z)
            if v > best:
                best, a[j] = v, p


@njit(cache=True)
def _run(N, S, w, plan, cyc, off, t0, t1):
    a = np.zeros(len(N.sig), np.int64)
    for t in range(t0, t1):
        if t % EVERY == 0:
            q, wt, c = look(N, S, t)
            choose(N, S, t, w, plan, cyc, off, q, wt, c, legal(N, S, q), a)
            request(N, S, a)
        step(N, S, t)


def run_policy(N, routes, trips, w, plan):
    S = new_state(N, routes, trips)
    _run(N, S, w, *plan, 0, T_END)
    return S
