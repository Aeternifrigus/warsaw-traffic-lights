import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np
import compare as C
from policy import run_policy
from sim import make_trips, run_fixed, score

C.init()
G = C.G


def run(agent, p=0, scale=1.0):
    tr = make_trips(G["P"], G["x"][p], 42, scale)
    return (run_policy(G["N"], G["R"], tr, G["w"], G["plans"][p]) if agent
            else run_fixed(G["N"], G["R"], tr, *G["plans"][p])[0])


def test_fitted_trips_match_every_counter():
    c = G["c"]
    for p in (0, 1):
        flow = c.fit(G["P"], p)[1]
        assert max(abs(flow[i] / (a, b)[p] - 1) for i, a, b, _ in c.obs) < .08


def test_no_car_is_lost_and_none_beats_free_flow():
    for agent in (False, True):
        S = run(agent)
        waiting = S.size.sum()
        unborn = len(S.t0) - S.ptr[0]
        placed = (S.done >= 0).sum()
        assert S.carry[0] == 0 and waiting + placed + unborn == len(S.t0)
        d = S.done >= 0
        assert (S.done[d] - S.t0[d] - S.free[d]).min() > -5


def test_signals_never_give_conflicting_green():
    N = G["N"]
    for j in np.flatnonzero(N.sig):
        for p in range(4):
            on = N.stage[j, p]
            assert not (on[[0, 2]].any() and on[[1, 3]].any())
            for h in (0, 1):                              # left turn never against oncoming straight traffic
                assert not (on[h, 0] and on[h + 2, 1]) and not (on[h + 2, 0] and on[h, 1])


def test_almost_empty_city_has_little_delay_and_agent_wins():
    assert score(run(True, scale=.05)).mean() < score(run(True)).mean()
    assert score(run(True)).mean() < score(run(False)).mean()
