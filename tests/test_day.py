"""Checks on the 24-hour simulation, its weather and crashes, and the lights agent."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if not all((ROOT / f).exists() for f in ("data/runs/AM.npz", "data/transit.npz", "data/weather/warsaw_hourly.json", "models/real_plans.json")):
    pytest.skip("needs the data files, see README", allow_module_level=True)
from real import chaos
from real.compare_day import versus
from real.day import Day, load_plans, lost, risk
from real.day_engine import SIZE


@pytest.fixture(scope="module")
def city():
    D = Day()
    return D, load_plans(D), D.window(400, 6, 9, False, True)


def test_same_seed_is_the_same_day(city):
    D, P, S = city
    Z = D.window(400, 6, 9, False, True)
    assert (S["C"].route == Z["C"].route).all() and (S["C"].begin == Z["C"].begin).all() and S["info"] == Z["info"]
    assert all(np.array_equal(a, b) for a, b in zip(S["sky"], Z["sky"]))
    A, B = D.go(S, P), D.go(Z, P)
    assert lost(D, S, A) == lost(D, Z, B)


def test_exam_weather_was_never_practised_on(city):
    D = city[0]
    exam = {chaos.make(D, s, 0, 0, True)[1]["date"][:4] for s in range(40)}
    practice = {chaos.make(D, s, 0, 0)[1]["date"][:4] for s in range(40)}
    assert exam == {"2025"} and practice == {"2023", "2024"}


def test_bad_weather_and_crashes_only_slow_things_down(city):
    D = city[0]
    for s in range(30):
        k, info = chaos.make(D, s, 0, 0)
        assert (k.speed <= 1).all() and (k.speed > .6).all() and (k.flow <= 1).all() and (k.flow > .7).all()
        assert ((k.ix > 0) & (k.ix < 1)).all() and (k.iz > k.ia).all()
        assert D.W.G["cars"][k.ie].all()


def test_cars_arrive_after_they_leave_and_the_city_does_not_freeze(city):
    D, P, S = city
    R = D.go(S, P)
    d, b = R["done"][len(S["B"].p0):], S["C"].begin - S["t0"]
    assert (d[d >= 0] > b[d >= 0]).all()
    early = b < 3600
    assert (d[early] >= 0).mean() > .9


def test_agent_that_learned_nothing_is_the_timed_programme(city):
    D, P, S = city
    w = np.zeros((D.J["n"], SIZE))
    w[:, 11] = 3
    a, b = lost(D, S, D.go(S, P)), lost(D, S, D.go(S, P, w))
    assert abs(b / a - 1) < .01


def test_dead_detectors_only_touch_the_agent(city):
    D, P, S = city
    Z = dict(S, sky=S["sky"]._replace(dead=np.zeros_like(S["sky"].dead)))
    assert lost(D, S, D.go(S, P)) == lost(D, Z, D.go(Z, P))
    w = np.zeros((D.J["n"], SIZE)); w[:, 11], w[:, 18], w[:, 20] = 3, 6, -6
    f = lambda q: lost(D, q, D.go(q, P, w))
    assert f(S) != f(Z)


def test_agent_works_across_parts_of_the_day(city):
    """evening into night, with every light on its own weights per programme"""
    D, P, _ = city
    S = D.window(401, 18.5, 21, False, True)
    w = np.zeros((4 * D.J["n"], SIZE))
    w[:, 11] = 3
    a, b = D.go(S, P), D.go(S, P, w)
    assert abs(lost(D, S, b) / lost(D, S, a) - 1) < .01
    assert abs(b["jw"].sum() / a["jw"].sum() - 1) < .02 and (a["jw"] >= 0).all() and (b["jw"] >= 0).all()


def test_more_artificial_traffic_is_more_cars(city):
    D = city[0]
    n = [len(D.cars(402, 7 * 3600, 9 * 3600, a, True)[0]) for a in (False, 1, 2)]
    assert 1.08 < n[1] / n[0] < 1.12 and 1.17 < n[2] / n[0] < 1.23


def test_risk_counts_bad_days_extra():
    assert risk(np.ones(8)) == pytest.approx(1)
    assert risk(np.array([.9, .9, .9, 1.3])) > risk(np.ones(4) * 1.0)


def test_comparison_of_days():
    a = np.array([100., 100., 200.])
    r = versus(a * .9, a)
    assert r["together"] == pytest.approx(.1) and r["better_on"] == 3 and r["together_low"] == pytest.approx(.1)
    r = versus(np.array([90., 90., 260.]), a)
    assert r["together"] < 0 < r["median_day"] and r["worst_day"] == pytest.approx(-.3)


def test_newer_counts_are_in_use():
    from real import demand
    assert demand.COUNTS == 2023
    x = np.genfromtxt(ROOT / "data/zdm_counts_2023.csv", delimiter=",", names=True, encoding="utf-8")
    assert len(x) == 124
