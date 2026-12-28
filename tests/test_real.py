"""Checks on the real-map simulation. Needs data/streets.npz, data/transit.npz and data/runs (see README)."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if not (ROOT / "data/runs/AM.npz").exists():
    pytest.skip("run python -m real.simulate AM first", allow_module_level=True)
Z, T, G = (np.load(ROOT / "data" / f) for f in ("runs/AM.npz", "transit.npz", "streets.npz"))
Z, T, G = dict(Z), dict(T), dict(G)
NB = int(Z["nb"])


def test_turns_follow_the_map():
    f = np.random.default_rng(0).integers(0, len(Z["ptr"]) - 1, 3000)
    for i in f:
        r = Z["E"][Z["ptr"][i]:Z["ptr"][i + 1]]
        assert G["cars"][r].all()
        assert (G["to"][r[:-1]] == G["frm"][r[1:]]).all()
        assert all(b in G["tv"][G["tp"][a]:G["tp"][a + 1]] for a, b in zip(r, r[1:]))


def test_nobody_goes_back_in_time_and_everybody_is_somewhere():
    ent, ep = Z["ent"], Z["ep"]
    n = np.repeat(np.arange(len(ep) - 1), np.diff(ep))
    same = n[1:] == n[:-1]
    a, b = ent[:-1][same], ent[1:][same]
    assert (b[(b >= 0)] > a[(b >= 0)]).all() and not ((a < 0) & (b >= 0)).any()
    last, first = ent[ep[1:] - 1], ent[ep[:-1]]
    done = Z["done"]
    assert (last[done >= 0] >= 0).all() and (done[done >= 0] > last[done >= 0]).all()
    assert (first[NB:] == Z["begin"][NB:]).mean() > .999


def test_buses_and_trams_keep_to_the_timetable_rules():
    for i in range(0, NB, 7):
        s = slice(Z["st0"][i], Z["st1"][i])
        arr, lve = Z["arr"][s], Z["lve"][s]
        k = arr >= 0
        assert (lve[k] >= T["dep"][s][k] - Z["t0"]).all()   # never early away from a stop
        assert (lve[k] > arr[k]).all() and (np.diff(arr[k]) > 0).all()


def test_flow_matches_the_counts():
    import json
    for p in ("AM", "PM"):
        r = json.loads((ROOT / f"results/real_{p}.json").read_text())
        assert r["counted_flow_median_error"] < .08 and .88 < r["counted_flow_total"] < 1.05


def test_lights_never_show_green_both_ways():
    a, b = Z["plan_start"], Z["plan_end"]
    both = (b > a).all(1)
    assert (a[both, 1] >= b[both, 0] + 5).all() and (b <= Z["plan_cyc"][:, None]).all()
