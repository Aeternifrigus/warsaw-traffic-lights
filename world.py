"""Shared set-up: the city, its trips and its junctions."""
from city import City
from sim import build, pack


def load(target=.75):
    c = City()
    paths = c.routes()
    x = [c.fit(paths, p)[0] for p in (0, 1)]
    net, added, y = build(c, paths, x, target)
    return c, paths, x, net, pack(c, paths), added, y
