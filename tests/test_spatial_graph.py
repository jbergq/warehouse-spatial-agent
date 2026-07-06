"""Graph relation primitive + Selection.graph().

Independent oracles (no re-implementation of the code under test):
  - components: a hand-written union-find over the same point set.
  - closest_pair: brute-force O(N^2) min over a small random set.
  - supports/order/upstream/downstream: a hand-built vertical stack with a known
    base->mid->top chain, plus a branch case checked by depth invariants.

Synthetic deterministic scenes carry the assertions; scene01 anchors a sanity
property (forklift clusters, a real buried pallet's removal order) to real data.
"""
from __future__ import annotations

import numpy as np

from wsa import structs
from wsa.scene.world import World
import wsa.scene.scene as sp
from wsa.scene import Scene

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=640, height=480)
_BOUNDS = (-50.0, -50.0, 100.0, 100.0)


def _obj(oid, cx, cy, cz=0.5, hx=0.5, hy=0.5, hz=0.5, cls="box") -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                        aabb_min=c - h, aabb_max=c + h)


def _scene(objects, bounds=_BOUNDS) -> Scene:
    return Scene(World(objects=objects, camera=_CAM, walks={}, bounds=bounds))


def _union_find_components(pts, d):
    """Oracle: undirected components by centre-distance threshold d."""
    n = len(pts)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(np.asarray(pts[i]) - np.asarray(pts[j]))) <= d:
                union(i, j)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted((len(g) for g in groups.values()), reverse=True)


# ────────────────────────────────────────────────────────────── components ────
class TestComponents:
    def test_three_well_separated_clusters(self):
        # 3 clusters near (0,0), (40,0), (0,40); members ~1.5 m apart, clusters 40 m apart.
        pts = [(0, 0), (1, 0), (0, 1),          # cluster A (3)
               (40, 0), (41, 0),                # cluster B (2)
               (0, 40), (1, 40), (0, 41), (1, 41)]  # cluster C (4)
        objs = [_obj(f"o{i}", x, y) for i, (x, y) in enumerate(pts)]
        g = _scene(objs).goods().graph(link=3.0)
        comps = g.components()
        sizes = sorted((c.count() for c in comps), reverse=True)
        assert sizes == _union_find_components(pts, 3.0)
        assert sizes == [4, 3, 2]

    def test_components_largest_first_and_partition(self):
        pts = [(0, 0), (1, 0), (40, 0), (40, 40)]
        g = _scene([_obj(f"o{i}", x, y) for i, (x, y) in enumerate(pts)]).goods().graph(link=3.0)
        comps = g.components()
        assert [c.count() for c in comps] == [2, 1, 1]   # sorted descending
        ids = sorted(i for c in comps for i in c.ids())   # exact partition, no dupes
        assert ids == sorted(_scene([_obj(f"o{i}", x, y)
                                     for i, (x, y) in enumerate(pts)]).goods().ids())

    def test_isolated_nodes(self):
        pts = [(0, 0), (1, 0), (40, 0)]   # third is alone at link=3
        g = _scene([_obj(f"o{i}", x, y) for i, (x, y) in enumerate(pts)]).goods().graph(link=3.0)
        iso = g.isolated()
        assert iso.count() == 1
        assert iso.first().x == 40


# ───────────────────────────────────────────────────────────── closest_pair ───
class TestClosestPair:
    def test_vs_brute_force(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform(0, 30, size=(12, 2))
        objs = [_obj(f"o{i}", float(x), float(y)) for i, (x, y) in enumerate(pts)]
        g = _scene(objs).goods().graph(link="touching")
        a, b, dist = g.closest_pair()
        # brute force oracle
        best = (None, None, np.inf)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dd = float(np.hypot(*(pts[i] - pts[j])))
                if dd < best[2]:
                    best = (i, j, dd)
        assert dist == best[2]
        assert {a.id, b.id} == {f"o{best[0]}", f"o{best[1]}"}

    def test_none_when_fewer_than_two(self):
        g = _scene([_obj("o0", 0, 0)]).goods().graph(link=1.0)
        assert g.closest_pair() is None
        g0 = _scene([]).goods().graph(link=1.0)
        assert g0.closest_pair() is None


# ───────────────────────────────────────────────── supports / order / closure ──
def _stack_scene():
    """A clean 3-high vertical stack: base (z 0-1) -> mid (1-2) -> top (2-3),
    all sharing the same footprint and in contact (tiny gaps within tol)."""
    return _scene([
        _obj("base", 0, 0, cz=0.5, hz=0.5),                       # bottom 0, top 1
        _obj("mid", 0, 0, cz=1.5 + 0.001, hz=0.5),                # bottom ~1.001, top ~2.001
        _obj("top", 0, 0, cz=2.5 + 0.002, hz=0.5),                # bottom ~2.002, top ~3.002
    ])


class TestSupports:
    def test_edges_form_the_chain(self):
        g = _stack_scene().goods().graph(link="supports")
        edges = {(u.id, v.id) for u, v in g.edges()}
        assert ("base", "mid") in edges
        assert ("mid", "top") in edges
        assert ("base", "top") not in edges      # not in contact → no direct edge
        # directed: reverse pairs absent
        assert ("mid", "base") not in edges and ("top", "mid") not in edges

    def test_downstream_upstream(self):
        s = _stack_scene()
        g = s.goods().graph(link="supports")
        assert set(g.downstream(s["base"]).ids()) == {"mid", "top"}
        assert set(g.upstream(s["top"]).ids()) == {"base", "mid"}
        assert g.upstream(s["base"]).count() == 0      # base rests on nothing
        assert g.downstream(s["top"]).count() == 0     # nothing rests on top

    def test_order_top_most_first(self):
        s = _stack_scene()
        g = s.goods().graph(link="supports")
        order = [e.id for e in g.order(s["base"])]
        assert order == ["top", "mid"]                 # top-most first; excludes base
        assert "base" not in order

    def test_neighbors_directed(self):
        s = _stack_scene()
        g = s.goods().graph(link="supports")
        # neighbors = out-edges (things it supports)
        assert set(g.neighbors(s["base"]).ids()) == {"mid"}
        assert g.neighbors(s["top"]).count() == 0


class TestSupportsBranch:
    def test_two_boxes_on_one_base(self):
        # one base; two boxes side-by-side resting on it (footprints both overlap base).
        s = _scene([
            _obj("base", 0, 0, cz=0.5, hx=1.0, hy=1.0, hz=0.5),     # 2x2 footprint, top 1
            _obj("L", -0.4, 0, cz=1.5, hx=0.4, hy=0.4, hz=0.5),     # rests on base, top 2
            _obj("R", 0.4, 0, cz=1.5, hx=0.4, hy=0.4, hz=0.5),      # rests on base, top 2
            _obj("cap", 0.4, 0, cz=2.5, hx=0.4, hy=0.4, hz=0.5),    # rests on R, top 3
        ])
        g = s.goods().graph(link="supports")
        # base supports both L and R; R additionally supports cap.
        assert set(g.downstream(s["base"]).ids()) == {"L", "R", "cap"}
        assert set(g.downstream(s["R"]).ids()) == {"cap"}
        assert g.downstream(s["L"]).count() == 0
        order = [e.id for e in g.order(s["base"])]
        assert set(order) == {"L", "R", "cap"}
        # cap must come out before R (it rests on R); nothing rests on L.
        assert order.index("cap") < order.index("R")

    def test_callable_directed_link(self):
        # custom asymmetric link a->b iff a.x < b.x : a strict left-to-right chain.
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 0), _obj("c", 10, 0)])
        g = s.goods().graph(link=lambda u, v: u.x < v.x)
        # downstream(a) = everything to its right (b, c); order top-most by .top
        assert set(g.downstream(s["a"]).ids()) == {"b", "c"}
        assert set(g.upstream(s["c"]).ids()) == {"a", "b"}


# ──────────────────────────────────────────────────────────── real scene01 ────
class TestScene01:
    def test_forklift_clusters(self):
        s = Scene.load("scene01")
        comps = s.objects("forklift").graph(link=6.0).components()
        assert len(comps) >= 1
        assert all(isinstance(c, sp.Selection) for c in comps)
        # components partition all forklifts exactly
        total = sum(c.count() for c in comps)
        assert total == s.objects("forklift").count()

    def test_buried_pallet_removal_order(self):
        s = Scene.load("scene01")
        # any pallet that has >=1 item stacked on it
        target = next(p for p in s.goods("pallet") if p.column_above().count() >= 1)
        column = target.column_above() | s.goods().where(lambda e: e.id == target.id)
        g = column.graph(link="supports")
        order = g.order(target)
        # removal order = exactly the blockers (downstream set), target excluded
        assert {e.id for e in order} == set(g.downstream(target).ids())
        assert target.id not in {e.id for e in order}
        assert len(order) >= 1
        # top-most first: no item is removed while something resting on it remains.
        # equivalently, for every directed edge u->v within the order, v precedes u.
        pos = {e.id: i for i, e in enumerate(order)}
        for u, v in g.edges():
            if u.id in pos and v.id in pos:
                assert pos[v.id] < pos[u.id]
