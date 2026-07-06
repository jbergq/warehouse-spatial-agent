"""Graph: a relation view over a Selection (Scene API, additive).

Nodes are the selection's entities; edges are a chosen relation. Built by
Selection.graph(link=...) so it composes back into the types the agent already
knows (returns Selection / Entity). Adjacency is built once at construction,
O(N^2) over the selection's entities (selections passed to graph() are small,
e.g. forklifts or one stacked column).

link options:
  number d   undirected edge if the 2D footprint gap between two entities is
             <= d metres (edge-to-edge; 0 if footprints touch/overlap).
  "touching" undirected edge if footprints overlap or abut (gap <= 0).
  "supports" DIRECTED edge u -> v meaning "u supports v" (v rests on u):
             edge iff v.on_top_of(u) AND v sits strictly higher (v.bottom >
             u.bottom). on_top_of's 0.3 m tolerance absorbs small inter-item
             z-gaps; the strict-higher test prevents two items in the SAME tier
             (equal bottoms, overlapping footprints, gap < tol) from spuriously
             "supporting" each other; that would otherwise be a 2-cycle.
  callable   (a, b) -> bool; directed if asymmetric.

Imports: numpy. No higher layers (receives Entity/Selection instances from callers; no wsa imports).
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _gap(a, b) -> float:
    """2D edge-to-edge footprint gap (metres); 0 if footprints touch/overlap."""
    ax0, ay0, ax1, ay1 = a.footprint
    bx0, by0, bx1, by1 = b.footprint
    dx = max(bx0 - ax1, ax0 - bx1, 0.0)
    dy = max(by0 - ay1, ay0 - by1, 0.0)
    return float((dx * dx + dy * dy) ** 0.5)


class Graph:
    """Relation view over a Selection. Undirected unless the link is directed
    ("supports" or an asymmetric callable). Methods return Selection / Entity."""
    __slots__ = ("_s", "_sel", "_ents", "_directed", "_adj", "_radj")

    def __init__(self, selection, link="touching"):
        self._s = selection._s
        self._sel = selection
        self._ents = selection.all()
        pred, self._directed = self._predicate(link)
        n = len(self._ents)
        self._adj = {i: set() for i in range(n)}     # out-edges (i -> j)
        self._radj = {i: set() for i in range(n)}     # in-edges  (j <- i)
        for i in range(n):
            a = self._ents[i]
            lo = 0 if self._directed else i + 1
            for j in range(lo, n):
                if i == j:
                    continue
                if pred(a, self._ents[j]):
                    self._adj[i].add(j)
                    self._radj[j].add(i)
                    if not self._directed:
                        self._adj[j].add(i)
                        self._radj[i].add(j)

    @staticmethod
    def _predicate(link):
        """-> (pred(a, b) -> bool, directed: bool)."""
        if callable(link):
            return link, True
        if link == "touching":
            return (lambda a, b: _gap(a, b) <= 0.0), False
        if link == "supports":
            # a -> b: a supports b. strict-higher tiebreak so two same-tier items
            # (equal bottoms, gap < tol) don't each appear to rest on the other.
            return (lambda a, b: b.on_top_of(a) and b.bottom > a.bottom), True
        d = float(link)
        return (lambda a, b: _gap(a, b) <= d), False

    def _i(self, entity) -> int:
        for i, e in enumerate(self._ents):
            if e.id == entity.id:
                return i
        raise ValueError(f"{entity.id} is not a node of this graph")

    def _sub(self, idx):
        """Selection over node-indices idx (into self._ents)."""
        return self._sel._new([self._ents[i].i for i in idx])

    # ----------------------------------------------------------- connectivity --
    def neighbors(self, entity):
        """Selection of nodes graph-adjacent to `entity` (out-edges; for an
        undirected link that is simply its neighbours)."""
        return self._sub(self._adj[self._i(entity)])

    def edges(self):
        """The relation pairs as (Entity, Entity). Directed if the link is;
        each undirected edge appears once."""
        out, seen = [], set()
        for i, js in self._adj.items():
            for j in js:
                key = (i, j) if self._directed else (min(i, j), max(i, j))
                if key in seen:
                    continue
                seen.add(key)
                out.append((self._ents[i], self._ents[j]))
        return out

    def isolated(self):
        """Selection of degree-0 nodes (no edge in either direction)."""
        return self._sub([i for i in range(len(self._ents))
                          if not self._adj[i] and not self._radj[i]])

    def components(self):
        """Connected components as Selections, largest first. UNDIRECTED
        connectivity even for a directed link (edge direction is ignored)."""
        n = len(self._ents)
        seen = [False] * n
        comps = []
        for s in range(n):
            if seen[s]:
                continue
            stack, comp = [s], []
            seen[s] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in self._adj[u] | self._radj[u]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        return [self._sub(c) for c in comps]

    def closest_pair(self):
        """The two nearest nodes + their 2D centre distance, over ALL nodes
        (independent of the link). None if < 2 nodes. O(N^2) numpy pairwise."""
        idx = self._sel.idx
        if idx.size < 2:
            return None
        P = self._s._centers[idx, :2]
        d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        a, b = np.unravel_index(int(np.argmin(d)), d.shape)
        return (self._ents[a], self._ents[b], float(d[a, b]))

    # ------------------------------------------------------- directed closures --
    def _closure(self, entity, adj) -> list:
        """BFS transitive closure from `entity` over `adj`, excluding itself."""
        start = self._i(entity)
        seen, q = {start}, deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        seen.discard(start)
        return list(seen)

    def upstream(self, entity):
        """Selection of all nodes transitively BELOW `entity` (it rests on these);
        follows in-edges of a directed link. Empty for an undirected link."""
        return self._sub(self._closure(entity, self._radj))

    def downstream(self, entity):
        """Selection of all nodes transitively ABOVE `entity` (these rest on it),
        its blockers; follows out-edges of a directed link."""
        return self._sub(self._closure(entity, self._adj))

    def order(self, entity):
        """Removal order to free `entity`: its downstream set (blockers),
        topologically sorted dependents-first so nothing is removed while
        something still rests on it (top-most first). Excludes `entity` itself.

        Branching (several items on one base) is handled by the topo sort: a
        node is emitted only once everything resting on it (within the set) is
        gone, so independent sub-stacks interleave by depth."""
        sub = set(self._closure(entity, self._adj))
        out = []
        while sub:
            # peel nodes whose supported set (out-edges within sub) is empty
            free = [u for u in sub if not (self._adj[u] & sub)]
            if not free:                       # cycle guard (shouldn't happen)
                free = list(sub)
            free.sort(key=lambda u: self._ents[u].top, reverse=True)  # top-most first
            for u in free:
                out.append(u)
                sub.discard(u)
        return [self._ents[u] for u in out]

    def __repr__(self):
        kind = "directed" if self._directed else "undirected"
        ne = sum(len(js) for js in self._adj.values())
        ne = ne if self._directed else ne // 2
        return f"<Graph {kind} nodes={len(self._ents)} edges={ne}>"
