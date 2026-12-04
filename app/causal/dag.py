"""Causal graphs: what can and cannot be learned from observational data, decided BEFORE any estimator is run.

A DAG is a set of claims: "A directly affects B". From those claims alone, graph theory answers whether an effect is
identifiable and which variables to adjust for:

  d-separation           when does conditioning on Z make X and Y independent? (chains and forks transmit association until you
                         condition on the middle; colliders block it until you condition on the collider or its descendants)
  backdoor criterion     Z is a valid adjustment set for T -> Y if it contains no descendant of T and blocks every path
                         that enters T through an arrow
  adjustment_sets        every minimal valid Z built from OBSERVED variables; none means "backdoor adjustment cannot
                         identify this effect", which is the answer a hidden confounder gives

d-separation is decided by the moralised-ancestral-graph test (Lauritzen et al.); paths are listed explicitly for teaching, and
the two are cross-checked in the tests. The graph encodes assumptions; it cannot be tested against data, only criticised.
"""
import itertools
from collections import deque


class CycleError(ValueError):
    pass


class DAG:
    def __init__(self, edges, latent=()):
        self.edges = [(str(a), str(b)) for a, b in edges]
        if any(a == b for a, b in self.edges):
            raise CycleError("a variable cannot cause itself")
        self.nodes = sorted({n for e in self.edges for n in e} | set(map(str, latent)))
        self.latent = set(map(str, latent))
        self._parents = {n: set() for n in self.nodes}
        self._children = {n: set() for n in self.nodes}
        for a, b in self.edges:
            self._parents[b].add(a)
            self._children[a].add(b)
        self._check_acyclic()

    # ---------------------------------------------------------------- structure
    def _check_acyclic(self):
        indeg = {n: len(self._parents[n]) for n in self.nodes}
        queue, seen = deque(n for n, d in indeg.items() if d == 0), 0
        while queue:
            n = queue.popleft()
            seen += 1
            for c in self._children[n]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    queue.append(c)
        if seen != len(self.nodes):
            raise CycleError("the graph has a cycle, so it is not a DAG")

    def _need(self, *names):
        for n in names:
            if n not in self._parents:
                raise KeyError(f"unknown variable {n!r}")

    def parents(self, n):
        self._need(n)
        return set(self._parents[n])

    def children(self, n):
        self._need(n)
        return set(self._children[n])

    def ancestors(self, n, inclusive=False):
        self._need(n)
        out, stack = set(), list(self._parents[n])
        while stack:
            m = stack.pop()
            if m not in out:
                out.add(m)
                stack.extend(self._parents[m])
        return out | ({n} if inclusive else set())

    def descendants(self, n, inclusive=False):
        self._need(n)
        out, stack = set(), list(self._children[n])
        while stack:
            m = stack.pop()
            if m not in out:
                out.add(m)
                stack.extend(self._children[m])
        return out | ({n} if inclusive else set())

    def topological_order(self):
        indeg = {n: len(self._parents[n]) for n in self.nodes}
        queue, out = deque(sorted(n for n, d in indeg.items() if d == 0)), []
        while queue:
            n = queue.popleft()
            out.append(n)
            for c in sorted(self._children[n]):
                indeg[c] -= 1
                if indeg[c] == 0:
                    queue.append(c)
        return out

    def without_edges_out_of(self, t):
        return DAG([(a, b) for a, b in self.edges if a != t], latent=self.latent | set(self.nodes))

    # ------------------------------------------------------------------- d-separation
    def d_separated(self, xs, ys, zs=()):
        """True if every X is independent of every Y given Z in every distribution this graph can generate."""
        xs, ys, zs = set(xs), set(ys), set(zs)
        self._need(*(xs | ys | zs))
        if xs & ys:
            return False
        if (xs | ys) & zs:
            raise ValueError("X, Y and Z must be disjoint")
        keep = set()
        for n in xs | ys | zs:
            keep |= self.ancestors(n, inclusive=True)
        adj = {n: set() for n in keep}
        for a, b in self.edges:
            if a in keep and b in keep:
                adj[a].add(b)
                adj[b].add(a)
        for n in keep:                                                         # moralise: marry the parents of every node
            ps = [p for p in self._parents[n] if p in keep]
            for p, q in itertools.combinations(ps, 2):
                adj[p].add(q)
                adj[q].add(p)
        for z in zs:                                                           # condition: delete Z
            for m in adj.pop(z, set()):
                adj[m].discard(z)
        seen, stack = set(), [x for x in xs if x in adj]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(adj[n] - seen)
        return not (seen & ys)

    # ------------------------------------------------------------------------ paths
    def paths(self, a, b):
        """Every simple path between a and b ignoring direction, as lists of (node, arrow_into_next) steps."""
        self._need(a, b)
        out = []

        def walk(node, visited, steps):
            if node == b:
                out.append(list(steps))
                return
            for c in sorted(self._children[node]):
                if c not in visited:
                    walk(c, visited | {c}, steps + [(node, "->", c)])
            for p in sorted(self._parents[node]):
                if p not in visited:
                    walk(p, visited | {p}, steps + [(node, "<-", p)])
        walk(a, {a}, [])
        return out

    def path_is_open(self, path, zs=()):
        """A path is open given Z if no non-collider on it is in Z and every collider (or a descendant of it) is in Z."""
        zs = set(zs)
        for i in range(1, len(path)):
            prev, nxt = path[i - 1], path[i]
            node = prev[2]
            into_from_prev = prev[1] == "->"                                  # arrow points INTO node from the previous step
            into_from_next = nxt[1] == "<-"                                   # arrow points INTO node from the following node
            if into_from_prev and into_from_next:                              # collider
                if not ((self.descendants(node, inclusive=True)) & zs):
                    return False
            elif node in zs:
                return False
        return True

    def backdoor_paths(self, t, y):
        """Paths from t to y whose first arrow points INTO t: the non-causal routes association can travel."""
        return [p for p in self.paths(t, y) if p and p[0][1] == "<-"]

    def directed_paths(self, t, y):
        return [p for p in self.paths(t, y) if all(s[1] == "->" for s in p)]

    def mediators(self, t, y):
        return (self.descendants(t) & self.ancestors(y)) - {y}

    def colliders(self):
        return {n for n in self.nodes if len(self._parents[n]) >= 2}

    # --------------------------------------------------------------------- adjustment
    def satisfies_backdoor(self, t, y, zs):
        zs = set(zs)
        self._need(t, y, *zs)
        if zs & {t, y} or zs & self.latent:
            return False
        if zs & self.descendants(t):
            return False                                                       # never adjust for a consequence of the treatment
        return self.without_edges_out_of(t).d_separated({t}, {y}, zs)

    def adjustment_sets(self, t, y, max_size=None):
        """Every MINIMAL valid adjustment set made only of observed variables. [] means the effect is not identifiable by
        backdoor adjustment (a hidden confounder is the usual reason); [set()] means no adjustment is needed."""
        cand = sorted(n for n in self.nodes if n not in self.latent and n not in (t, y) and n not in self.descendants(t))
        found = []
        for r in range(0, (max_size if max_size is not None else len(cand)) + 1):
            for combo in itertools.combinations(cand, r):
                s = set(combo)
                if any(f <= s for f in found):
                    continue
                if self.satisfies_backdoor(t, y, s):
                    found.append(s)
        return found

    def explain(self, t, y, zs=()):
        """A plain-language account of why a variable set does or does not work, for the page."""
        zs = set(zs)
        out = {"treatment": t, "outcome": y, "adjusting_for": sorted(zs), "causal_paths": [_fmt(p) for p in self.directed_paths(t, y)],
               "mediators": sorted(self.mediators(t, y)), "backdoor": []}
        for p in self.backdoor_paths(t, y):
            out["backdoor"].append({"path": _fmt(p), "open": self.path_is_open(p, zs)})
        out["valid"] = self.satisfies_backdoor(t, y, zs)
        out["problems"] = []
        bad = zs & self.descendants(t)
        if bad:
            out["problems"].append(f"{sorted(bad)} are consequences of {t}; adjusting for them blocks or distorts the effect you want")
        if zs & self.latent:
            out["problems"].append("a latent (unobserved) variable cannot be adjusted for")
        for b in out["backdoor"]:
            if b["open"]:
                out["problems"].append(f"backdoor path still open: {b['path']}")
        return out

    # ------------------------------------------------------------------------- drawing
    def layers(self):
        depth = {}
        for n in self.topological_order():
            depth[n] = 1 + max((depth[p] for p in self._parents[n]), default=-1)
        out = {}
        for n, d in depth.items():
            out.setdefault(d, []).append(n)
        return [sorted(out[d]) for d in sorted(out)]

    def to_svg(self, highlight=(), width=900, row_h=86):
        """A self-contained SVG (no scripts): latent variables dashed, highlighted nodes bold. Safe to embed: all text is escaped."""
        from html import escape
        layers = self.layers()
        pos, bw = {}, {}
        for i, layer in enumerate(layers):
            for j, n in enumerate(layer):
                pos[n] = (width * (j + 1) / (len(layer) + 1), 40 + i * row_h)
                bw[n] = min(124.0, width / (len(layer) + 1) - 8)
        h = 40 + len(layers) * row_h
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {h}" role="img" aria-label="causal graph">',
                 '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>']
        for a, b in self.edges:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            parts.append(f'<line x1="{x1:.0f}" y1="{y1 + 14:.0f}" x2="{x2:.0f}" y2="{y2 - 14:.0f}" stroke="#555" stroke-width="1.3" marker-end="url(#arr)" opacity="0.75"/>')
        for n, (x, y) in pos.items():
            dash = ' stroke-dasharray="4 3"' if n in self.latent else ""
            bold = 2.6 if n in highlight else 1.2
            fill = "#fff7e0" if n in self.latent else ("#e6f2ea" if n in highlight else "#f3f6fa")
            parts.append(f'<rect x="{x - bw[n] / 2:.0f}" y="{y - 14:.0f}" width="{bw[n]:.0f}" height="28" rx="6" fill="{fill}" stroke="#2c3e50" stroke-width="{bold}"{dash}/>'
                         f'<text x="{x:.0f}" y="{y + 4:.0f}" font-size="11" text-anchor="middle" fill="#1b2631">{escape(n)}</text>')
        parts.append("</svg>")
        return "".join(parts)


def _fmt(path):
    s = path[0][0]
    for a, arrow, b in path:
        s += f" {arrow} {b}"
    return s


def carbonx_dag(hidden_confounder=False, trend_confounder=False):
    """The causal story the simulator tells, as a graph. `T` = adopts renewable electricity, `Y` = emissions intensity afterwards.
    modernity/mgmt/size/base_util drive BOTH adoption and intensity (observed confounders). With hidden_confounder, an unobserved
    operator-skill variable U does too: backdoor adjustment then has no valid observed set. `trend_confounder` adds a time-varying
    driver (plants already improving), which breaks difference-in-differences."""
    edges = [("modernity", "T"), ("mgmt", "T"), ("size", "T"), ("base_util", "T"),
             ("modernity", "Y"), ("mgmt", "Y"), ("size", "Y"), ("base_util", "Y"),
             ("T", "Y"), ("production", "Y"), ("temperature", "Y"), ("grid", "Y"), ("sector", "Y"), ("sector", "production"),
             ("T", "scope2_share"), ("scope2_share", "Y")]
    latent = []
    if hidden_confounder:
        edges += [("U_skill", "T"), ("U_skill", "Y")]
        latent.append("U_skill")
    if trend_confounder:
        edges += [("improving", "T"), ("improving", "Y")]
        latent.append("improving")
    return DAG(edges, latent=latent)
