"""STL-RT-RRT* (Linard et al., IROS 2023, Algorithm 1), on the expansion and rewiring of RT-RRT* (Naderi et al., 2015).
Not in the paper: the moving obstacles are known functions of time here, so the whole tree checks them where they will be at each edge's
arrival time; the paper only knows their current positions and blocks the nodes there.
A specification is a conjunction of (kind, a, b, pred): kind "F" (eventually) or "G" (always), interval [a, b] in seconds, pred(x, y, t)
the predicate's robustness. A robustness value of None is the paper's star: no value for that interval.
The time along the tree is t_now + arc length / v_nom: the paper's time is the tree depth, which assumes edges of v * dt, and the integral of
J_phi is taken in steps of dt, its scale against J_d in the paper. The paper gives no values for k_max and r_s of Naderi et al.: k_max = 12
(the neighbours of a uniform tree of 2000 nodes over the reach-avoid workspace), r_s = expand_dis / 2."""
import math
import random
import time
from collections import deque

INF = float("inf")


class Node:
    __slots__ = ("x", "y", "parent", "children", "d", "t", "rho", "bar", "jphi", "inf")

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.parent, self.children = None, []
        self.d, self.t, self.jphi, self.bar = 0.0, 0.0, 0.0, 0.0
        self.rho = None
        self.inf = False

    def J(self):
        return INF if self.inf else self.d + self.jphi


class STLRTRRT:
    def __init__(self, start, spec, clearance, sample, dyn_at, v_nom, expand_dis, path_resolution, goal_sample_rate, robot_radius=0.2, max_nodes=2000,
                 budget=0.1, step=0.1, beta=2.0, k_max=12, grid=1.0):
        self.spec, self.clearance, self.sample, self.dyn_at = spec, clearance, sample, dyn_at
        self.v, self.r, self.res, self.alpha, self.beta = v_nom, expand_dis, path_resolution, goal_sample_rate, beta
        self.robot_radius, self.max_nodes, self.budget, self.step, self.k_max, self.g = robot_radius, max_nodes, budget, step, k_max, grid
        self.close = 0.05 + v_nom * step
        self.root = Node(*start)
        self.nodes, self.cells = [], {}
        self._index(self.root)
        self.check_dyn = False     # the offline tree ignores the moving obstacles
        self.Qr, self.Qs, self.seen = deque(), deque(), set()
        self.mon = [None] * len(spec)
        self.path, self.reached_end, self.to_goal, self.c_best = [self.root], False, False, INF
        self.n_rewire = self.n_success = 0
        self.t_update = 0.0

    # ---------------- geometry ----------------
    def _index(self, n):
        self.nodes.append(n)
        self.cells.setdefault((math.floor(n.x / self.g), math.floor(n.y / self.g)), []).append(n)

    def near(self, x, y, r):
        k, cx, cy, out = math.ceil(r / self.g), math.floor(x / self.g), math.floor(y / self.g), []
        for i in range(cx - k, cx + k + 1):
            for j in range(cy - k, cy + k + 1):
                for n in self.cells.get((i, j), ()):
                    if (n.x - x) ** 2 + (n.y - y) ** 2 <= r * r:
                        out.append(n)
        return out

    def free(self, ax, ay, bx, by, ta):
        """an edge entered at time ta: X_free at path_resolution (static obstacles and workspace, robot radius included), then the moving obstacles"""
        n = max(1, math.ceil(math.hypot(bx - ax, by - ay) / self.res))
        for i in range(1, n + 1):
            if self.clearance(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) <= 0.0:
                return False
        return self._dyn_clear(ax, ay, ta, bx, by, ta + math.hypot(bx - ax, by - ay) / self.v)

    def _dyn_clear(self, ax, ay, ta, bx, by, tb):
        """the moving obstacles where they will be while the robot is on the edge: the closest approach of the two, each moving
        linearly along the edge's time"""
        if not self.check_dyn or ta == INF:
            return True
        for (x0, y0, r), (x1, y1, _) in zip(self.dyn_at(ta), self.dyn_at(tb)):
            dx, dy, ux, uy = ax - x0, ay - y0, bx - ax - x1 + x0, by - ay - y1 + y0
            s = max(0.0, min(1.0, -(dx * ux + dy * uy) / max(ux * ux + uy * uy, 1e-12)))
            if (dx + s * ux) ** 2 + (dy + s * uy) ** 2 <= (r + self.robot_radius) ** 2:
                return False
        return True

    # ---------------- cost J = J_d + J_phi (equations 2-5) ----------------
    def _eval(self, x, y, t, prev):
        """the recursive robustness of each temporal operator at a node, from its parent's values"""
        out = []
        for (kind, a, b, pred), p in zip(self.spec, prev):
            if t < a or t > b:
                out.append(None)
            else:
                v = pred(x, y, t)
                out.append(v if p is None else (max(v, p) if kind == "F" else min(v, p)))
        return out

    @staticmethod
    def _bar(rho):
        """rho-bar-bar of the conjunction: 0 if all are star, else min(rho, 0)"""
        m = 0.0
        for v in rho:
            if v is not None and v < m:
                m = v
        return m

    def _candidate(self, p, x, y):
        """J of (x, y) with parent p"""
        if p.inf:
            return INF
        e = math.hypot(x - p.x, y - p.y)
        t = p.t + e / self.v
        return p.d + e + p.jphi - 0.5 * (p.bar + self._bar(self._eval(x, y, t, p.rho))) * (t - p.t) / self.step

    def _propagate(self, top):
        """recompute J of a subtree; top's own values are computed from its parent unless it is the root"""
        stack = [top]
        while stack:
            n = stack.pop()
            p = n.parent
            if p is not None:
                e = math.hypot(n.x - p.x, n.y - p.y)
                n.d, n.t = p.d + e, p.t + e / self.v
                n.rho = self._eval(n.x, n.y, n.t, p.rho)
                n.bar = self._bar(n.rho)
                n.jphi = p.jphi - 0.5 * (p.bar + n.bar) * (n.t - p.t) / self.step
                was, n.inf = n.inf, p.inf or not self._dyn_clear(p.x, p.y, p.t, n.x, n.y, n.t)
                if was and not n.inf:
                    self.Qr.appendleft(n)
            stack.extend(n.children)

    def _set_parent(self, x, p):
        if x.parent is not None:
            x.parent.children.remove(x)
        x.parent = p
        p.children.append(x)
        self._propagate(x)

    # ---------------- Algorithm 1, lines 3-6 ----------------
    def _reroot(self, n):
        old = self.root
        old.children.remove(n)
        n.parent, n.children = None, n.children + [old]
        old.parent = n
        self.root = n
        self.Qs.clear()
        self.seen.clear()

    def _update_costs(self, px, py, t):
        """the prefix of every trajectory is the robot's completed one (mon), then the root"""
        self.mon = self._eval(px, py, t, self.mon)
        r = self.root
        r.t = t + math.hypot(px - r.x, py - r.y) / self.v
        r.rho = self._eval(r.x, r.y, r.t, self.mon)
        r.bar = self._bar(r.rho)
        r.d, r.jphi = 0.0, 0.0
        r.inf = not self._dyn_clear(px, py, t, r.x, r.y, r.t)
        self._propagate(r)

    # ---------------- Algorithm 1, lines 7-8 ----------------
    def _draw(self, gx, gy):
        """Naderi et al.: on the line between the goal and the closest node, uniform, or in the ellipse containing the path from x0 to the goal"""
        u = random.random()
        if u > 1.0 - self.alpha:
            c = min(self.nodes, key=lambda n: (n.x - gx) ** 2 + (n.y - gy) ** 2)
            s = random.random()
            return c.x + s * (gx - c.x), c.y + s * (gy - c.y)
        x0 = self.root
        c_min = math.hypot(gx - x0.x, gy - x0.y)
        if u <= (1.0 - self.alpha) / self.beta or self.c_best == INF or c_min < 1e-6:
            return self.sample()
        c = max(self.c_best, c_min + 1e-6)
        a, b = c / 2, math.sqrt(c * c - c_min * c_min) / 2
        rad, th = math.sqrt(random.random()), random.uniform(-math.pi, math.pi)
        ex, ey = a * rad * math.cos(th), b * rad * math.sin(th)
        cs, sn = (gx - x0.x) / c_min, (gy - x0.y) / c_min
        return (x0.x + gx) / 2 + cs * ex - sn * ey, (x0.y + gy) / 2 + sn * ex + cs * ey

    def _expand(self, gx, gy):
        """adds a node if the sample allows it; returns False where the tree is already dense"""
        x, y = self._draw(gx, gy)
        c = min(self.nodes, key=lambda n: (n.x - x) ** 2 + (n.y - y) ** 2)
        d = math.hypot(x - c.x, y - c.y)
        if d < 1e-9:
            return True
        if d > self.r:
            x, y = c.x + (x - c.x) * self.r / d, c.y + (y - c.y) * self.r / d
        if not self.free(c.x, c.y, x, y, c.t):
            return True
        near = self.near(x, y, self.r)
        if len(near) < self.k_max or d > self.r / 2:
            best, cost = c, self._candidate(c, x, y)
            for n in near:
                k = self._candidate(n, x, y)
                if k < cost and self.free(n.x, n.y, x, y, n.t):
                    best, cost = n, k
            new = Node(x, y)
            new.parent = best
            best.children.append(new)
            self._index(new)
            self._propagate(new)
            self.Qr.appendleft(new)
            return True
        self.Qr.appendleft(c)
        return False

    def _rewire_around(self, s, push):
        """s as a better parent of its neighbours; push receives every neighbour that is to be visited later"""
        if s.inf:
            return
        for n in self.near(s.x, s.y, self.r):
            if n is s or n is self.root:
                continue
            self.n_rewire += 1
            if self._candidate(s, n.x, n.y) < n.J() - 1e-9 and self.free(s.x, s.y, n.x, n.y, s.t):
                self._set_parent(n, s)
                self.n_success += 1
                push(n, True)
            else:
                push(n, False)

    def _rewire_random(self, deadline):
        while self.Qr and time.perf_counter() < deadline:
            self._rewire_around(self.Qr.popleft(), lambda n, changed: self.Qr.append(n) if changed else None)

    def _rewire_from_root(self, deadline):
        def push(n, changed):
            if n not in self.seen:
                self.seen.add(n)
                self.Qs.append(n)
        while time.perf_counter() < deadline:
            if not self.Qs:
                self.seen = {self.root}
                self.Qs.append(self.root)
            self._rewire_around(self.Qs.popleft(), push)

    # ---------------- Algorithm 1, line 9 ----------------
    def _plan(self, gx, gy):
        """the root to the goal through its best free neighbour; else to the closest node to the goal that is not blocked; None if the root is blocked"""
        if self.root.inf:
            return None, False
        best, cost = None, INF
        if self.clearance(gx, gy) > 0.0:
            for n in self.near(gx, gy, self.r):
                k = self._candidate(n, gx, gy)
                if k < cost and self.free(n.x, n.y, gx, gy, n.t):
                    best, cost = n, k
        reached = best is not None
        if not reached:
            best = min((n for n in self.nodes if not n.inf), key=lambda n: (n.x - gx) ** 2 + (n.y - gy) ** 2)
        path = [best]
        while path[-1].parent is not None:
            path.append(path[-1].parent)
        path.reverse()
        self.c_best = best.d + math.hypot(gx - best.x, gy - best.y) if reached else INF
        return path, reached

    # ---------------- offline tree and the fixed-time loop ----------------
    def warm_start(self, goals, n_nodes):
        """a tree grown offline over X_free (Sect. IV-B), with the goal bias on each goal in turn"""
        t = 0.0
        r = self.root
        r.t, r.rho = t, self._eval(r.x, r.y, t, self.mon)
        r.bar = self._bar(r.rho)
        for i in range(20 * n_nodes):      # the density rule of _expand may stop the tree below n_nodes on a small workspace
            if len(self.nodes) >= n_nodes:
                break
            self._expand(*goals[i % len(goals)])
        self.Qr.clear()
        self.check_dyn = len(self.dyn_at(0.0)) > 0

    def iterate(self, px, py, t, gx, gy):
        """one iteration of Algorithm 1; returns the waypoint for the robot (the tree root, then the goal), or None to stop"""
        t0 = time.perf_counter()
        if self.to_goal and math.hypot(px - self.root.x, py - self.root.y) > self.close:
            self.reroot_to_robot(px, py)
        self._update_costs(px, py, t)
        if self.root.inf and math.hypot(px - self.root.x, py - self.root.y) > self.close:      # the way to the root is blocked: the root moves to the robot, which stops only if it is blocked itself
            self.reroot_to_robot(px, py)
            self._update_costs(px, py, t)
        self.t_update = time.perf_counter() - t0
        while len(self.nodes) < self.max_nodes and time.perf_counter() - t0 < 0.5 * self.budget and self._expand(gx, gy):
            pass
        self._rewire_random(t0 + 0.5 * self.budget)
        self._rewire_from_root(t0 + 0.9 * self.budget)
        self.path, self.reached_end = self._plan(gx, gy)
        if self.path is None:
            self.path = [self.root]
            return None
        at_root = math.hypot(px - self.root.x, py - self.root.y) <= self.close
        while at_root and len(self.path) > 1:     # line 4 of the next iteration, here so that the waypoint does not lag behind the robot
            self._reroot(self.path[1])
            self.path = self.path[1:]
            at_root = math.hypot(px - self.root.x, py - self.root.y) <= self.close
        self.to_goal = len(self.path) == 1 and self.reached_end and (at_root or self.to_goal)
        return (gx, gy) if self.to_goal else (self.root.x, self.root.y)

    def reroot_to_robot(self, px, py):
        """line 4 when the robot is off the tree: on the last edge to the goal, and when a new goal is set after it"""
        self.to_goal = False
        if self.free(self.root.x, self.root.y, px, py, INF):
            n = Node(px, py)
            n.parent = self.root
            self.root.children.append(n)
            self._index(n)
            self._reroot(n)
            self.path = [n]
