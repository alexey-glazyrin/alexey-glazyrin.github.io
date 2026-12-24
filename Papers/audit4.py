"""Optional, separate check of Sections 9-11 using SymPy, Python 3.9+.

Run python3 audit4.py with assertions enabled. The data below contain the
word, the four marked edges as a single string, and the local survivor count.
Only the input data are shared with the standard-library check4.py.
"""

from functools import cache
from itertools import combinations, permutations, product

import sympy as sy

if not __debug__:
    raise RuntimeError("Enable assertions")

DATA = """
00   12020112  167
01   12020112  177
02   12020112  167
030  13010101  184
031  12020102  177
032  12010101  197
033  13010101  197
10   12020102  177
11   12020102  167
12   02020102  197
130  12020112  177
131  01030101  184
132  01020101  197
133  01030101  197
20   12010101  197
21   01020101  197
22   12020101  147
230  12120112  197
231  02020102  197
232  01010302  207
233  01010302  207
30   12010302  184
31   01021312  184
32   01010302  207
33   12020102  146
"""
marks = {}
counts = {}
for line in DATA.strip().splitlines():
    word, edges, count = line.split()
    marks[word] = [tuple(map(int, edges[i:i+2])) for i in range(0, 8, 2)]
    counts[word] = int(count)

V = range(4)
P = sy.Matrix([[-1, 3, 3], [-4, 1, -1], [-3, -4, 4], [8, 0, -6]]).T


@cache
def base(s):
    if not s:
        return P
    result = base(s[:-1]).copy()
    result[:, int(s[-1])] = center(s[:-1])
    return result


@cache
def center(s):
    wt = sy.ones(4, 1)
    if s == '3':
        wt[3] = 64
    if s in ('0', '1', '2'):
        wt[3] = sy.Rational(1, 64)
    if s in ('03', '13', '23'):
        wt[int(s[0])] = 100
    return base(s)*wt/sum(wt)


@cache
def gradients(s):
    """Row j is the gradient of barycentric coordinate j."""
    return base(s).col_join(sy.ones(1, 4)).inv()[:, :3]


@cache
def strain(s, i):
    g = gradients(s+str(i))[i, :]
    return g.T*g


@cache
def march(s, route):
    """Twice the linear derivative, relative to the starting cell.

    Subtracting the same initial matrix is legitimate also on an open
    route when the resulting map is evaluated on the closing face.
    """
    F = strain(s, route[0])
    for i, j in zip(route, route[1:]):
        # Continuity requires F_next - F = a n^T at a hinge of normal n.
        # Solve a n^T + n a^T = 2 diff by multiplying on the right by n.
        diff = strain(s, j)-strain(s, i)
        normal = gradients(s+str(i))[j, :].T
        length2 = normal.dot(normal)
        delta = diff*normal
        a = 2*delta/length2-normal*(normal.dot(delta)/length2**2)
        F = F+a*normal.T
        assert F+F.T == 2*strain(s, j)
    return F-strain(s, route[0])


@cache
def tests(s, i, r, route):
    M = march(r, route)
    T = s+str(i)
    a, b = marks[s][i]
    g = gradients(T)
    W = M*(base(T)-center(r)*sy.ones(1, 4))
    x, y = sorted(set(V)-{a, b})
    assert g[x, :].dot(g[y, :]) < 0
    rules = set()

    def constraint(origin, target, row, indices):
        # The value at the midpoint is tested after multiplying it by 2.
        signs = [row[u] for u in indices]+[row[a]+row[b]]
        if min(signs) < 0:
            rules.add((target, origin))
        if max(signs) > 0:
            rules.add((origin, target))

    # Inner section: barycentric coordinate b minus coordinate a is zero.
    constraint(b, a, (g[b, :]-g[a, :])*W, [x, y])
    for apex, opposite in [(a, b), (b, a)]:
        for boundary, other in [(x, y), (y, x)]:
            constraint(opposite, boundary, -g[boundary, :]*W, [apex, other])
    return rules


def good(s, i, r, route, lab):
    return all(lab[p] <= lab[q] for p, q in tests(s, i, r, route))


def patterns():
    for masks in product(range(1, 8), repeat=4):
        # Here face 3 always receives label 0.
        def vertex(i, j):
            return (i, (masks[i] >> j) & 1)

        nodes = set(product(V, range(2)))
        pairs = [(vertex(i, j), vertex(j, i)) for i, j in combinations(V, 2)]

        def reach(a):
            seen = {a: [a]}
            for _ in range(8):
                for x, y in pairs:
                    if x in seen and y not in seen:
                        seen[y] = seen[x]+[y]
                    if y in seen and x not in seen:
                        seen[x] = seen[y]+[x]
            return seen

        # Eight nodes and six edges give a forest iff there are two components.
        A = set(reach((3, 0)))
        if not nodes-A or set(reach(next(iter(nodes-A)))) != nodes-A:
            continue
        if all(vertex(i, i) in A for i in V):
            continue
        inner, outer = {}, {}
        for i in V:
            paths = reach((i, 0))
            if (i, 1) in paths:
                route = tuple(a for a, b in paths[(i, 1)])
                inner[i] = (route, tuple(vertex(i, j)[1] for j in V))
            else:
                outer[i] = tuple(int(vertex(i, j) in A) for j in V)
        yield inner, outer


def orientations(s, d):
    # Reversal already includes the other labeling of the parent trees.
    i = int(s[d])
    for a, b, c in permutations(set(V)-{i}):
        yield i, a, b, i
        yield i, a, b, c, i


def audit():
    rows = list(patterns())
    assert len(rows) == 1300
    assert len(marks) == 25
    total = 0
    for s in marks:
        feasible = [outside for inside, outside in rows
                    if all(good(s, i, s, path, lab)
                           for i, (path, lab) in inside.items())]
        assert len(feasible) == counts[s]
        print('Star', s, 'local survivors', len(feasible))
        for d in range(len(s)):
            for route in orientations(s, d):
                total += 1
                for outside in feasible:
                    assert any(not good(s, i, s[:d], route, lab)
                               for i, lab in outside.items())
    assert total == 744
    print('Excluded returns:', total)

    parameters = []
    for m, k, d in permutations(range(3)):
        y = P[:, m]
        v = march('', (3, m, k, d))*y
        for z in [P[:, k], P[:, d], sy.zeros(3, 1)]:
            tip = str(d)+'3' if z == sy.zeros(3, 1) else str(d)
            A = sy.Matrix.hstack(center('3')-y, z-y, y-center(tip))
            parameters.extend(A.inv()*v)
    assert len(parameters) == 54
    assert min(parameters) == sy.Rational(1120, 169461)
    print('Smallest crossing parameter:', min(parameters))
    print('All audit checks passed.')


if __name__ == '__main__':
    audit()
