"""Finite checks for the four-dimensional unfolding construction. Python 3.9+.
Exact arithmetic only. Run with python check4.py. No third party dependencies.
Indices for the four vertices and opposite faces are 0,1,2,3.
A child at index i replaces vertex i by the inserted point.
"""
from itertools import combinations, permutations, product
from fractions import Fraction as Q
from functools import lru_cache

I = range(4)
ROOT = ((-1, 3, 3), (-4, 1, -1), (-3, -4, 4), (8, 0, -6))
# Four two-digit edges per last star, in child order.
TABLE = """
00  12 02 01 12
01  12 02 01 12
02  12 02 01 12
030 13 01 01 01
031 12 02 01 02
032 12 01 01 01
033 13 01 01 01
10  12 02 01 02
11  12 02 01 02
12  02 02 01 02
130 12 02 01 12
131 01 03 01 01
132 01 02 01 01
133 01 03 01 01
20  12 01 01 01
21  01 02 01 01
22  12 02 01 01
230 12 12 01 12
231 02 02 01 02
232 01 01 03 02
233 01 01 03 02
30  12 01 03 02
31  01 02 13 12
32  01 01 03 02
33  12 02 01 02
"""
MARKS = {s: tuple(tuple(map(int, x)) for x in t)
         for s, *t in (row.split() for row in TABLE.strip().splitlines())}
EDGES = tuple(combinations(I, 2))

def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))

def scale(c,a):
    return tuple(c*x for x in a)

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def cross(a,b):
    x,y,z = a
    u,v,w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)

def det(a,b,c):
    return dot(a,cross(b,c))

def avg(P,w):
    return tuple(Q(dot(row,w),sum(w)) for row in zip(*P))

def replace(P,i,x):
    return P[:i]+(x,)+P[i+1:]

@lru_cache(None)
def insert(s):
    if s in MARKS or s == '':
        weights = [1]*4
    elif s == '3':
        weights = [1,1,1,64]
    elif len(s) == 1:
        weights = [64,64,64,1]
    else:
        assert len(s)==2 and s[1]=='3' and s[0]!='3'
        weights = [1]*4
        weights[int(s[0])] = 100
    return avg(tet(s),weights)

@lru_cache(None)
def tet(s):
    if not s:
        return ROOT
    return replace(tet(s[:-1]),int(s[-1]),insert(s[:-1]))

def normal(P,i):
    """Outward normal at face i, with arbitrary positive scale."""
    a,b,c = (P[j] for j in I if j != i)
    n = cross(sub(b,a),sub(c,a))
    r = dot(n,sub(a,P[i]))
    assert r != 0
    return n if r>0 else scale(-1,n)

@lru_cache(None)
def slope(s,i):
    # Height 1 at inserted point and 0 on the old face i.
    P = tet(s)
    n = normal(P,i)
    ref = P[(i+1)%4]
    return scale(1/Q(dot(n,sub(insert(s),ref))),n)

@lru_cache(None)
def spin(s,path):
    # The angular velocity vector omitting a positive factor 1/2.
    # (b cross a) cross x = a (b dot x) - b (a dot x).
    assert path[0] == path[-1] and len(set(path[:-1]))==len(path)-1
    g = [slope(s,i) for i in path]
    vectors = [cross(b,a) for a,b in zip(g,g[1:])]
    u = tuple(map(sum,zip(*vectors)))
    assert any(u)
    return u

def velocity(s,path,y):
    return cross(spin(s,path),sub(y,insert(s)))

def cycles(i):
    for k in (2,3):
        for middle in permutations([j for j in I if j!=i],k):
            yield (i,)+middle+(i,)

def possible_labels(P,uv,vel):
    """All nonconstant face colours satisfying the five flux tests.
    Face j has the colour of the component carrying the face opposite P[j].
    vel is the first velocity of colour 1 relative to colour 0.
    """
    u,v = uv
    a,c = (i for i in I if i not in uv)
    assert dot(normal(P,a),normal(P,c)) < 0
    b = avg((P[u],P[v]),(1,1))
    # Sides in the limiting two-tetrahedron subdivision.
    # (colour just inside, colour beyond, ordered test vertices, normal)
    tests = []
    for i,j in [(u,v),(v,u)]:
        for k,l in [(a,c),(c,a)]:
            tests.append((j,k,(P[i],b,P[l]),normal(P,k)))
    # Across the common inner face, from the U-half (colour v) to the V-half.
    tests.append((v,u,(P[a],b,P[c]),normal(replace(P,v,b),u)))
    clauses = set()
    for i,j,triangle,n in tests:
        for x in triangle:
            d = dot(vel(x),n)
            if d>0:
                clauses.add((i,j))
            if d<0:
                clauses.add((j,i))
    return {s for s in product((0,1), repeat=4)
            if min(s)<max(s) and all(s[i]<=s[j] for i,j in clauses)}

def forest(labels):
    """labels[i][j] is the node at child i carrying its face j.
    Node numbers 2*i, 2*i+1. Return unique paths or None on a cycle."""
    adj = [[] for _ in range(8)]
    for i,j in EDGES:
        x,y = labels[i][j],labels[j][i]
        adj[x].append(y)
        adj[y].append(x)
    paths = {}
    for root in range(8):
        stack = [(root,)]
        while stack:
            route = stack.pop()
            x = route[-1]
            if (root,x) in paths:
                return None
            paths[root,x] = route
            for y in adj[x]:
                if len(route)==1 or y!=route[-2]:
                    stack.append(route+(y,))
    return paths

def patterns():
    states = []
    for bits in product([0,1],repeat=3):
        if any(bits):
            states.append((0,)+bits)
    for blocks in product(states,repeat=4):
        labels = [tuple(2*i+b for b in blocks[i]) for i in I]
        paths = forest(labels)
        if paths is None:
            continue
        sides = [int((0,node) in paths) for node in range(8)]
        if len({sides[labels[i][i]] for i in I})<2:
            continue
        pattern = []
        for i in I:
            k = 2*i
            if (k,k+1) in paths:
                route = tuple(x//2 for x in paths[k,k+1])
                assert route in set(cycles(i))
                pattern.append((route,blocks[i]))
            else:
                pattern.append((None,tuple(sides[x] for x in labels[i])))
        yield tuple(pattern)

def check_star(s,patterns):
    local = {}
    for i in I:
        p = tet(s+str(i))
        for route in cycles(i):
            local[i,route] = possible_labels(p,MARKS[s][i],
                                               lambda x: velocity(s,route,x))
    active = [row for row in patterns if all(
        not path or labels in local[i,path]
        for i,(path,labels) in enumerate(row))]
    count = 0
    for depth in range(len(s)):
        ancestor = s[:depth]
        for path in cycles(int(s[depth])):
            ext = [possible_labels(tet(s+str(i)),MARKS[s][i],
                                    lambda x: velocity(ancestor,path,x))
                   for i in I]
            for row in active:
                # The parent pieces can occur in either order along the return.
                for swap in (0,1):
                    if all(path0 or tuple(bit^swap for bit in colour) in ext[i]
                           for i,(path0,colour) in enumerate(row)):
                        raise ValueError((s,ancestor,path,swap,row))
            count += 1
    return len(active),count

def check_intersections():
    # Orient every Hamiltonian path away from end 3.
    # In a complementary pair precisely one path has 3 as an end.
    ratios = []
    for m,k,d in permutations((0,1,2)):
        path = (3,m,k,d)
        y = ROOT[m]
        # The closing step d -> 3 fixes y on the shared face.
        v = velocity('',path+(3,),y)
        for z in tet('3'):
            if z == y:
                continue
            a = sub(insert('3'),y)
            b = sub(z,y)
            tip = str(d)+'3' if z == insert('') else str(d)
            c = sub(y,insert(tip))
            D = det(a,b,c)
            assert D != 0
            for num in (det(v,b,c),det(a,v,c),det(a,b,v)):
                assert num*D > 0
                ratios.append(Q(num,D))
        print('Path',path,'has a crossing at vertex',m,'for all three choices')
    assert len(ratios) == 54
    assert min(ratios) == Q(1120,169461)
    print('Smallest crossing parameter:',min(ratios))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    assert set(MARKS)=={str(i)+str(j) for i,j in product(I,repeat=2)
                        if j!=3 or i==3} | {str(i)+'3'+str(j)
                        for i in range(3) for j in I}
    rows = tuple(patterns())
    print('Two-tree partitions with both trees reaching an outer face:',len(rows))
    assert len(rows) == 1300
    total=0
    for word in MARKS:
        n,r=check_star(word,rows)
        total+=r
        print('Star',word,'local survivors',n,'directed returns excluded',r)
    print('Total directed ancestor returns:',total)
    assert total == 744
    check_intersections()
    print('All checks passed.')
