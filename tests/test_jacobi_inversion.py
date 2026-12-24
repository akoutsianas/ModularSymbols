"""
Tests for the Jacobi inversion on modular curves.

The charts must agree with the Abel-Jacobi map, and their points must be on the model. The
inversion of the image of a random divisor must give back its points. The effective divisors in
the classes of known divisors must be the expected ones: they have points with multiplicities,
cusps, elliptic points of orders two and three, and points of degrees two and three. The image of
each result must be the image of the class, also with another base divisor. The division points
must be the expected ones, and special divisors, points that are not images of divisors over Q and
wrong arguments must raise errors.
"""

from functools import cache
from random import Random

import pytest
from sage.all import QQ, ComplexField, Gamma0, Infinity, NumberField, PolynomialRing, vector

from modsym_gl2.all import Gamma_sp_plus, GammaG
from modsym_gl2.jacobi_inversion import _invert, _is_special, _recognize

SP11, X37, X43 = Gamma_sp_plus(11), GammaG(Gamma0(37)), GammaG(Gamma0(43))
D10 = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])


@cache
def abel_jacobi(G):
    return G.abel_jacobi_map(100)


@cache
def generators(G):
    "Return the divisors E of infinite order and T of finite order."
    (_, T), = G.mordell_weil_torsion()
    free = G.mordell_weil_subgroup()
    return (free[0] if free else None), T


def point(G, coordinates, polynomial=None):
    "Return a closed point; the coordinates are a function of a root of the polynomial."
    if polynomial is None:
        return G._mordell_weil()._closed_point(coordinates)
    K = NumberField(PolynomialRing(QQ, 'x')(polynomial), 'a')
    return G._mordell_weil()._closed_point(coordinates(K.gen()))


def heegner(G, D):
    P, = G.heegner_points(D)
    return P


def is_principal(G, D):
    "Return whether the image of a divisor of degree zero is in the lattice."
    x, = abel_jacobi(G)._coordinates([D])
    return max(abs(a) for a in x) < 1e-25


# the group, a function of the divisors E and T, and the expected divisor as a list of pairs of a
# multiplicity and a closed point
CASES = {
    'sp+(11) T': (SP11, lambda E, T: T, lambda: [(1, point(SP11, [0, -1, 1])), (1, point(SP11, [1, -1, 0]))]),
    'sp+(11) 2T': (SP11, lambda E, T: 2*T, lambda: [(2, point(SP11, [0, -1, 1]))]),
    'sp+(11) 3T': (SP11, lambda E, T: 3*T, lambda: [(1, point(SP11, [0, 0, 1])), (1, point(SP11, [1, -3, 1]))]),
    'sp+(11) E': (SP11, lambda E, T: E, lambda: [(1, point(SP11, [1, -3, 1])), (1, point(SP11, [1, -1, 0]))]),
    'X0(43) E': (X43, lambda E, T: E, lambda: [(1, point(X43, [-3/2, 1, 1])), (2, point(X43, [0, 1, 0]))]),
    'X0(43) 2E': (X43, lambda E, T: 2*E, lambda: [(2, point(X43, [-3/2, 1, 1])), (1, point(X43, [0, 1, 0]))]),
    'X0(43) T': (X43, lambda E, T: T, lambda: [(1, point(X43, [-3/2, 1, 1])),
                                                (1, point(X43, lambda a: [1, a/2 - 1, 1], 'x^2 - x + 18'))]),
    'X0(43) E + T': (X43, lambda E, T: E + T,
                     lambda: [(1, point(X43, lambda a: [-a**2/172 + 11*a/172 - QQ(19)/86,
                                                        3*a**2/215 + 2*a/43 - QQ(3)/43, 1],
                                        'x^3 - x^2 + 100*x + 380'))]),
    'X0(37) -4': (X37, lambda E, T: [(1, heegner(X37, -4)), (-2, Infinity)], lambda: [(1, heegner(X37, -4))]),
    'X0(37) -3': (X37, lambda E, T: [(1, heegner(X37, -3)), (-2, Infinity)], lambda: [(1, heegner(X37, -3))]),
}


@cache
def result(name):
    G, divisor, _ = CASES[name]
    return abel_jacobi(G).effective_divisor(divisor(*generators(G)))


@pytest.mark.parametrize("name", CASES)
def test_effective_divisor(name):
    "The effective divisor in the class of a divisor plus g*infinity is the expected one."
    expected = dict((P, m) for m, P in CASES[name][2]())
    assert dict((P, m) for m, P in result(name)) == expected


@pytest.mark.parametrize("name", CASES)
def test_image(name):
    "The image of the result minus g*infinity is the image of the divisor."
    G, divisor, _ = CASES[name]
    D = divisor(*generators(G))
    terms = list(D) if not isinstance(D, list) else D
    g = abel_jacobi(G)._genus
    assert is_principal(G, list(result(name)) + [(-n, P) for n, P in terms] + [(-g, Infinity)])


@pytest.mark.parametrize("name, orders", [('X0(37) -4', [2, 2]), ('X0(37) -3', [3, 3])])
def test_elliptic_points(name, orders):
    "The points of the Heegner points of discriminants -4 and -3 are elliptic points of orders 2 and 3."
    G, divisor, _ = CASES[name]
    A = abel_jacobi(G)
    _, D = _invert(A, A._target(divisor(None, None), None))
    assert sorted(n for _, _, _, n in D) == orders


@pytest.mark.parametrize("G", [SP11, X43])
def test_charts(G):
    "The charts give the Abel-Jacobi map, its derivatives, and points of the model."
    A = abel_jacobi(G)
    X = A._charts(64)
    C = X._C
    rng = Random(1)
    for _ in range(3):
        j0 = rng.randrange(len(A._lifts))
        tau = C(rng.uniform(-0.5, 0.5), rng.uniform(0.3, 2))
        j, Q = X.move(j0, X.parameter(j0, tau))
        assert abs(Q) <= X.radius(j) * (1 + 1e-10)
        a, b, c, d = A._lifts[j0]
        z = X.integral(j, Q) - A._images([(a*tau + b) / (c*tau + d)])[0].change_ring(C)
        assert max(abs(x) for x in X._reduce_vector(z)) < 1e-15
        # central differences
        eps = 1e-6
        for r in (0, 1):
            f = X.integral if r == 0 else X.derivative
            difference = (f(j, Q + eps) - f(j, Q - eps)) / (2 * eps)
            size = max(1, max(abs(x) for x in difference))
            assert max(abs(x) for x in difference - X.derivative(j, Q, r)) < 1e-8 * size
        # the point is on the model, and its coordinates do not depend on the chart
        P = X.coordinates(j, Q)
        H = A._heegner
        (u, v), = H._differentials_at([(tau, j0, 1)], 64)
        assert A._distance(P, H._homogeneous_coordinates(u, v)) < 1e-12
        assert is_on_model(G, P)


def is_on_model(G, P):
    "Return whether a point over a complex field is close to the model."
    H = G._heegner()
    if H._hyperelliptic:
        f, h = G.hyperelliptic_model().hyperelliptic_polynomials()
        x, y, z = P
        g = abel_jacobi(G)._genus
        F = y**2 + sum(c * x**i * z**(g + 1 - i) for i, c in enumerate(h.list())) * y \
            - sum(c * x**i * z**(2*g + 2 - i) for i, c in enumerate(f.list()))
        size = max(abs(x), abs(z))
        return abs(F) < 1e-12 * max(1, abs(y), size**(g + 1))**2
    F, = G.canonical_model().defining_polynomials()
    return abs(F(*P)) < 1e-12 * max(abs(x) for x in P)**F.degree()


@pytest.mark.parametrize("G, seed", [(SP11, 1), (SP11, 2), (X43, 1)])
def test_round_trip(G, seed):
    "The inversion of the image of a random divisor gives back its points."
    A = abel_jacobi(G)
    rng = Random(seed)
    C = ComplexField(A._bits)
    points = []
    for _ in range(A._genus):
        j = rng.randrange(len(A._lifts))
        a, b, c, d = A._lifts[j]
        tau = C(rng.uniform(-0.5, 0.5), rng.uniform(0.9, 2))
        points.append((a*tau + b) / (c*tau + d))
    z, = A._images([[(1, tau) for tau in points]])
    X, D = _invert(A, z)
    assert sorted(m for _, _, m, _ in D) == [1] * A._genus
    found = [X.coordinates(j, Q) for j, Q, _, _ in D]
    for tau in points:
        gamma, tau0 = X._reduce_tau(tau)
        k = A._coset(gamma)
        P = X.coordinates(k, X.parameter(k, tau0))
        assert min(min(A._distance(P, R), A._distance(R, P)) for R in found) < 1e-25


def test_jacobi_inversion():
    "The points over C with their multiplicities, sorted by the multiplicities."
    A = abel_jacobi(X43)
    E, _ = generators(X43)
    D = A.jacobi_inversion(E)
    assert [m for m, _ in D] == [1, 2]
    assert A._distance([-3/2, 1, 1], D[0][1]) < 1e-25 and A._distance([0, 1, 0], D[1][1]) < 1e-25
    assert D[0][1][0].parent().precision() == 100


def test_base_divisor():
    "The effective divisor in the class of T plus another base divisor."
    A = abel_jacobi(X43)
    _, T = generators(X43)
    base = [(1, [-3/2, 1, 1]), (1, [0, 0, 1]), (1, [0, 1, 0])]
    E = A.effective_divisor(T, base)
    assert sum(m * P.degree() for m, P in E) == 3
    assert is_principal(X43, list(E) + [(-n, P) for n, P in base] + [(-n, P) for n, P in T])


def test_vector():
    "The image of the divisor gives the same result as the divisor."
    A = abel_jacobi(SP11)
    E, T = generators(SP11)
    assert A.effective_divisor(A(E + T)) == A.effective_divisor(E + T)


def test_division_points():
    "T has order five, so 3T is its only half in J(Q), and J(Q) has no points of order two."
    A = abel_jacobi(SP11)
    E, T = generators(SP11)
    assert A.division_points(T, 2) == [A.effective_divisor(3*T)]
    assert A.division_points([], 1) == [A.effective_divisor([])]


def test_special():
    "The canonical class contains the sums of a point and its image under the hyperelliptic involution."
    A = abel_jacobi(SP11)
    with pytest.raises(ValueError, match="special"):
        A.effective_divisor([(1, [1, 0, 0]), (-1, [1, -1, 0])])
    X = A._charts(64)
    assert not _is_special(X, [(0, 0, 2, 1)])


def test_special_elliptic():
    "An elliptic point of order two of X_0(37) plus its image under the hyperelliptic involution is special."
    A = abel_jacobi(X37)
    X = A._charts(A._bits)
    P = heegner(X37, -4)
    x, y, z = P.coordinates()
    # the model is y^2 + y = f(x)
    iota = X37._mordell_weil()._closed_point([x, -1 - y, z])

    def charts(Q):
        return [(data[0], A._match(*data)) for _, data in A._geometric_points(Q)]
    (c, (j1, t1)), (_, (j2, t2)) = charts(P)
    (k, s), = [m for d, m in charts(iota) if abs(d[0] - c[0]) < 1e-10]
    e1, e2 = (j1, X.parameter(j1, t1), 1, 2), (j2, X.parameter(j2, t2), 1, 2)
    assert _is_special(X, [e1, (k, X.parameter(k, s), 1, 0)])
    assert not _is_special(X, [e1, e2])


def test_not_rational():
    "Points that are not images of divisors over Q are not recognized."
    A = abel_jacobi(SP11)
    with pytest.raises(ValueError, match="could not be recognized"):
        A.effective_divisor(vector([0.1, 0.2]))
    E, _ = generators(SP11)
    X, D = _invert(A, A._target(E, None))
    assert _recognize(X, D, 100) is not None
    moved = [(j, Q * (1 + 1e-10) if Q else Q, m, n) for j, Q, m, n in D]
    assert _recognize(X, moved, 100) is None


def test_errors():
    A = abel_jacobi(SP11)
    with pytest.raises(ValueError, match="degree zero"):
        A.effective_divisor([(1, [0, 0, 1])])
    with pytest.raises(ValueError, match="effective of degree 2"):
        A.jacobi_inversion(vector([1, 2]), base=[(1, Infinity)])
    with pytest.raises(ValueError, match="effective of degree 2"):
        A.jacobi_inversion(vector([1, 2]), base=[(3, Infinity), (-1, [0, 0, 1])])
    with pytest.raises(ValueError, match="2 coordinates"):
        A.jacobi_inversion(vector([1, 2, 3]))
    with pytest.raises(ValueError, match="positive integer"):
        A.division_points([], -1)
    with pytest.raises(ValueError, match="base divisor over QQ must be given"):
        D10.abel_jacobi_map().effective_divisor([])
