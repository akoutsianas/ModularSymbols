"""
Tests for principal divisors and Mordell-Weil coordinates on modular curves.

A divisor of degree zero is principal if and only if its image under the Abel-Jacobi map is
zero, so the exact results must agree with the numerical ones. The functions that are returned
must have the given divisors: their orders at the points of the divisor are computed from local
expansions. The relations, effective divisors, division points and coordinates of the
Abel-Jacobi map must be proved with proof=True, and cusps must be converted to the right closed
points. Wrong arguments must raise errors.
"""

from functools import cache

import pytest
from sage.all import QQ, ZZ, Cusp, Gamma0, Infinity, NumberField, PolynomialRing, vector

from modsym_gl2.all import Gamma_ns_plus, Gamma_sp_plus, GammaG
from modsym_gl2.heegner import ClosedPoint
from modsym_gl2.riemann_roch import PrincipalDivisors

SP11, NS13, X37, X43 = Gamma_sp_plus(11), Gamma_ns_plus(13), GammaG(Gamma0(37)), GammaG(Gamma0(43))
D10 = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])

# the seven rational points of X_ns+(13)
NS13_POINTS = [[1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [-1, 1, 0], [1, 0, 0], [2/3, 1, 1]]


@cache
def abel_jacobi(G, prec=53):
    return G.abel_jacobi_map(prec)


@cache
def torsion(G):
    "Return the generators of the torsion subgroup, as pairs (n, T)."
    return G.mordell_weil_torsion()


@cache
def free(G):
    "Return the divisor of infinite order."
    E, = G.mordell_weil_subgroup()
    return E


def image_is_zero(G, D):
    "Return whether the image of a divisor in J(C) is zero, numerically."
    return max(abs(a) for a in abel_jacobi(G).coordinates(D)) < 1e-10


def multiple(n, D):
    return [(n * a, P) for a, P in D]


def order(G, f, P):
    "Return the order of a rational function at a closed point, from the local expansions."
    x = G.holomorphic_differentials().local_coordinates(P, 60)
    a, b = (h(*x) for h in (f.numerator(), f.denominator()))
    return a.valuation() - b.valuation()


def check_divisor(G, f, D):
    "Check that f has the order n_P at each point P of the divisor D, and that it is not constant."
    D = G._principal_divisors()._closed_divisor(D)
    for P, n in D.items():
        assert order(G, f, P) == n
    if D:
        assert f.numerator().degree() > 0


# the group, a divisor of degree zero, and whether it is principal
CASES = [
    (X43, lambda: multiple(7, torsion(X43)[0][1]), True),
    (X43, lambda: multiple(3, torsion(X43)[0][1]), False),
    (X43, lambda: free(X43), False),
    (SP11, lambda: multiple(5, torsion(SP11)[0][1]), True),
    (SP11, lambda: multiple(2, torsion(SP11)[0][1]), False),
    # the divisor of x/z on the hyperelliptic model
    (SP11, lambda: [(1, [0, -1, 1]), (1, [0, 0, 1]), (-1, [1, 0, 0]), (-1, [1, -1, 0])], True),
    (X37, lambda: multiple(3, torsion(X37)[0][1]), True),
    (X37, lambda: torsion(X37)[0][1], False),
    # a relation between the rational points of X_ns+(13)
    (NS13, lambda: [(1, NS13_POINTS[1]), (4, NS13_POINTS[3]), (-1, NS13_POINTS[4]), (-2, NS13_POINTS[5]),
                    (-1, NS13_POINTS[6]), (-1, NS13_POINTS[0])], True),
    (NS13, lambda: [(1, NS13_POINTS[1]), (-1, NS13_POINTS[0])], False),
    (D10, lambda: multiple(5, torsion(D10)[0][1]), True),
    (D10, lambda: torsion(D10)[0][1], False),
]


@pytest.mark.parametrize("G, divisor, principal", CASES)
def test_rational_function(G, divisor, principal):
    D = divisor()
    f = G.rational_function(D)
    assert (f is not None) == principal
    assert image_is_zero(G, D) == principal
    if principal:
        check_divisor(G, f, D)


def test_function_forms():
    "The function is a quotient of primitive integral forms of the same degree, of the least degree."
    f = NS13.rational_function(CASES[8][1]())
    expected = NS13._principal_divisors().ring().fraction_field()('x0^2/(x1*x2 - x2^2)')
    # the function is unique up to a constant, and the sign depends on LLL
    assert f in (expected, -expected)
    a, b = f.numerator(), f.denominator()
    assert a.is_homogeneous() and b.is_homogeneous() and a.degree() == b.degree() == 2
    f = SP11.rational_function(CASES[5][1]())
    x, y, z = f.parent().gens()
    assert f in (x / z, -x / z)


def test_trivial():
    assert X43.rational_function([]) == 1
    assert X43.rational_function([(1, [0, 1, 0]), (-1, [0, 1, 0])]) == 1


def test_weights():
    "On a hyperelliptic model, y has the weight g + 1."
    P = X37._principal_divisors()
    assert P._weights == (1, 3, 1) and P._degree == 2
    assert P.ideal().gens()[0].is_homogeneous()
    assert len(P._monomials(5)) == 2 * 5 - 2 + 1


def test_cusp_points():
    A = abel_jacobi(X43)
    assert str(A._cusp_point(1, 0)) == "(0 : 1 : 0)"
    assert str(A._cusp_point(0, 1)) == "(0 : 0 : 1)"
    # a cusp that is equivalent to 0
    assert A._cusp_point(1, 2) == A._cusp_point(0, 1)
    A = abel_jacobi(SP11)
    assert A._cusp_point(0, 1) == A._cusp_point(1, 0)
    assert A._cusp_point(1, 2).degree() == 5
    assert A._cusp_point(1, 2) == A._cusp_point(1, 3)
    # the cusp 1 is not equivalent to 0, and it is the image of infinity under (1, 0; 1, 1)
    assert A._cusp_point(1, 1).degree() == 5


def test_relations():
    A = abel_jacobi(NS13)
    divisors = [[(1, P), (-1, NS13_POINTS[0])] for P in NS13_POINTS[1:]]
    M = A.relations(divisors, proof=True)
    assert M.rank() == 3
    for row in M.rows():
        D = sum((multiple(a, D) for a, D in zip(row, divisors)), [])
        assert NS13.rational_function(D) is not None
    assert abel_jacobi(X43).relations([[(1, Cusp(0)), (-1, Infinity)]], proof=True) == 7


def test_effective_divisor():
    A = abel_jacobi(SP11, 100)
    (_, T), = torsion(SP11)
    expected = ["(0 : -1 : 1) + (1 : -1 : 0)", "2*(0 : -1 : 1)", "(0 : 0 : 1) + (1 : -3 : 1)",
                "(1 : 0 : 0) + (1 : -3 : 1)"]
    for k, F in zip(range(1, 5), expected):
        assert str(A.effective_divisor(multiple(k, T), proof=True)) == F
    # another base divisor
    B = [(1, [0, 0, 1]), (1, [1, 0, 0])]
    F = A.effective_divisor(T, base=B, proof=True)
    assert SP11.rational_function(list(F) + multiple(-1, B) + multiple(-1, T)) is not None


def test_effective_divisor_degree_two():
    "On X_0(43), the class of T contains a point of degree two."
    A = abel_jacobi(X43, 100)
    (_, T), = torsion(X43)
    F = A.effective_divisor(T, proof=True)
    assert sorted(P.degree() for _, P in F) == [1, 2]


def test_division_points():
    A = abel_jacobi(SP11, 100)
    (_, T), = torsion(SP11)
    assert [str(F) for F in A.division_points(T, 2, proof=True)] == ["(0 : 0 : 1) + (1 : -3 : 1)"]


def test_mordell_weil_coordinates():
    A = abel_jacobi(X43)
    E, (_, T) = free(X43), torsion(X43)[0]
    assert A.mordell_weil_coordinates([(1, [-3/2, 1, 1]), (-1, Cusp(0))], proof=True) == (1, vector(ZZ, [1, 1]))
    assert A.mordell_weil_coordinates(T, proof=True) == (1, vector(ZZ, [0, 1]))
    assert A.mordell_weil_coordinates(multiple(-1, T), proof=True) == (1, vector(ZZ, [0, 6]))
    assert A.mordell_weil_coordinates(multiple(3, E) + multiple(-2, T), proof=True) == (1, vector(ZZ, [3, 5]))
    assert A.mordell_weil_coordinates(E, [multiple(2, E), T], proof=True) == (2, vector(ZZ, [1, 0]))
    assert A.mordell_weil_coordinates(T, [E]) == (7, vector(ZZ, [0]))
    assert A.mordell_weil_coordinates(E, []) is None


def test_coordinates_are_additive():
    "The coordinates of the differences of the rational points of X_sp+(11) are proved and additive."
    A = abel_jacobi(SP11)
    points = [[0, 0, 1], [0, -1, 1], [1, -1, 1], [1, -3, 1], [1, -1, 0]]
    divisors = [[(1, P), (-1, [1, 0, 0])] for P in points]
    (n, T), = torsion(SP11)
    generators = [free(SP11), T]
    coordinates = [A.mordell_weil_coordinates(D, generators, proof=True) for D in divisors[:2]]
    assert all(k == 1 for k, _ in coordinates)
    k, a = A.mordell_weil_coordinates(divisors[0] + divisors[1], generators, proof=True)
    b = coordinates[0][1] + coordinates[1][1]
    assert k == 1 and a[0] == b[0] and (a[1] - b[1]) % n == 0


def test_cusps_must_be_rational():
    "A cusp that is not a rational point is one point of a closed point, so a proof would be about another divisor."
    A = abel_jacobi(SP11)
    D = [(1, Cusp(1/2)), (-1, Cusp(1/3))]
    # the two cusps are conjugate, so the closed points cancel, but their difference has finite order
    assert A.relations([D]).nrows() == 1
    with pytest.raises(ValueError, match="not a rational point"):
        A.relations([D], proof=True)
    with pytest.raises(ValueError, match="not a rational point"):
        A.mordell_weil_coordinates(D, [], proof=True)
    with pytest.raises(ValueError, match="not a rational point"):
        A.effective_divisor(D, proof=True)


def test_equal_closed_points_in_other_fields():
    "The cached local coordinates must not depend on the presentation of the field of a point."
    (_, T), = torsion(SP11)
    D = multiple(5, T)
    P, = [R for n, R in T if n < 0]
    K = P.field()
    # the same field with the generator b = a + 1; Sage knows no map between the two fields
    L = NumberField(K.defining_polynomial()(PolynomialRing(QQ, 'x').gen() - 1), 'b')
    phi = K.hom([L.gen() - 1])
    Q = ClosedPoint(P.curve(), [phi(c) for c in P.coordinates()], 0, L)
    assert P == Q and hash(P) == hash(Q) and P.field() != Q.field()
    D2 = [(n, Q if R == P else R) for n, R in D]
    for first, second in [(D, D2), (D2, D)]:
        principal = PrincipalDivisors(SP11)
        f, g = principal.rational_function(first), principal.rational_function(second)
        assert f is not None and g is not None
        # the two functions have the same divisor, so they differ by a constant
        r1 = (f.numerator() * g.denominator()).reduce(principal._groebner)
        r2 = (g.numerator() * f.denominator()).reduce(principal._groebner)
        assert r1 != 0 and r1 * r2.lc() == r2 * r1.lc()


def test_coordinates_need_degree_zero():
    A = abel_jacobi(X43)
    with pytest.raises(ValueError, match="degree zero"):
        A.mordell_weil_coordinates(Cusp(0))
    with pytest.raises(ValueError, match="degree zero"):
        A.mordell_weil_coordinates([(1, Infinity), (-1, Cusp(0))], [Cusp(0)])


def test_errors():
    with pytest.raises(ValueError, match="degree zero"):
        X43.rational_function([0, 1, 0])
    A = abel_jacobi(X43)
    with pytest.raises(ValueError, match="degree zero"):
        A.relations([Cusp(0)], proof=True)
    tau = [(1, 1j + 0.5), (-1, Infinity)]
    with pytest.raises(TypeError, match="upper half plane"):
        A.relations([tau], proof=True)
    with pytest.raises(TypeError, match="upper half plane"):
        A.mordell_weil_coordinates(tau, proof=True)
    with pytest.raises(ValueError, match="not a point of C"):
        abel_jacobi(SP11, 100).effective_divisor(vector([0.1, 0.2]), proof=True)
    with pytest.raises(ArithmeticError, match="not principal"):
        A._prove([(1, Cusp(0)), (-1, Infinity)], "not principal")
