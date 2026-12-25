"""
Tests for Heegner points, and for the rational points on Jacobians of modular curves.
"""

from itertools import combinations, islice, product

import pytest
from sage.all import (GF, QQ, Curve, FunctionField, Gamma0, Gamma1, PolynomialRing, QuadraticField,
                      hilbert_class_polynomial, kronecker, matrix, prime_range, vector)

from modsym_gl2 import heegner
from modsym_gl2.all import GammaG, Gamma_ns_plus, Gamma_S4, Gamma_sp_plus
from modsym_gl2.heegner import ClosedPoint, HeegnerPoints
from modsym_gl2.jacobian import JacobianModP, jacobian_order
from modsym_gl2.mordell_weil import MordellWeilGroup, PrimaryPart

# The discriminants of the orders of class number one.
CLASS_NUMBER_ONE = [-3, -4, -7, -8, -11, -12, -16, -19, -27, -28, -43, -67, -163]

# The modular curve X_D10(11) of genus six.
D10 = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])


###############################################################################
# the curve X_D10(11) in the paper arXiv:2501.17602
###############################################################################

# The coordinates x, y, z, u, v, w of the paper, as linear combinations of the coordinates
# of our model.
PAPER = matrix(QQ, [[1, 0, 2, 0, -3, -1], [-3, 2, 0, 2, 3, -1], [1, 0, 2, 0, 0, 2], [-11, 22, 0, 0, 0, 0],
                    [11, 0, 0, 0, 0, 0], [-3, -4, -6, 8, 0, 2]])


def paper_equations(x, y, z, u, v, w):
    return [u*w - 2*v*w + 2*u*x - 6*v*x + 2*u*y + 2*v*y + u*z,
            u*w + v*w + 2*u*x - 2*v*x + 2*u*y - 10*v*y - 5*u*z + 11*v*z,
            -6*u**2 + 6*u*v - 3*v**2 + 11*w**2 - 66*w*x + 11*x**2 + 88*w*y - 110*x*y + 99*y**2 + 44*w*z - 110*x*z,
            6*u**2 + 12*u*v + 12*v**2 + 187*w*x + 22*x**2 + 55*w*y - 44*x*y - 154*y**2 + 66*w*z + 77*x*z + 121*y*z,
            -9*v**2 + 88*w**2 - 11*w*x - 99*x**2 - 77*w*y + 110*x*y - 11*y**2 + 77*w*z - 297*x*z + 121*y*z,
            -6*u**2 - 12*u*v - 12*v**2 + 33*w**2 - 77*w*x + 66*x**2 - 121*w*y - 132*x*y - 110*y**2 - 44*w*z
            - 187*x*z + 121*y*z + 121*z**2]


def paper_points():
    """
    Return the quadratic points in Table 1 of the paper, as closed points on our model.
    """
    # the homogeneous coordinates; r is the square root of the first number
    table = [(77, lambda r: (-3, 1, 0, 2*r, 0, 4)),
             (77, lambda r: (3, -5, 0, 2*r, 0, 4)),
             (-11, lambda r: (1, 1, 1, r, r, 1)),
             (22, lambda r: (-1, 0, -1, r, r, 3)),
             (209, lambda r: (-2, 2, 1, r, -r, 5)),
             (473, lambda r: (-1, 7, 5, r, -r, 1))]
    X = D10._model()[0]
    result = []
    for d, point in table:
        K = QuadraticField(d, "r")
        P = vector(K, point(K.gen()))
        assert not any(paper_equations(*P))
        P = PAPER.change_ring(K).inverse() * P
        c = next(x for x in reversed(P) if x)
        result.append(ClosedPoint(X, [x / c for x in P], 0, K))
    return result


def test_paper_model():
    equations = D10._model()[0].defining_polynomials()
    R = equations[0].parent()
    assert PAPER.det() != 0
    ours, theirs = (R.ideal(F) for F in (equations, paper_equations(*(PAPER.change_ring(R) * vector(R.gens())))))
    assert ours == theirs


def test_paper_points():
    P1, P2, P3, P4, P5, P6 = paper_points()
    for D, P in ((-7, P1), (-28, P2), (-8, P4), (-19, P5), (-43, P6)):
        assert D10.heegner_points(D) == [P]
    # the other point is a cusp
    assert D10._heegner().cusps()[0] == P3
    # there are no other Heegner points of degree two
    assert {P for P in D10._heegner().points(200, 2, cusps=True)} == {P1, P2, P3, P4, P5, P6}


def test_paper_jacobian():
    "Proposition 3 of the paper."
    _, _, P3, P4, _, P6 = paper_points()
    D1 = [(1, P6), (-1, P4)]
    D2 = [(1, P3), (-1, P4)]
    assert D10.mordell_weil_rank() == 1
    assert D10._mordell_weil().is_independent([D2])
    assert not D10._mordell_weil().is_independent([D1])
    E, = D10.mordell_weil_subgroup()
    for p in (5, 13, 17, 23):
        J = JacobianModP(D10, p)
        x, y = J.divisor_class(D1), J.divisor_class(D2)
        assert J.element_order(x) == 5
        # our divisor is equal to D2, up to an element of the torsion subgroup; this group is
        # isomorphic to C5 or C5 x C5
        assert J.multiple(5, J.divisor_class(E)) == J.multiple(5, y)


###############################################################################
# Heegner points
###############################################################################

def rational_points(G):
    """
    Return the discriminants of the rational Heegner points, and the closed points.
    """
    points = [(D, P) for D in CLASS_NUMBER_ONE for P in G.heegner_points(D, 1)]
    assert len({P for _, P in points}) == len(points)
    return [D for D, _ in points], [P for _, P in points]


@pytest.mark.parametrize("p", [13, 17])
def test_nonsplit_cartan(p):
    # there is a rational point if p is inert in the quadratic field
    assert rational_points(Gamma_ns_plus(p))[0] == [D for D in CLASS_NUMBER_ONE if kronecker(D, p) == -1]


def test_level_13():
    """
    The modular curves X_ns+(13) and X_s+(13) have seven rational points: seven Heegner
    points, and six Heegner points and one cusp, see Balakrishnan, Dogra, Mueller, Tuitman
    and Vonk, "Explicit Chabauty-Kim for the split Cartan modular curve of level 13". The
    curve X_S4(13) has four rational points, one of them is a Heegner point of discriminant
    -3, see Banwait and Cremona, "Tetrahedral elliptic curves and the local-global
    principle for isogenies".
    """
    for G, discriminants, cusps, number in ((Gamma_ns_plus(13), [-7, -8, -11, -19, -28, -67, -163], 0, 7),
                                            (Gamma_sp_plus(13), [-3, -4, -12, -16, -27, -43], 1, 7),
                                            (Gamma_S4(13), [-3], 0, 4)):
        D, points = rational_points(G)
        assert D == discriminants
        rational_cusps = [P for P in G._heegner().cusps() if P.degree() == 1]
        assert len(rational_cusps) == cusps
        X, = G.canonical_model().defining_polynomials()
        rational = {tuple(P) for P in Curve(X).rational_points(bound=12)}
        assert len(rational) == number
        points = {tuple(P.point()) for P in points + rational_cusps}
        assert len(points) == len(discriminants) + cusps
        assert points <= rational


@pytest.mark.parametrize("N, discriminants", [(37, []), (43, [-43]), (64, [])])
def test_gamma0(N, discriminants):
    # the rational Heegner points on X_0(N)
    assert rational_points(GammaG(Gamma0(N)))[0] == discriminants


def test_fields():
    # The field of definition of a Heegner point contains its j-invariant.
    tested = 0
    for G in (D10, Gamma_sp_plus(11), Gamma_ns_plus(13), GammaG(Gamma0(37))):
        for D in (-15, -20, -23, -24, -35):
            for P in G.heegner_points(D, 6):
                assert hilbert_class_polynomial(D).change_ring(P.field()).roots()
                tested += 1
    assert tested >= 5


def test_limits(monkeypatch):
    # The computation must stop if it needs too much memory.
    monkeypatch.setattr(heegner, "MAX_MEMORY", 10**5)
    H = HeegnerPoints(D10)
    with pytest.raises(ArithmeticError):
        H.closed_point(-7, 0)
    assert list(H.points(20)) == []
    monkeypatch.undo()
    monkeypatch.setattr(heegner, "MIN_PRECISION", 10)
    monkeypatch.setattr(heegner, "MAX_PRECISION", 10)
    H = HeegnerPoints(D10)
    with pytest.raises(ArithmeticError):
        H.closed_point(-3, 0)


###############################################################################
# Jacobians modulo prime numbers
###############################################################################

GROUPS = [(D10, 3), (D10, 5), (Gamma_sp_plus(11), 7), (Gamma_ns_plus(13), 3), (Gamma_ns_plus(13), 5),
          (Gamma_S4(13), 5), (GammaG(Gamma0(35)), 3), (GammaG(Gamma0(43)), 5), (GammaG(Gamma1(13)), 5),
          (GammaG(Gamma1(16)), 3)]


@pytest.mark.parametrize("G, p", GROUPS, ids=lambda x: str(x))
def test_group_law(G, p):
    J = JacobianModP(G, p)
    zero = J.zero()
    elements = []
    for P in islice(G._heegner().points(60, 12, cusps=True), 12):
        try:
            x = J.point_class(P)
        except ValueError:
            continue
        if x != zero and x not in elements:
            elements.append(x)
        if len(elements) == 4:
            break
    assert len(elements) >= 2
    for x in elements:
        assert J.add(x, zero) == x
        assert J.add(x, J.negative(x)) == zero
        assert J.multiple(J.order(), x) == zero
    for x, y in combinations(elements, 2):
        assert J.add(x, y) == J.add(y, x)
    for x, y, z in combinations(elements[:3] + [J.negative(elements[0])], 3):
        assert J.add(J.add(x, y), z) == J.add(x, J.add(y, z))


@pytest.mark.parametrize("G", [Gamma_sp_plus(11), Gamma_ns_plus(16), GammaG(Gamma0(35)), GammaG(Gamma0(37)),
                               GammaG(Gamma1(13)), GammaG(Gamma1(16)), GammaG(Gamma1(18))], ids=str)
def test_order(G):
    X = G.hyperelliptic_model()
    for p in (3, 5, 7, 11, 13):
        if G.level() % p:
            assert jacobian_order(G, p) == X.change_ring(GF(p)).zeta_function().numerator()(1)


def places(G, p):
    """
    Return the function field of the modular curve modulo p, and a function that maps a
    rational point to a place.
    """
    F = FunctionField(GF(p), "x")
    x = F.gen()
    R = PolynomialRing(F, "Y")
    H = G._heegner()
    if H._hyperelliptic:
        f, h = (P.change_ring(GF(p)) for P in H._curve.hyperelliptic_polynomials())
        L = F.extension(R.gen()**2 + h(x) * R.gen() - f(x), "y")
        coordinates = [L(x), L.gen(), L(1)]
        weights = [1, G.genus() + 1, 1]
    else:
        # a plane quartic; change the coordinates such that the coefficient of y^4 is not zero
        f, = H._curve.defining_polynomials()
        f = f.change_ring(GF(p))
        a, b = next((a, b) for a in range(p) for b in range(p) if f(a, 1, b))
        g = f(x + a * R.gen(), R.gen(), 1 + b * R.gen())
        L = F.extension(g / g.leading_coefficient(), "y")
        coordinates = [x + a * L.gen(), L.gen(), 1 + b * L.gen()]
        weights = [1, 1, 1]
    assert L.genus() == G.genus()
    result = {}
    for Q in L.places(1):
        i = min((i for i in range(3) if weights[i] == 1), key=lambda i: coordinates[i].valuation(Q))
        values = [(c / coordinates[i]**w).evaluate(Q) for c, w in zip(coordinates, weights)]
        # normalize the coordinates in the same way as in the class ClosedPoint
        i = max(i for i in range(3) if weights[i] == 1 and values[i])
        values = [v / values[i]**w for v, w in zip(values, weights)]
        result[tuple(values)] = Q

    def place(P):
        return result[tuple(GF(p)(c) for c in P.coordinates())]

    return L, place


@pytest.mark.parametrize("G, p", [(Gamma_sp_plus(11), 5), (Gamma_sp_plus(11), 7), (Gamma_ns_plus(16), 7),
                                  (Gamma_ns_plus(13), 3), (Gamma_sp_plus(13), 3), (GammaG(Gamma0(43)), 3)],
                         ids=lambda x: str(x))
def test_function_field(G, p):
    """
    Compare the orders of differences of points with the orders that are computed by Sage
    with function fields.
    """
    J = JacobianModP(G, p)
    _, place = places(G, p)
    points = [P for P in islice(G._heegner().points(200, 1, cusps=True), 5)
              if all(c.denominator() % p for c in P.coordinates())]
    orders = []
    for P, Q in combinations(points, 2):
        E = place(P).divisor() - place(Q).divisor()
        n = J.element_order(J.divisor_class([(1, P), (-1, Q)]))
        # n*E is a principal divisor
        assert (n * E).dimension() == 1
        for q in n.prime_divisors():
            assert (n // q * E).dimension() == 0
        orders.append(n)
    assert len(orders) >= 3 and max(orders) > 1


###############################################################################
# subgroups of finite index
###############################################################################

@pytest.mark.parametrize("G, rank", [(D10, 1), (Gamma_sp_plus(11), 1), (Gamma_ns_plus(13), 3), (Gamma_sp_plus(13), 3),
                                     (Gamma_S4(13), 3), (Gamma_ns_plus(16), 2), (GammaG(Gamma0(37)), 1),
                                     (GammaG(Gamma0(43)), 1), (GammaG(Gamma0(53)), 1), (GammaG(Gamma0(35)), 0),
                                     (GammaG(Gamma1(13)), 0)], ids=lambda x: str(x))
def test_subgroup(G, rank):
    assert G.mordell_weil_rank() == rank
    divisors = G.mordell_weil_subgroup()
    assert len(divisors) == rank
    X = G._model()[0] if rank else None
    for E in divisors:
        assert sum(n * P.degree() for n, P in E) == 0
        for _, P in E:
            assert P.curve() == X
            assert P.field().absolute_degree() == P.degree()
            # this raises an error if the point is not on the curve
            P.point()


def test_independence():
    J = Gamma_ns_plus(13)._mordell_weil()
    P = [Gamma_ns_plus(13).heegner_points(D)[0] for D in (-7, -8, -11, -19, -28, -67, -163)]
    E = [[(1, Q), (-1, P[0])] for Q in P[1:]]
    assert J.is_independent(E[:3])
    # the rank is three
    for divisors in (E[:4], E[2:]):
        assert not J.is_independent(divisors)
    # E[1] - E[0] is a linear combination of E[0] and E[1]
    assert not J.is_independent([E[0], E[1], [(1, P[2]), (-1, P[1])]])
    # multiples
    assert not J.is_independent([E[0], [(2, P[1]), (-2, P[0])]])
    assert J.is_independent([E[0], [(6, P[2]), (-6, P[0])]])
    # differences of cusps have finite order
    G = GammaG(Gamma0(43))
    P, Q = [P for P in G._heegner().cusps() if P.degree() == 1]
    assert not G._mordell_weil().is_independent([[(1, P), (-1, Q)]])


def test_not_implemented(monkeypatch):
    # newforms of rank two, or with a character
    def set_analytic_rank(G, r):
        # Equal groups share their newforms, and analytic_rank is a cached method, so an earlier
        # test may have stored the rank on a newform; a patch of the class would not change it.
        for A in G._cuspidal_symbols().decomposition():
            monkeypatch.setattr(A.newform(), "analytic_rank", lambda: r)
    set_analytic_rank(Gamma_sp_plus(11), 2)
    with pytest.raises(NotImplementedError):
        MordellWeilGroup(Gamma_sp_plus(11)).rank()
    set_analytic_rank(GammaG(Gamma1(13)), 1)
    with pytest.raises(NotImplementedError):
        MordellWeilGroup(GammaG(Gamma1(13))).rank()
    set_analytic_rank(Gamma_sp_plus(11), 1)
    assert MordellWeilGroup(Gamma_sp_plus(11)).rank() == 2


###############################################################################
# saturation
###############################################################################

def model_points(G, bound=10):
    """
    Return the rational points of the model of X_G, as closed points.
    """
    X = G._model()[0]
    return [ClosedPoint(X, list(P), None) for P in X.rational_points(bound=bound)]


def multiples(J, ell):
    """
    Return the multiples of ell in the ell-primary part of J(F_p), and this part.
    """
    A = PrimaryPart(J, ell, 4096)
    A.complete(ell**J.order().valuation(ell))
    return {J.multiple(ell, x) for x in A._elements}, A


@pytest.mark.parametrize("G, ell, primes", [(Gamma_sp_plus(11), 2, [7, 13, 19]), (Gamma_sp_plus(11), 5, [3, 7, 19]),
                                            (GammaG(Gamma0(37)), 3, [7, 13, 17])], ids=lambda x: str(x))
def test_images(G, ell, primes):
    # the images in J(F_p)/ell*J(F_p), compared with the multiples of ell
    divisors = [[(1, P), (-1, Q)] for P, Q in combinations(model_points(G), 2)][:4]
    for p in primes:
        Y = G._mordell_weil()._images(ell, p, divisors)
        J = JacobianModP(G, p)
        S, A = multiples(J, ell)
        classes = [A.divisor_class(E) for E in divisors]
        for a in product(range(ell), repeat=len(divisors)):
            x = J.zero()
            for c, y in zip(a, classes):
                x = J.add(x, J.multiple(c, y))
            assert (vector(GF(ell), a) * Y).is_zero() == (x in S)


@pytest.mark.parametrize("G, ell", [(Gamma_sp_plus(11), 3), (GammaG(Gamma0(37)), 5), (Gamma_ns_plus(13), 3),
                                    (D10, 5)], ids=lambda x: str(x))
def test_saturation(G, ell):
    J = G._mordell_weil()
    E = G.mordell_weil_subgroup()
    assert G.is_mordell_weil_saturated(ell)
    # other generators of the same subgroup
    assert J.is_saturated(ell, [E[0] + E[-1]] + E[1:] if len(E) > 1 else [-E[0]])
    assert J.is_saturated(ell, E + [E[0] - 2*E[-1]])
    # the torsion subgroup does not matter
    for _, D in G.mordell_weil_torsion():
        assert J.is_saturated(ell, [E[0] + D] + E[1:])
    # a subgroup of infinite index
    assert not J.is_saturated(ell, E[1:])
    if G is not D10:
        # the index is multiplied by ell
        assert not J.is_saturated(ell, [ell*E[0]] + E[1:])


def test_saturation_and_torsion():
    # the 2-primary part of the torsion subgroup of J_0(33)(Q) is not known; the rank is zero
    G = GammaG(Gamma0(33))
    T = G._torsion()
    assert [ell for ell in prime_range(12) if T._is_determined(ell)] == [3, 5, 7, 11]
    assert [ell for ell in prime_range(12) if G.is_mordell_weil_saturated(ell)] == [3, 5, 7, 11]
    # the torsion subgroup of X_D10(11) is known
    assert all(D10._torsion()._is_determined(ell) for ell in prime_range(30))


@pytest.mark.parametrize("G", [Gamma_sp_plus(11), GammaG(Gamma0(37))], ids=lambda x: str(x))
def test_theta_characteristics(G):
    # On a curve of genus two, P - iota(P) is divisible by 2 in J(F_p) for every odd prime
    # number p of good reduction, because there is a theta characteristic over F_p.
    X = G.hyperelliptic_model()
    points = model_points(G)
    pairs = [(P, Q) for P, Q in combinations(points, 2)
             if P.point()[0] * Q.point()[2] == P.point()[2] * Q.point()[0]]
    assert 2 * len(pairs) == len(points)
    for p in islice(G._mordell_weil()._saturation_primes(2), 4):
        J = JacobianModP(G, p)
        S, A = multiples(J, 2)
        for P, Q in pairs:
            assert A.divisor_class([(1, P), (-1, Q)]) in S
    if G == Gamma_sp_plus(11):
        # There is no theta characteristic over QQ, so P - iota(P) is not divisible by 2 in
        # J(QQ), and 2 does not divide the index of the subgroup that it generates.
        f, h = X.hyperelliptic_polynomials()
        A = (4*f + h**2).galois_group()
        assert all(B.is_transitive() for B in A.subgroups() if 2 * B.order() >= A.order())
        assert [n for n, _ in G.mordell_weil_torsion()] == [5]
        P, Q = pairs[0]
        assert not G.is_mordell_weil_saturated(2, [[(1, P), (-1, Q)]])


def test_paper_saturation():
    "The subgroup of Proposition 3 of the paper."
    _, _, P3, P4, _, P6 = paper_points()
    D1 = [(1, P6), (-1, P4)]
    D2 = [(1, P3), (-1, P4)]
    J = D10._mordell_weil()
    assert J.is_saturated(5, [D2])
    assert J.is_saturated(5, [D1, D2])
    # D2 is the pull-back of the difference of the two points at infinity of the quotient
    # curve of genus two; so it is divisible by 2 in the groups J(F_p). The image cannot be
    # computed for p = 13, because the points of degree one and two modulo 13 do not
    # generate the 2-primary part of J(F_13).
    images = [J._images(2, p, [D2]) for p in islice(J._saturation_primes(2), 4)]
    assert [Y is None for Y in images] == [False, False, True, False]
    assert all(Y.is_zero() for Y in images if Y is not None)
