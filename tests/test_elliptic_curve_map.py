"""
Tests for the maps from modular curves to elliptic curves.

The maps are compared with the Abel-Jacobi map: the image of a rational point must be the elliptic
exponential of the projection of its image in the Jacobian, and so must the trace of the image of a
Heegner point of degree two. A change of the base point must translate the map. The pullback of the
invariant differential is checked with local expansions at all rational points, and the degree with
the inverse image of a point of degree two. For X_0(37) the curves must be the optimal curves, with
the modular degrees. The rational points that come from the fibres over E(Q) must be those that a
search by height finds.
"""

from functools import cache

import pytest
from sage.all import QQ, ZZ, ComplexField, EllipticCurve, Gamma0, LaurentSeriesRing, PolynomialRing, QuadraticField, matrix, set_random_seed, vector

from modsym_gl2 import elliptic_curve_map
from modsym_gl2.all import GammaG, Gamma_sp, Gamma_sp_plus
from modsym_gl2.elliptic_curve_map import EllipticCurveMap, _invariants, _lattice, _rational

SP11, X37, SP8 = Gamma_sp_plus(11), GammaG(Gamma0(37)), Gamma_sp(8)

# the group, the differential, the label of the elliptic curve, the factor c of the pullback of the
# invariant differential, and the discriminants of some Heegner points of degree two
CASES = {
    'sp+(11) -> 11a3': (SP11, (1, 1), '11a3', 1, [-24]),
    'sp+(11) -> 121b1': (SP11, (1, -1), '121b1', 1, [-3]),
    'X0(37) -> 37a1': (X37, (1, 2), '37a1', 1, [-3]),
    'X0(37) -> 37b1': (X37, (1, 0), '37b1', 1, [-4]),
    'sp(8) -> 64a1': (SP8, (0, 1, 2), '64a1', 1, [-7]),
    'sp(8) -> 32a1': (SP8, (1, 0, 0), '32a1', 2, []),
}


@cache
def elliptic_map(name):
    G, v = CASES[name][:2]
    return G.elliptic_curve_map(v)


@cache
def points(G):
    return G.rational_points(10)


def is_close(P, Q, error=1e-20):
    "Return whether a point of an elliptic curve over Q is close to a point over the complex numbers."
    if not P[2]:
        return abs(Q[2]) < error
    return abs(Q[2]) > 0.5 and abs(P[0] - Q[0] / Q[2]) < error and abs(P[1] - Q[1] / Q[2]) < error


@pytest.mark.parametrize("name", CASES)
def test_curves(name):
    "The codomain is the minimal model of the expected curve, and the pullback of dx/(2y + a1 x + a3) is c*w."
    G, v, label, c, _ = CASES[name]
    phi = elliptic_map(name)
    E = phi.codomain()
    assert E.label() == label and E.is_minimal()
    assert phi.differential() == G.holomorphic_differentials()(v) * c
    assert phi.degree() == 2
    if G is X37:
        # the optimal curves of X_0(37) and their modular degrees
        assert label.endswith('1') and phi.degree() == E.modular_degree()


@pytest.mark.parametrize("name", CASES)
def test_abel_jacobi(name):
    """
    The image of a point is the elliptic exponential of c*v*A(P), where A is the Abel-Jacobi map with
    the base point infinity. For a closed point of degree two, A(P) is the image of the sum of its
    conjugates, so it gives the trace of the image.
    """
    G, _, _, _, discriminants = CASES[name]
    phi = elliptic_map(name)
    A = G.abel_jacobi_map(100)
    L = phi.codomain().period_lattice()
    w = phi.differential().vector()
    for P in points(G):
        assert is_close(phi(P), L.elliptic_exponential(w * A(list(P))))
    for D in discriminants:
        P = next(P for P in G.heegner_points(D) if P.degree() == 2)
        Q = phi(P)
        E = Q.scheme()
        sigma, = (s for s in E.base_ring().automorphisms() if not s.is_identity())
        trace = Q + E([sigma(a) for a in Q])
        assert all(a in QQ for a in trace)
        assert is_close(phi.codomain()([QQ(a) for a in trace]), L.elliptic_exponential(w * A(P)))


@pytest.mark.parametrize("name", ['sp+(11) -> 121b1', 'X0(37) -> 37b1', 'sp(8) -> 32a1'])
def test_base_point(name):
    "With another base point P1, the image of P is phi(P) - phi(P1)."
    G = CASES[name][0]
    phi = elliptic_map(name)
    # in Sage 10.10, P != Q is False for all points of a weighted projective space
    P1 = next(P for P in points(G) if not P == phi.base_point())
    psi = G.elliptic_curve_map(phi._differential, P1)
    assert psi.codomain() == phi.codomain() and psi.differential() == phi.differential()
    assert psi.base_point() == P1 and not psi(P1)
    for P in points(G):
        assert psi(P) == phi(P) - phi(P1)


@pytest.mark.parametrize("name", CASES)
def test_differential(name):
    """
    The pullback of dx/(2y + a1 x + a3) by the polynomials of the map is the differential, at every
    rational point, also at the base points of the polynomials and at the points that map to the
    origin.
    """
    G = CASES[name][0]
    phi = elliptic_map(name)
    a1, _, a3, _, _ = phi.codomain().a_invariants()
    D = phi.differential().parent()
    L = LaurentSeriesRing(QQ, 't')
    for P in points(G):
        coordinates = D.local_coordinates(P, 30)
        U, V, W = (L(f(*coordinates)) for f in phi.defining_polynomials())
        x, y = U / W, V / W
        pullback = x.derivative() / (2*y + a1*x + a3)
        a = phi.differential().expansion(P, 30)
        assert pullback.prec() > 10 and (pullback - a).valuation() >= min(pullback.prec(), a.prec())


@pytest.mark.parametrize("name", ['sp+(11) -> 11a3', 'X0(37) -> 37b1', 'sp(8) -> 64a1'])
def test_degree(name):
    "The inverse image of a point of degree two has the degree two times the degree of the map."
    phi = elliptic_map(name)
    E = phi.codomain()
    a1, a2, a3, a4, a6 = E.a_invariants()
    y = PolynomialRing(QQ, 'y').gen()
    for x in (QQ(1) / 3, QQ(2) / 5, QQ(3) / 7):
        f = y**2 + (a1*x + a3)*y - (x**3 + a2*x**2 + a4*x + a6)
        if f.is_irreducible():
            break
    K = f.splitting_field('b')
    Q = E.change_ring(K)([x, f.roots(K)[0][0]])
    fibre = phi.inverse_image(Q)
    assert sum(P.degree() for P in fibre) == 2 * phi.degree()
    for P in fibre:
        R = phi(P)
        assert R[0] == x and f(R[1]) == 0


@pytest.mark.parametrize("name", CASES)
def test_rational_points(name):
    "If E(Q) is finite, then the rational points are those of small height, otherwise it is an error."
    G = CASES[name][0]
    phi = elliptic_map(name)
    E = phi.codomain()
    if E.rank():
        with pytest.raises(ValueError, match="positive rank"):
            phi.rational_points()
    else:
        assert phi.rational_points() == points(G)
        assert all(phi(P) in E.torsion_points() for P in points(G))


def test_equality():
    phi = elliptic_map('sp+(11) -> 11a3')
    psi = SP11.elliptic_curve_map([1, 1])
    assert phi == psi and hash(phi) == hash(psi)
    assert phi != elliptic_map('sp+(11) -> 121b1') and phi != SP11.elliptic_curve_map([1, 1], [0, 0])


def test_lattice():
    "Random lattices with random generators; the result must be a basis of the lattice."
    C = ComplexField(128)
    for seed in range(20):
        set_random_seed(seed)
        w1, w2 = C.random_element(), C.random_element()
        n = 2 + seed % 5
        X = matrix(ZZ, 2, n, [ZZ.random_element(-5, 6) for _ in range(2*n)])
        if X.rank() < 2:
            continue
        z = list(vector([w1, w2]) * X)
        u1, u2, Y = _lattice(z, 128)
        assert (u1 / u2).imag() > 0
        assert max(abs(a - b) for a, b in zip(vector([u1, u2]) * Y, z)) < 1e-30
        # the numbers z generate the lattice of u1 and u2
        assert Y.elementary_divisors()[:2] == [1, 1]
    # the numbers 1, sqrt(2) and i do not generate a lattice
    assert _lattice([C(1), C(2).sqrt(), C.gen()], 128) is None


def test_invariants():
    "The invariants g2 = c4/12 and g3 = c6/216 of the period lattices, for bases with Im(w1/w2) > 0."
    for label in ('11a3', '37b1', '64a1', '121b1', '389a1'):
        E = EllipticCurve(label)
        w2, w1 = E.period_lattice().basis(150)
        for a, b, c, d in ((1, 0, 0, 1), (2, 1, 1, 1), (5, -3, 7, -4)):
            g2, g3 = _invariants(a*w1 + b*w2, c*w1 + d*w2)
            assert _rational(g2, 150) == E.c4() / 12 and _rational(g3, 150) == E.c6() / 216


def test_rational():
    C = ComplexField(128)
    assert _rational(C(-70) / 3, 128) == QQ(-70) / 3
    assert _rational(C(10**20 + 1) / 7, 128) == QQ(10**20 + 1) / 7
    assert _rational(C(2).sqrt(), 128) is None
    assert _rational(C(1, 1e-10), 128) is None


def test_errors(monkeypatch):
    D = SP11.holomorphic_differentials()
    with pytest.raises(ValueError, match="do not generate a lattice"):
        SP11.elliptic_curve_map([1, 0])
    with pytest.raises(ValueError, match="not on the modular curve"):
        SP11.elliptic_curve_map([1, 1], [2, 2])
    K = QuadraticField(2)
    with pytest.raises(ValueError, match="must be a rational point"):
        SP11.elliptic_curve_map([1, 1], [K(0), K(0)])
    with pytest.raises(ValueError, match="differential on this modular curve"):
        SP11.elliptic_curve_map(X37.holomorphic_differentials()([1, 0]))
    # a wrong orientation of the intersection numbers gives a negative degree
    E = elliptic_curve_map.intersection_matrix(SP11)
    monkeypatch.setattr(elliptic_curve_map, 'intersection_matrix', lambda G: -E)
    with pytest.raises(ArithmeticError, match="positive integer"):
        EllipticCurveMap(D([1, 1]))
    monkeypatch.undo()

    # without the monomials that contain y, the map would factor through the x-line
    def monomials(self, d):
        x, _, z = PolynomialRing(QQ, 'x,y,z').gens()
        return [x**i * z**(d - i) for i in range(d + 1)]

    monkeypatch.setattr(EllipticCurveMap, '_monomials', monomials)
    with pytest.raises(ArithmeticError, match="could not be found"):
        EllipticCurveMap(D([1, 1]))
    monkeypatch.undo()

    # with the equation of the model as a monomial, the shortest vector of the kernel gives
    # forms that are zero on the model, and the proof must find this
    def with_equation(self, d):
        monomials = basis(self, d)
        return monomials + [monomials[0].parent()(self._equations[0])]

    basis = EllipticCurveMap._monomials
    monkeypatch.setattr(EllipticCurveMap, '_monomials', with_equation)
    with pytest.raises(ArithmeticError, match="does not hold"):
        EllipticCurveMap(D([1, 1]))
