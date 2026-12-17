"""
Tests for the equations of modular curves. The number of points modulo a prime
number is compared with the trace of the Hecke operator on modular symbols. The
plane models are compared with the q-expansions of the cusp forms, and the maps
between the canonical models and the plane models are composed with each other.
The points above the singular points of the plane models are compared with the
multiplicities and the genus formula, and the rational points of the canonical
models are found again from the rational points of the plane models.
"""

import itertools
from random import Random

import numpy as np
import pytest
from sage.all import AA, GF, QQ, RR, ZZ, Curve, Gamma0, Gamma1, NumberField, PolynomialRing, ProjectiveSpace, QQbar, QuadraticField, Sequence, diagonal_matrix, gcd, matrix, pari, polygen, prime_range, prod, vector

from modsym_gl2.all import (CuspForms, GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus,
                            ModularSymbols)
from modsym_gl2.curve import CurveMorphism, _base_degree, _charts, _field_of_definition, _known_points, _vanishing_conditions
from modsym_gl2.heegner import ClosedPoint, HeegnerPoints
from modsym_gl2.maps import _closed_points
from modsym_gl2.points import padic_points


def number_of_points(X, p):
    """
    Return the number of points of a projective scheme over the field with p
    elements.
    """
    equations = X.defining_polynomials()
    n = len(X.ambient_space().gens())
    total = 0
    for i in range(n):
        # the points (0 : ... : 0 : 1 : * : ... : *)
        free = n - i - 1
        x = np.array(list(itertools.product(range(p), repeat=free)), dtype=np.int64).reshape(p**free, free)
        x = np.concatenate([np.zeros((len(x), i), dtype=np.int64), np.ones((len(x), 1), dtype=np.int64), x], axis=1)
        for f in equations:
            value = np.zeros(len(x), dtype=np.int64)
            for e, c in f.dict().items():
                term = np.full(len(x), int(GF(p)(c)), dtype=np.int64)
                for j, m in enumerate(e):
                    for _ in range(m):
                        term = term * x[:, j] % p
                value += term
            x = x[value % p == 0]
        total += len(x)
    return total


CURVES = [Gamma_ns_plus(13), Gamma_S4(13), Gamma_sp_plus(13), Gamma_ns_plus(17), Gamma_ns(11), Gamma_ns(13),
          Gamma_ns_plus(19), Gamma_S4(17), Gamma_ns_plus(4).intersection(Gamma_ns_plus(9)),
          GammaG(Gamma0(34)), GammaG(Gamma0(38)), GammaG(Gamma0(43)), GammaG(Gamma0(64)), GammaG(Gamma1(17)),
          GammaG(Gamma1(20)), Gamma_ns(8).intersection(Gamma_ns(3)), Gamma_sp(8),
          Gamma_ns_plus(7).intersection(Gamma0(4)), Gamma_ns_plus(5).intersection(Gamma0(7)),
          GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]]).intersection(Gamma0(1)),
          GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])]


@pytest.mark.parametrize("G", CURVES, ids=str)
def test_canonical_model(G):
    g = G.genus()
    if g < 3 or not G.has_surjective_determinant():
        return
    try:
        X, T = G.canonical_model(transformation=True)
    except ValueError as error:
        assert "hyperelliptic" in str(error)
        return
    if g <= 6:
        assert X.dimension() == 1
        assert X.degree() == 2*g - 2
    # the coordinates are cusp forms
    f = T * vector(CuspForms(G, 2).q_expansion_basis(12))
    assert all(e(*f) == 0 for e in X.defining_polynomials())
    assert T.det() != 0
    # points modulo p
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    tested = 0
    for p in (2, 3, 5, 7, 11, 13):
        if G.level() % p and p**(g - 1) < 300000:
            assert number_of_points(X, p) == p + 1 - S.hecke_matrix(p).trace()
            tested += 1
    assert tested or g > 8


def frame(points):
    """
    Return the projective transformation that maps the points (1 : 0 : 0),
    (0 : 1 : 0), (0 : 0 : 1) and (1 : 1 : 1) to four points, or None if three of
    them are collinear.
    """
    A = matrix(QQ, [list(p) for p in points[:3]]).transpose()
    if A.det() == 0:
        return None
    c = A.solve_right(vector(QQ, list(points[3])))
    return None if 0 in c else A * diagonal_matrix(c)


def rational_points(f):
    """
    Return the rational points with small coordinates on a plane curve.
    """
    return [tuple(p) for p in Curve(f).rational_points(bound=12)]


def are_isomorphic(f, g, P, Q):
    """
    Return whether there is a projective transformation that maps the plane curve
    f = 0 to the plane curve g = 0, and the points P to the points Q.
    """
    P, Q = ([vector(QQ, x) for x in X] for X in (P, Q))
    targets = {tuple(x / x[x.nonzero_positions()[0]]) for x in Q}
    B = next(A for A in map(frame, itertools.combinations(P, 4)) if A is not None).inverse()
    for A in map(frame, itertools.permutations(Q, 4)):
        if A is not None:
            images = [A * (B * x) for x in P]
            if all(tuple(x / x[x.nonzero_positions()[0]]) in targets for x in images):
                h = g(*(A * B * vector(f.parent().gens())))
                if h.lc() * f == f.lc() * h:
                    return True
    return False


def test_level_13():
    """
    The equations in the literature for the modular curves of genus three and level
    13. The curves X_ns+(13) and X_s+(13) are isomorphic, they were studied by Baran
    and by Balakrishnan, Dogra, Mueller, Tuitman and Vonk. They have exactly seven
    rational points. The equation for the group S4 is due to Banwait and Cremona.
    """
    R = QQ['x,y,z']
    x, y, z = R.gens()
    f = ((-y - z)*x**3 + (2*y**2 + z*y)*x**2 + (-y**3 + z*y**2 - 2*z**2*y + z**3)*x
         + 2*z**2*y**2 - 3*z**3*y)
    g = (4*x**3*y - 3*x**2*y**2 + 3*x*y**3 - x**3*z + 16*x**2*y*z - 11*x*y**2*z + 5*y**3*z
         + 3*x**2*z**2 + 9*x*y*z**2 + y**2*z**2 + x*z**3 + 2*y*z**3)
    F, G = rational_points(f), rational_points(g)
    assert len(F) == 7 and len(G) == 4
    for group, equation, points in ((Gamma_ns_plus(13), f, F), (Gamma_sp_plus(13), f, F), (Gamma_S4(13), g, G)):
        h = R(group.canonical_model('x,y,z').defining_polynomials()[0])
        C = Curve(h)
        assert C.is_smooth() and C.genus() == 3
        P = rational_points(h)
        assert len(P) == len(points)
        assert are_isomorphic(h, equation, P, points)
    # a wrong equation
    assert not are_isomorphic(f + x*y*z*(x + y), f, F, F)


def test_fermat_quartic():
    """
    X_0(64) is isomorphic to the Fermat quartic x^4 + y^4 = z^4.
    """
    X = GammaG(Gamma0(64)).canonical_model()
    x, y, z = X.ambient_space().coordinate_ring().gens()
    f, = X.defining_polynomials()
    assert f(x, (z - y)/2, z + y) == x**4 + y**4 - z**4


def hyperelliptic_model(G):
    """
    Return the hyperelliptic model of a modular curve, and check the cusp forms that
    belong to its coordinates.
    """
    C, T = G.hyperelliptic_model(transformation=True)
    check_transformation(G, C, T)
    return C


def check_transformation(G, C, T):
    """
    Check that w_i*dq/q = x^i*dx/(2*y + h(x)) on the curve y^2 + h(x)*y = f(x), where w_i
    is the cusp form that is given by the row number i of T.
    """
    assert T.det() != 0
    g = G.genus()
    d = 2*g + 2
    # this precision is sufficient for a proof, see modsym_gl2.curve._relations
    w = T * vector(CuspForms(G, 2).q_expansion_basis(d*(2*g - 1) + 1))
    assert all(w[0]*w[i + 1] == w[1]*w[i] for i in range(g - 1))
    # x = w_1/w_0 and 2*y + h(x) = z/w_0^3
    q = w[0].parent().gen()
    z = q * (w[0]*w[1].derivative() - w[0].derivative()*w[1])
    f, h = C.hyperelliptic_polynomials()
    F = 4*f + h**2
    assert z**2 * w[0]**(d - 6) == sum(F[i] * w[1]**i * w[0]**(d - i) for i in range(d + 1))


@pytest.mark.parametrize("G", [Gamma_ns_plus(16), Gamma_ns_plus(7).intersection(Gamma0(2)),
                               GammaG(Gamma0(22)), GammaG(Gamma0(23)), GammaG(Gamma0(26)), GammaG(Gamma0(28)),
                               GammaG(Gamma0(37)), GammaG(Gamma0(50)), GammaG(Gamma1(13)), GammaG(Gamma1(16)),
                               GammaG(Gamma1(18))], ids=str)
def test_genus_two(G):
    C = hyperelliptic_model(G)
    assert C == G.hyperelliptic_model()
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    assert C.genus() == 2
    for p in (3, 5, 7, 11, 13, 17):
        if G.level() % p:
            D = C.change_ring(GF(p))
            assert D.genus() == 2
            assert D.count_points(1)[0] == p + 1 - S.hecke_matrix(p).trace()
            f = D.frobenius_polynomial()
            t = S.hecke_matrix(p)
            assert -f[3] == t.trace()
            if all(G.gl2_contains([d, 0, 0, d]) for d in G.level().coprime_integers(G.level())):
                # there are no diamond operators, so f(x) = x^2*g(x + p/x), where
                # g is the characteristic polynomial of T_p
                assert f[2] == t.det() + 2*p


def bad_primes(C):
    """
    Return the prime numbers that divide the discriminant of a hyperelliptic curve.
    """
    return ZZ(pari(C.hyperelliptic_polynomials()).hyperelldisc()).prime_divisors()


@pytest.mark.parametrize("N", [30, 31, 33, 35, 39, 40, 41, 46, 47, 48, 59, 71])
def test_hyperelliptic(N):
    """
    Ogg's list of the hyperelliptic curves X_0(N) of genus at least three.
    """
    G = GammaG(Gamma0(N))
    if G.genus() < 3:
        return
    with pytest.raises(ValueError, match="hyperelliptic"):
        G.canonical_model()
    C = hyperelliptic_model(G)
    assert C.genus() == G.genus()
    # a modular curve has good reduction at the prime numbers that do not divide the level
    assert all(N % p == 0 for p in bad_primes(C))
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    for p in prime_range(3, 20):
        if N % p:
            assert C.change_ring(GF(p)).count_points(1)[0] == p + 1 - S.hecke_matrix(p).trace()


@pytest.mark.parametrize("N", [34, 38, 42, 43, 44, 45, 51, 52, 53, 55, 57, 61, 63, 64, 65])
def test_not_hyperelliptic(N):
    G = GammaG(Gamma0(N))
    X = G.canonical_model()
    assert X.ambient_space().base_ring() is QQ
    with pytest.raises(ValueError, match="not hyperelliptic"):
        G.hyperelliptic_model()


PLANE_MODELS = [(GammaG(Gamma0(38)), 5), (Gamma_ns(11), 6), (GammaG(Gamma1(17)), 6), (GammaG(Gamma0(51)), 6),
                (GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]), 6), (Gamma_ns_plus(17), 7)]


@pytest.mark.parametrize("G, degree", PLANE_MODELS, ids=str)
def test_plane_model(G, degree):
    """
    The plane model is birational to the modular curve: its coordinates are cusp
    forms, and it has the same genus, so the map from the modular curve to the plane
    model has degree one by the formula of Riemann and Hurwitz.
    """
    g = G.genus()
    X, T = G.plane_model(transformation=True)
    F, = X.defining_polynomials()
    assert F.is_homogeneous() and F.degree() == degree
    assert all(c in ZZ for c in F.coefficients()) and gcd(F.coefficients()) == 1
    factors = F.factor()
    assert len(factors) == 1 and factors[0][1] == 1
    assert Curve(X).genus() == g
    assert T.rank() == 3
    # this precision is sufficient for a proof, see modsym_gl2.curve._relations
    f = T * vector(CuspForms(G, 2).q_expansion_basis(degree*(2*g - 1) + 1))
    assert F(*f) == 0


@pytest.mark.parametrize("G", [GammaG(Gamma0(37)), GammaG(Gamma0(30)), Gamma_ns_plus(16)], ids=str)
def test_plane_model_hyperelliptic(G):
    X, T = G.plane_model('u,v,w', transformation=True)
    C, U = G.hyperelliptic_model(transformation=True)
    f, h = C.hyperelliptic_polynomials()
    F, = X.defining_polynomials()
    u, v, w = F.parent().gens()
    assert F(u, v, 1) == v**2 + h(u)*v - f(u)
    assert T == U
    assert Curve(X).genus() == G.genus()
    with pytest.raises(ValueError, match="hyperelliptic"):
        G.plane_model(maps=True)


@pytest.mark.parametrize("G", [GammaG(Gamma0(43)), Gamma_ns_plus(13), Gamma_S4(13)], ids=str)
def test_plane_model_genus_three(G):
    X, T = G.plane_model(transformation=True)
    Y, U = G.canonical_model('x,y,z', transformation=True)
    assert X == Y and T == U
    X, phi, psi = G.plane_model(maps=True)
    assert phi.defining_polynomials() == phi.domain().ambient_space().gens()
    assert psi.defining_polynomials() == X.ambient_space().gens()


def test_plane_model_points():
    """
    Plane models from given points: three rational points, a point in a relative number
    field, and no points at all. The q-expansions have coefficients in the cyclotomic
    field of order 17, so the relation is only checked with a small precision; see
    test_plane_model for a proof.
    """
    G = Gamma_ns_plus(17)
    g = G.genus()
    points = G.rational_points(10)
    K = QuadraticField(2, 's').extension(polygen(QQ)**2 - 3, 't')
    f = vector(CuspForms(G, 2).q_expansion_basis(30))
    for given in (points[:3], [[K(c) for c in points[0]], list(points[1]), list(points[2])], []):
        X, T = G.plane_model(transformation=True, points=given)
        F, = X.defining_polynomials()
        assert F.degree() <= 2*g - 2 - len(given) and Curve(X).genus() == g
        value = F(*(T * f))
        assert value == 0 and value.prec() >= 30
        if len(given) == 3 and given[0] in G.canonical_model():
            # the projection from the plane through three rational points
            assert F.degree() == 7
    with pytest.raises(ValueError, match="on the curve"):
        G.plane_model(points=[[1, 2, 3, 4, 5, 6]])


@pytest.mark.parametrize("G, degree", PLANE_MODELS, ids=str)
def test_plane_model_maps(G, degree):
    """
    The map from the canonical model to the plane model is the projection by the cusp
    forms of the coordinates. Its composition with the inverse map is the identity modulo
    the equations, in both orders. At the rational points and at the cusps of small
    degree, also at those where the linear forms of the projection vanish, the inverse
    map gives back the point, unless its image is a singular point of the plane model.
    """
    g = G.genus()
    X, T, phi, psi = G.plane_model(transformation=True, maps=True)
    C, U = G.canonical_model(transformation=True)
    assert phi.domain() == C and phi.codomain() is X and psi.domain() is X and psi.codomain() is phi.domain()
    x = vector(C.ambient_space().gens())
    u = vector(X.ambient_space().gens())
    forms = phi.defining_polynomials()
    L = matrix(QQ, [[f.monomial_coefficient(xi) for xi in x] for f in forms])
    assert all(f == L.row(j) * x for j, f in enumerate(forms))
    assert all(c in ZZ for c in L.list()) and gcd(L.list()) == 1
    assert matrix(QQ, [(L * U).list(), T.list()]).rank() == 1
    A = psi.defining_polynomials()
    F, = X.defining_polynomials()
    assert all(a.is_homogeneous() and a.degree() <= degree - 3 for a in A)
    coefficients = [c for a in A for c in a.coefficients()]
    assert all(c in ZZ for c in coefficients) and gcd(coefficients) == 1
    ideal = C.defining_ideal()
    B = [a(*forms) for a in A]
    assert all(ideal.reduce(B[i] * x[j] - B[j] * x[i]) == 0 for i in range(g) for j in range(i + 1, g))
    D = [f(*A) for f in forms]
    assert all((D[i] * u[j] - D[j] * u[i]) % F == 0 for i in range(3) for j in range(i + 1, 3))
    points = [list(P) for P in G.rational_points(5)]
    points += [c.coordinates() for c in HeegnerPoints(G).cusps() if c.degree() <= 4]
    for P in points:
        K = vector(P).base_ring().fraction_field()
        Q = phi(P)
        if any(F.derivative(v)(*Q) for v in u):
            assert psi(Q) == phi.domain()(K)(P)


def test_plane_model_maps_points():
    """
    The plane model of X_{D_10}(11) is the projection from points of degree two and four.
    The map to it and its inverse, at these points, which have coordinates in number fields:
    some of them are centres of the projection. The images are smooth points.
    """
    G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    X, phi, psi = G.plane_model(maps=True)
    C = phi.domain()
    F, = X.defining_polynomials()
    points = _known_points(G, C)
    assert sorted(Sequence(P, use_sage_types=True).universe().absolute_degree() for P in points) == [2]*5 + [4]*6
    assert any(all(f(*P) == 0 for f in phi.defining_polynomials()) for P in points)
    for P in points:
        K = Sequence(P, use_sage_types=True).universe().fraction_field()
        Q = phi(P)
        assert any(F.derivative(v)(*Q) for v in X.ambient_space().gens())
        assert psi(Q) == C(K)(P)


def closed_point(X, coordinates):
    """
    Return the closed point of a point with coordinates in QQ or in a number field.
    """
    K, c = _field_of_definition(list(coordinates))
    return ClosedPoint(X, c, None, K)


def singular_closed_points(X):
    """
    Return the singular points of a plane curve over QQ, one point of each closed point.
    """
    F, = X.defining_polynomials()
    R = F.parent()
    equations = [F] + [F.derivative(v) for v in R.gens()]
    return [closed_point(X, c) for chart in _charts(R.gens()) for c in _closed_points(R.ideal(equations + chart))]


def check_singular_points(f, genus):
    """
    Check the points above the singular points of the image of a birational map f from a
    smooth curve of the given genus to a plane curve. Each of them is mapped to the singular
    point, and their number is at least one and at most the multiplicity m, which is the
    number of tangents with multiplicities, with equality at an ordinary singular point.
    By the genus formula, the sum of m(m - 1)/2 over the singular points is at most the
    arithmetic genus minus the genus, with equality if they are all ordinary.
    """
    X = f.codomain()
    n = X.defining_polynomials()[0].degree()
    total = 0
    ordinary = True
    for Q in singular_closed_points(X):
        K = Q.field()
        Y = Curve(X) if K is QQ else Curve(X).change_ring(K)
        point = Y(list(Q.coordinates()))
        m = Y.multiplicity(point)
        fibre = f.inverse_image(Q)
        assert all(closed_point(X, f(P.coordinates())) == Q for P in fibre)
        degree = sum(P.degree() for P in fibre)
        assert degree % K.degree() == 0 and 1 <= degree // K.degree() <= m
        if Y.is_ordinary_singularity(point):
            assert degree == m * K.degree()
        else:
            ordinary = False
        total += K.degree() * m * (m - 1) // 2
    assert total <= (n - 1) * (n - 2) // 2 - genus
    assert total == (n - 1) * (n - 2) // 2 - genus or not ordinary


@pytest.mark.parametrize("G, degree", PLANE_MODELS, ids=str)
def test_plane_model_inverse_image(G, degree):
    """
    The points of the canonical model above the singular points of the plane model, see
    check_singular_points; the inverse map is not defined at the singular points. At the
    rational points and at the cusps of small degree, the inverse image of the image
    contains the closed point, and it consists only of this point if the image is smooth.
    The rational preimages of the image contain the rational points.
    """
    X, phi, psi = G.plane_model(maps=True)
    C = phi.domain()
    F, = X.defining_polynomials()
    check_singular_points(phi, G.genus())
    for Q in singular_closed_points(X):
        assert all(psi.inverse_image(P) == [] for P in phi.inverse_image(Q))
    points = [list(P) for P in G.rational_points(5)]
    points += [c.coordinates() for c in HeegnerPoints(G).cusps() if c.degree() <= 4]
    for P in points:
        Q = phi(P)
        fibre = phi.inverse_image(Q)
        assert closed_point(C, P) in fibre
        if any(F.derivative(v)(*Q) for v in X.ambient_space().gens()):
            assert fibre == [closed_point(C, P)]
            assert psi.inverse_image(P) == [closed_point(X, Q)]
        if all(a in QQ for a in P):
            assert C(P) in phi.rational_preimages(Q)


@pytest.mark.parametrize("G", [GammaG(Gamma0(38)), GammaG(Gamma0(51)), GammaG(Gamma1(17)), Gamma_ns_plus(17)], ids=str)
def test_plane_model_rational_preimages(G):
    """
    The rational points of the canonical model are the rational preimages of the rational
    points of the plane model, also of the singular ones. These curves have only finitely
    many rational points, and they have small height.
    """
    X, phi, psi = G.plane_model(maps=True)
    points = [P for Q in padic_points(X, 20) for P in phi.rational_preimages(Q)]
    assert len(points) == len(set(points))
    assert sorted(points) == sorted(G.rational_points(20))


def test_inverse_image_input():
    """
    The points of the canonical model of X_0(38) above the two nodes of the plane model,
    which are conjugate over QQ(sqrt(-3)), given in several ways: the two points above
    one node are conjugate over a quadratic extension of QQ(sqrt(-3)).
    """
    G = GammaG(Gamma0(38))
    X, phi, psi = G.plane_model(maps=True)
    Q, = singular_closed_points(X)
    fibre = phi.inverse_image(Q)
    assert [P.degree() for P in fibre] == [4]
    K = Q.field()
    c = list(Q.coordinates())
    L = K.extension(polygen(K)**2 - 3, 'b')
    nodes = Curve(X).singular_points(QQbar)
    assert len(nodes) == 2
    for point in [Q, c, [2 * a for a in c], X(K)(c), [L(a) for a in c], nodes[0]]:
        assert phi.inverse_image(point) == fibre
    assert phi.rational_preimages(Q) == [] and phi.rational_preimages(X(K)(c)) == []
    above = phi.rational_preimages(nodes[1])
    assert len(above) == 2 and all(tuple(phi(P)) == tuple(nodes[1]) for P in above)
    with pytest.raises(ValueError, match="singular point"):
        psi(nodes[0])
    with pytest.raises(ValueError, match="not on the codomain"):
        phi.inverse_image([1, 2, 3])


def test_inverse_image_large_degree():
    """
    The plane model of X_ns(13), of degree 8, has a rational node and 12 conjugate nodes,
    whose field is given by a polynomial with very large coefficients. Above them is a closed
    point of degree 24 of the canonical model; the computation with a generator of this
    field did not finish in 9 minutes, and over QQ it takes less than a minute.
    """
    G = Gamma_ns(13)
    X, phi, psi = G.plane_model(maps=True)
    nodes = singular_closed_points(X)
    assert sorted(Q.degree() for Q in nodes) == [1, 12]
    Q = max(nodes, key=lambda Q: Q.degree())
    assert max(abs(c) for c in Q.field().defining_polynomial().coefficients()) > 10**60
    P, = phi.inverse_image(Q)
    assert P.degree() == 24
    # the image is a singular point; we do not compare closed points, which needs the
    # embeddings of the field of Q into itself, and this is slow for this large polynomial
    F, = X.defining_polynomials()
    image = list(phi(P.coordinates()))
    assert all(not E(*image) for E in [F] + [F.derivative(v) for v in F.parent().gens()])


def rational_normal_curve(rng, n):
    """
    Return a random projective transformation A, and the equations of the image of the
    rational normal curve t -> (1 : t : ... : t^n) under A.
    """
    while True:
        A = matrix(QQ, n + 1, n + 1, [rng.randint(-2, 2) for _ in range((n + 1)**2)])
        if A.det():
            break
    R = PolynomialRing(QQ, 'x', n + 1)
    y = A.inverse() * vector(R.gens())
    return A, matrix(R, [list(y[:-1]), list(y[1:])]).minors(2)


def test_vanishing_conditions():
    """
    The linear form c*x vanishes to order m at the point A*(1, a, ..., a^n) of the
    curve t -> A*(1, t, ..., t^n), and at its conjugates, if and only if the polynomial
    sum_i (A^T c)_i t^i is divisible by the m-th power of the minimal polynomial of a.
    It vanishes to order m at the point A*(0, ..., 0, 1), for t = infinity, if and only
    if the coefficients of t^n, ..., t^(n - m + 1) are zero.
    """
    rng = Random(1)
    t = polygen(QQ, 't')
    for _ in range(40):
        n = rng.randint(3, 5)
        A, equations = rational_normal_curve(rng, n)
        r = rng.choice([0, 1, 1, 2, 2, 3])
        m = rng.randint(1, 3)
        if r == 0:
            point = A.column(n)
            V = matrix(QQ, [[int(i == n - j) for i in range(n + 1)] for j in range(m)]).right_kernel()
        else:
            while True:
                mu = t**r + sum(rng.randint(-3, 3) * t**i for i in range(r))
                if mu.is_irreducible():
                    break
            a = NumberField(mu, 'a').gen() if r > 1 else -mu[0]
            point = A * vector([a**i for i in range(n + 1)])
            V = matrix(QQ, [(t**i % mu**m).padded_list(r*m) for i in range(n + 1)]).transpose().right_kernel()
        conditions = _vanishing_conditions(equations, list(point), m)
        assert conditions.nrows() == m * max(r, 1)
        assert conditions.right_kernel() == (V.basis_matrix() * A.inverse()).row_space()


def test_base_degree():
    """
    The common zeros of linear forms on the curve t -> A*(1, t, ..., t^n) are the
    common zeros of polynomials of degree at most n, and the point t = infinity if
    their degrees are smaller than n.
    """
    rng = Random(2)
    t = polygen(QQ, 't')
    for _ in range(40):
        n = rng.randint(3, 5)
        A, equations = rational_normal_curve(rng, n)
        e = rng.randint(0, n - 1)
        h = prod(t - rng.randint(-2, 2) for _ in range(e))
        polynomials = []
        while len(polynomials) < rng.randint(1, 3):
            q = sum(rng.randint(-3, 3) * t**i for i in range(rng.randint(0, n - e) + 1))
            if q:
                polynomials.append(h * q)
        expected = gcd(polynomials).degree() + min(n - p.degree() for p in polynomials)
        x = vector(equations[0].parent().gens())
        forms = [(A.transpose().inverse() * vector(QQ, p.padded_list(n + 1))) * x for p in polynomials]
        assert _base_degree(equations[0].parent().ideal(equations), forms) == expected


def test_curve_morphism():
    """
    On the curve t -> A*(1, t, ..., t^n), polynomials p_i(t) of degree at most n are
    given by linear forms. At a common zero a of the polynomials the linear forms
    vanish, and the image of the point is given by the values at a of the polynomials
    p_i/gcd(p_0, p_1, ...). At t = infinity it is given by their coefficients of t^d,
    where d is the largest of their degrees, if it is smaller than n.
    """
    rng = Random(3)
    t = polygen(QQ, 't')
    for _ in range(30):
        n = rng.randint(3, 5)
        A, equations = rational_normal_curve(rng, n)
        C = ProjectiveSpace(n, QQ, 'x').subscheme(equations)
        r = rng.choice([0, 1, 1, 2, 3])
        e = rng.randint(1, n // max(r, 1))
        polynomials = []
        while len(polynomials) < rng.randint(2, 3):
            q = sum(rng.randint(-3, 3) * t**i for i in range(rng.randint(1, n) if r == 0 else n - r*e + 1))
            if q:
                polynomials.append(q)
        if r == 0:
            K = QQ
            point = A.column(n)
            d = max(p.degree() for p in polynomials)
            expected = [p[d] for p in polynomials]
        else:
            while True:
                mu = t**r + sum(rng.randint(-3, 3) * t**i for i in range(r))
                if mu.is_irreducible():
                    break
            polynomials = [mu**e * q for q in polynomials]
            K = NumberField(mu, 'a') if r > 1 else QQ
            a = K.gen() if r > 1 else -mu[0]
            point = A * vector([a**i for i in range(n + 1)])
            h = gcd(polynomials)
            expected = [(p // h)(a) for p in polynomials]
        x = vector(C.ambient_space().gens())
        forms = [(A.transpose().inverse() * vector(QQ, p.padded_list(n + 1))) * x for p in polynomials]
        f = CurveMorphism(C.Hom(ProjectiveSpace(QQ, len(forms) - 1)), forms)
        assert all(form(*point) == 0 for form in forms)
        assert f(list(point)) == f.codomain()(K)(expected)
    # the map t -> t on the twisted cubic, at a point over a relative number field
    K = QuadraticField(3, 's').extension(t**2 - 2, 'a')
    a = K.gen()
    x = ProjectiveSpace(3, QQ, 'x').gens()
    C = ProjectiveSpace(3, QQ, 'x').subscheme(matrix([x[:3], x[1:]]).minors(2))
    f = CurveMorphism(C.Hom(ProjectiveSpace(QQ, 1)), [x[2] - 2*x[0], x[3] - 2*x[1]])
    assert f([1, a, 2, 2*a]) == f.codomain()(K)([1, a])
    # a point where the polynomials vanish, with coordinates in fields that are not number fields
    s = QQbar(2).sqrt()
    assert f([1, s, 2, 2*s]) == f.codomain()(QQbar)([s/2, 1]) and f([1, -s, 2, -2*s]) == f.codomain()(QQbar)([-s/2, 1])
    assert f([AA(1), AA(2).sqrt(), 2, 2*AA(2).sqrt()]) == f.codomain()(AA)([AA(2).sqrt()/2, 1])
    g = CurveMorphism(C.Hom(ProjectiveSpace(QQ, 2)), [x[0], x[1], x[2]])
    assert g([QQbar(0), 0, 0, 1]) == g.codomain()(QQbar)([0, 0, 1])
    with pytest.raises(ValueError, match="not exact"):
        g([RR(0), RR(0), RR(0), RR(1)])
    # at a point where the polynomials do not vanish, inexact coordinates are fine
    assert g([RR(1), RR(2), RR(4), RR(8)]) == g.codomain()(RR)([RR(1)/4, RR(1)/2, 1])


def plane_image(C, forms):
    """
    Return the image of a curve under a projection to the plane given by linear forms.
    """
    n = C.ambient_space().dimension()
    R = PolynomialRing(QQ, [f'x{i}' for i in range(n + 1)] + ['y0', 'y1', 'y2'])
    x, y = R.gens()[:n + 1], R.gens()[n + 1:]
    ideal = R.ideal([e(*x) for e in C.defining_polynomials()] + [y[i] - f(*x) for i, f in enumerate(forms)])
    F, = ideal.elimination_ideal(x).gens()
    P2 = ProjectiveSpace(QQ, 2, 'y')
    return P2.subscheme([F(*([0] * (n + 1) + list(P2.gens())))])


def test_curve_morphism_inverse_image():
    """
    Projections of the curve t -> A*(1, t, ..., t^n) to the plane, given by polynomials
    p_0, p_1, p_2 of degree at most n with a common factor h of degree r, which vanishes at
    the base points. If the image has degree n - r, then the projection is birational onto
    it, and we check the points above its singular points, see check_singular_points. The
    points over QQ and over a quadratic field, the point t = infinity and the base points
    are in the inverse images of their images, and in their rational preimages. The same
    map, given by the polynomials multiplied by a linear form, has the same inverse images.
    """
    rng = Random(4)
    t = polygen(QQ, 't')

    def irreducible(r):
        while True:
            mu = t**r + sum(rng.randint(-3, 3) * t**i for i in range(r))
            if r == 0 or mu.is_irreducible():
                return mu

    tested = 0
    while tested < 25:
        n = rng.randint(3, 5)
        A, equations = rational_normal_curve(rng, n)
        C = ProjectiveSpace(n, QQ, 'x').subscheme(equations)
        r = rng.choice([0, 1, 1, 2])
        h = irreducible(r)
        polynomials = [h * sum(rng.randint(-3, 3) * t**i for i in range(n - r + 1)) for _ in range(3)]
        if matrix(QQ, [p.padded_list(n + 1) for p in polynomials]).rank() < 3:
            continue
        x = vector(C.ambient_space().gens())
        forms = [(A.transpose().inverse() * vector(QQ, p.padded_list(n + 1))) * x for p in polynomials]
        Y = plane_image(C, forms)
        if Y.defining_polynomials()[0].degree() != n - r:
            continue
        tested += 1
        f = CurveMorphism(C.Hom(Y), forms)
        check_singular_points(f, 0)
        K = NumberField(irreducible(2), 'b')
        values = rng.sample(range(-5, 6), 2) + [K.gen()]
        if r:
            values.append(NumberField(h, 'a').gen() if r > 1 else -h[0])
        points = [A.column(n)] + [A * vector([a**i for i in range(n + 1)]) for a in values]
        images = [f(list(P)) for P in points]
        for P, Q in zip(points, images):
            assert closed_point(C, P) in f.inverse_image(Q)
            L = P.base_ring().fraction_field()
            assert C(L)(list(P)) in f.rational_preimages(Q)
        if tested <= 8:
            # the same map, given by polynomials of degree two with more base points
            ell = x[0] + sum(rng.randint(-2, 2) * v for v in x[1:])
            g = CurveMorphism(C.Hom(Y), [ell * F for F in forms])
            limits = [image for _, image in g._base_points() if image is not None]
            assert len(limits) >= 1
            for Q in images + singular_closed_points(Y) + limits:
                fibre = f.inverse_image(Q)
                assert len(g.inverse_image(Q)) == len(fibre) and all(P in fibre for P in g.inverse_image(Q))
            for Q in images:
                above = f.rational_preimages(Q)
                assert len(g.rational_preimages(Q)) == len(above) and set(g.rational_preimages(Q)) == set(above)
