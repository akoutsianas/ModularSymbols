"""
Tests for the equations of modular curves. The number of points modulo a prime
number is compared with the trace of the Hecke operator on modular symbols.
"""

import itertools

import numpy as np
import pytest
from sage.all import GF, QQ, ZZ, Curve, Gamma0, Gamma1, diagonal_matrix, matrix, pari, prime_range, vector

from modsym_gl2.all import (CuspForms, GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus,
                            ModularSymbols)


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
