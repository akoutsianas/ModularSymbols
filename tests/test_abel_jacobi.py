"""
Tests for the Abel-Jacobi map of modular curves.

By the theorem of Abel, the divisors of rational functions on the models must be mapped to zero. The
functions are quotients of linear forms on plane quartics, and the functions (x - a*z)/z on
hyperelliptic curves; their divisors contain closed points of degree two and four. The relations that
LLL finds between the rational points of X_ns+(13) must hold in the groups J(F_p), the torsion divisors
must have the orders of mordell_weil_torsion and of the theorem of Ogg, and there must be no other
relations with the divisors of mordell_weil_subgroup.

The images of points of the upper half plane are compared with the integrals of the Fourier expansions
at the cusp at infinity, and they must not change under the generators of Gamma_G. The cusps of the
model must be mapped to the images of the cusps of Gamma_G.
"""

import pytest
from sage.all import QQ, ZZ, ComplexField, Cusp, Gamma0, NumberField, PolynomialRing, QQbar, QuadraticField, RealField, matrix, oo, pari, vector

from modsym_gl2.abel_jacobi import _manin_matrices, _reduce, _tau
from modsym_gl2.all import GammaG, Gamma_ns_plus, Gamma_sp_plus
from modsym_gl2.jacobian import JacobianModP

X0 = {N: GammaG(Gamma0(N)) for N in (37, 43)}
NS13, SP11 = Gamma_ns_plus(13), Gamma_sp_plus(11)

# exact points of the upper half plane
i = QuadraticField(-1, 'i').gen()


def is_zero(x, error=1e-12):
    return all(abs(a) < error for a in x)


def closed_points(form, point):
    """
    Return the divisor of the zeros of a binary form, as a list of pairs of a multiplicity and the
    coordinates of a closed point. The function point returns the coordinates for a root (u : v).
    """
    u, v = form.parent().gens()
    t = PolynomialRing(QQ, 't').gen()
    result = []
    for p, e in form.factor():
        if p.degree() == 1:
            result.append((e, point(p.monomial_coefficient(v), -p.monomial_coefficient(u))))
        else:
            K = NumberField(p(t, 1).monic(), 'a')
            result.append((e, point(K.gen(), K.one())))
    return result


def line_divisor(G, L):
    "Return the divisor of the zeros of the linear form with the coefficients L on a plane quartic."
    F, = G.canonical_model().defining_polynomials()
    p, q = matrix(QQ, [L]).right_kernel_matrix().rows()
    u, v = PolynomialRing(QQ, 'u, v').gens()
    return closed_points(F(*(u*p + v*q)), lambda a, b: list(a*p + b*q))


def fiber_divisor(G, x, z):
    "Return the divisor of the points (x : y : z) on a hyperelliptic model, for fixed x and z."
    f, h = G.hyperelliptic_model().hyperelliptic_polynomials()
    g = G.genus()
    F = sum(c * x**k * z**(2*g + 2 - k) for k, c in enumerate(f.list()))
    H = sum(c * x**k * z**(g + 1 - k) for k, c in enumerate(h.list()))
    y, w = PolynomialRing(QQ, 'y, w').gens()

    def point(a, b):
        K = (a / b).parent()
        return [K(x), a / b, K(z)]
    return closed_points(y**2 + H*y*w - F*w**2, point)


def difference(D, E):
    return D + [(-n, P) for n, P in E]


def lattice_coordinates(P, z):
    "Return the real vector x with z = P*x."
    M = matrix([[a.real() for a in row] for row in P.rows()] + [[a.imag() for a in row] for row in P.rows()])
    return M.solve_right(vector([a.real() for a in z] + [a.imag() for a in z]))


###############################################################################
# the theorem of Abel
###############################################################################

@pytest.mark.parametrize("G, forms", [(X0[43], [(1, 0, 0), (0, 0, 1), (1, 2, -3)]),
                                      (NS13, [(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 2)])], ids=["X0(43)", "ns13"])
def test_abel_quartic(G, forms):
    "The divisors of the quotients of linear forms on a plane quartic are mapped to zero."
    A = G.abel_jacobi_map()
    L, *others = [line_divisor(G, form) for form in forms]
    degrees = set()
    for M in others:
        degrees.update(P[0].parent().degree() for _, P in M)
        assert is_zero(A.coordinates(difference(M, L)), 1e-20)
    # the divisors contain closed points of higher degree
    assert max(degrees) > 1


@pytest.mark.parametrize("G", [X0[37], SP11], ids=["X0(37)", "sp11"])
def test_abel_hyperelliptic(G):
    "The divisors of the functions (x - a*z)/z on a hyperelliptic curve are mapped to zero."
    A = G.abel_jacobi_map()
    infinity = fiber_divisor(G, 1, 0)
    for a in (0, 1, -2, QQ((1, 2))):
        assert is_zero(A.coordinates(difference(fiber_divisor(G, a, 1), infinity)), 1e-20)


###############################################################################
# relations
###############################################################################

def check_modulo_p(G, divisors, R, primes):
    "Check that the relations in the rows of R hold in the groups J(F_p)."
    for p in primes:
        J = JacobianModP(G, p)
        classes = [J.divisor_class(D) for D in divisors]
        for r in R.rows():
            x = J.zero()
            for n, y in zip(r, classes):
                x = J.add(x, J.multiple(n, y))
            assert x == J.zero()


def test_relations_modulo_p():
    """
    The seven rational points of X_ns+(13) give six divisors of degree zero, which generate a
    subgroup of rank three of J(Q). So their lattice of relations has rank three, and it is saturated,
    since J(Q) has no torsion. The relations must hold in the groups J(F_p).
    """
    G = NS13
    points = [G._mordell_weil()._closed_point(P)
              for P in ([1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [-1, 1, 0], [1, 0, 0], [QQ((2, 3)), 1, 1])]
    E = [[(1, P), (-1, points[0])] for P in points[1:]]
    R = G.abel_jacobi_map().relations(E)
    assert R.nrows() == 3 and R.elementary_divisors() == [1, 1, 1]
    check_modulo_p(G, E, R, [3, 5])


def test_elliptic_points():
    """
    The closed points of degree two of X_0(37) with complex multiplication by the orders of the
    discriminants -3, -4, -12 and -27, minus the one of the discriminant -16 at infinity, give four
    divisors in J(Q), which has rank one. The first two points lie above j = 0 and j = 1728, where
    the coordinates of the points above j are computed with derivatives.
    """
    G = X0[37]
    P = {D: G.heegner_points(D)[0] for D in (-3, -4, -12, -16, -27)}
    assert [G.j_map()(P[D]) for D in (-3, -4)] == [0, 1728]
    E = [[(1, P[D]), (-1, P[-16])] for D in (-3, -4, -12, -27)]
    R = G.abel_jacobi_map().relations(E)
    assert R.nrows() == 3
    check_modulo_p(G, E, R, [5, 7])


@pytest.mark.parametrize("G, rank, orders", [(X0[37], 1, [3]), (X0[43], 1, [7]), (SP11, 1, [5]), (NS13, 3, [])],
                         ids=["X0(37)", "X0(43)", "sp11", "ns13"])
def test_mordell_weil(G, rank, orders):
    """
    The divisors of mordell_weil_subgroup and mordell_weil_torsion generate a subgroup of finite index
    of J(Q), so their relations are those of the torsion divisors.
    """
    E = G.mordell_weil_subgroup()
    T = G.mordell_weil_torsion()
    assert len(E) == rank and [n for n, _ in T] == orders
    R = G.abel_jacobi_map().relations(E + [D for _, D in T])
    assert R == matrix(ZZ, len(T), rank + len(T), lambda k, j: orders[k] if j == rank + k else 0)


@pytest.mark.parametrize("N", [37, 43])
def test_ogg(N):
    "The divisor (0) - (oo) of X_0(N) has the order of the numerator of (N - 1)/12, by the theorem of Ogg."
    A = X0[N].abel_jacobi_map()
    assert A.relations([[(1, Cusp(0)), (-1, Cusp(oo))]]) == matrix(ZZ, [[QQ((N - 1, 12)).numerator()]])


def test_multiples():
    "The relations between multiples of divisors."
    G = X0[43]
    A = G.abel_jacobi_map()
    (_, D), = G.mordell_weil_torsion()
    E, = G.mordell_weil_subgroup()
    # a + 2b + 3c is divisible by 7
    assert A.relations([D, [(2*n, P) for n, P in D], [(3*n, P) for n, P in D]]) == matrix(ZZ, [[1, 0, 2], [0, 1, 4],
                                                                                               [0, 0, 7]])
    assert A.relations([E, [(2*n, P) for n, P in E], D]) == matrix(ZZ, [[2, -1, 0], [0, 0, 7]])
    # a relation with a larger coefficient
    assert A.relations([E, [(30*n, P) for n, P in E]]) == matrix(ZZ, [[30, -1]])
    assert A.relations([]) == matrix(ZZ, 0, 0)


###############################################################################
# points of the upper half plane and cusps
###############################################################################

@pytest.mark.parametrize("G, tau", [(X0[43], (3 + 4*i) / 10), (SP11, (1 + 20*i) / 10), (NS13, (-2 + 25*i) / 10)],
                         ids=["X0(43)", "sp11", "ns13"])
def test_fourier_expansion(G, tau):
    """
    The integral from oo to tau along a vertical path is the sum of b_n/n*q^n, where f = sum b_n q^n is
    the Fourier expansion at the cusp at infinity. It differs from the image of tau by a period.
    """
    A = G.abel_jacobi_map()
    K = ComplexField(100)
    h = G.cusp_width(Cusp(oo))
    q = (2 * K.pi() * K.gen() * K(tau) / h).exp()
    # the terms are smaller than 2^-80
    n = (80 / -abs(q).log2()).ceil() + 10
    expansions = [w.q_expansion(n) for w in G.holomorphic_differentials().basis()]
    F = expansions[0].base_ring()
    zeta = K(1) if F is QQ else K.zeta(F.gen().multiplicative_order())
    z = vector(K, [sum(sum(b * zeta**j for j, b in enumerate(f[m].list())) / m * q**m for m in range(1, n))
                   for f in expansions])
    x = lattice_coordinates(A.period_matrix(), A(tau).change_ring(K) - z)
    assert is_zero([a - a.round() for a in x])


@pytest.mark.parametrize("G", [X0[43], SP11, NS13], ids=["X0(43)", "sp11", "ns13"])
def test_invariance(G):
    """
    The images of tau and g*tau are equal for the generators g of Gamma_G, and those of the cusps oo and
    g(oo).
    """
    A = G.abel_jacobi_map()
    tau = (1 + 3*i) / 10
    for g in G.gens():
        a, b, c, d = g.a(), g.b(), g.c(), g.d()
        assert is_zero(A.coordinates([(1, (a*tau + b) / (c*tau + d)), (-1, tau)]))
        assert is_zero(A.coordinates(Cusp(a, c)), 1e-20)


@pytest.mark.parametrize("G", [X0[43], SP11, NS13], ids=["X0(43)", "sp11", "ns13"])
def test_cusps(G):
    "The sum of the cusps of the model is mapped to the sum of the images of the cusps of Gamma_G."
    A = G.abel_jacobi_map()
    cusps = G._heegner().cusps()
    assert sum(P.degree() for P in cusps) == len(G.cusps())
    assert is_zero(A.coordinates([(1, P) for P in cusps] + [(-1, c) for c in G.cusps()]), 1e-20)


def test_precision():
    "The images and their coordinates with 53 and 100 bits of precision."
    G = X0[43]
    D = [(1, [QQ((-3, 2)), 1, 1]), (-1, Cusp(QQ((2, 7)))), (2, (1 + 3*i) / 10)]
    A, B = G.abel_jacobi_map(), G.abel_jacobi_map(100)
    assert A is G.abel_jacobi_map(53) and A.precision() == 53 and B.precision() == 100
    z, w = A(D), B(D)
    assert z.base_ring() is ComplexField(53) and w.base_ring() is ComplexField(100)
    assert all(abs(a - b) < 2**-50 * (1 + abs(b)) for a, b in zip(z, w))
    x, y = A.coordinates(D), B.coordinates(D)
    assert x.base_ring() is RealField(53) and y.base_ring() is RealField(100)
    assert all(abs(a - b) < 2**-48 for a, b in zip(x, y))
    assert A.period_matrix() == G.period_matrix() and B.period_matrix() == G.period_matrix(100)


def test_errors():
    G = SP11
    for prec in (0, -53):
        with pytest.raises(ValueError, match="the precision must be positive"):
            G.abel_jacobi_map(prec)
    with pytest.raises(ValueError, match="the genus of the modular curve must be at least 2"):
        Gamma_ns_plus(11).abel_jacobi_map()
    with pytest.raises(ValueError, match="the determinants of G must be all units"):
        GammaG(7, [[-1, 0, 0, -1]]).abel_jacobi_map()
    A = G.abel_jacobi_map()
    for tau in (1 - i, QQ((1, 2)) + 0*i, ComplexField(53)(1, -1)):
        with pytest.raises(ValueError, match="the point is not in the upper half plane"):
            A(tau)
    with pytest.raises(ValueError, match="the point is not on the model of the modular curve"):
        A([1, 2, 3])
    with pytest.raises(ValueError, match="the point is not on the model of the modular curve"):
        A(NS13.heegner_points(-7)[0])
    with pytest.raises(TypeError, match="is not a point of the modular curve"):
        A("x")


###############################################################################
# auxiliary functions
###############################################################################

def test_reduce():
    "The matrix gamma is in SL_2(Z), and gamma^-1 z is in the fundamental domain."
    K = ComplexField(100)
    for z in (K(3.2, 0.01), K(-7.4, 0.003), K(0.5, 0.9), K(-0.2, 5), K(0.1234, 0.0005)):
        (a, b, c, d), w = _reduce(z)
        assert a*d - b*c == 1 and abs((a*w + b) / (c*w + d) - z) < 2**-80
        assert -0.5 <= w.real() < 0.5 and w.norm() >= 1


def test_tau():
    "The points with given j-invariants, compared with the j-function of PARI."
    K = ComplexField(200)
    for tau in (K(-0.3, 1.1), K(0.45, 0.9), K(0, 3), K(-0.5, 1.5), K(0.2, 7), K(0.3, 0.2)):
        _, w = _reduce(tau)
        assert abs(_tau(K(pari.ellj(tau)), None, 100) - w) < 2**-90
    assert _tau(QQbar(0), 0, 100) == (-1 + ComplexField(100)(-3).sqrt()) / 2
    assert _tau(QQbar(1728), 1728, 100) == ComplexField(100).gen()


def test_manin_matrices():
    "The matrices g_k with {oo, a/c} = sum_k g_k{0, oo} form a path from oo to a/c."
    for a, c in [(5, 7), (-31, 17), (1, 1), (0, 1), (100, -37), (13, 1), (1, 0)]:
        cusps = [Cusp(oo)]
        for x, y, z, w in _manin_matrices(a, c):
            assert x*w - y*z == 1 and Cusp(y, w) == cusps[-1]
            cusps.append(Cusp(x, z))
        assert cusps[-1] == Cusp(a, c)
