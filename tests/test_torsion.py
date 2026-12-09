"""
Tests for the torsion subgroups of Jacobians of modular curves.
"""

from itertools import combinations, product

import pytest
from sage.all import QQ, ZZ, Gamma0, Gamma1, HyperellipticCurve, PolynomialRing, prod

from modsym_gl2.all import GammaG, Gamma_ns_plus, Gamma_sp_plus
from modsym_gl2.jacobian import JacobianModP, frobenius_polynomial
from modsym_gl2.mordell_weil import PrimaryPart
from modsym_gl2.torsion import two_torsion_rank

# The modular curve X_D10(11) of genus six.
D10 = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])


def invariants(G):
    return [n for n, _ in G.mordell_weil_torsion()]


def check_divisors(G, group):
    """
    Check that the divisors have degree zero, and that their supports consist of cusps.
    """
    cusps = G._heegner().cusps()
    for _, D in group:
        assert sum(m * P.degree() for m, P in D) == 0
        assert all(P in cusps for _, P in D)


###############################################################################
# theorems
###############################################################################

@pytest.mark.parametrize("N", [23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73])
def test_mazur(N):
    # Ogg: the order of the class of the difference of the two cusps of X_0(N) is the
    # numerator of (N - 1)/12. Mazur: this class generates the torsion subgroup.
    G = GammaG(Gamma0(N))
    T = G.mordell_weil_torsion()
    assert [n for n, _ in T] == [(QQ(N - 1) / 12).numerator()]
    (_, D), = T
    assert sorted(m for m, _ in D) == [-1, 1]
    assert all(P.degree() == 1 for _, P in D)
    check_divisors(G, T)


def test_mazur_tate():
    # the torsion subgroup of J_1(13)(Q) is cyclic of order 19
    assert invariants(GammaG(Gamma1(13))) == [19]


###############################################################################
# results that are proved by the package
###############################################################################

PROVED = [(D10, [5, 5]),
          (Gamma_sp_plus(11), [5]),
          (Gamma_ns_plus(13), []),
          (GammaG(Gamma1(16)), [2, 10]),
          (GammaG(Gamma1(17)), [584]),
          (GammaG(Gamma1(18)), [21]),
          (GammaG(Gamma1(20)), [60]),
          (GammaG(Gamma0(22)), [5, 5]),
          (GammaG(Gamma0(26)), [21]),
          (GammaG(Gamma0(28)), [6, 6]),
          (GammaG(Gamma0(30)), [2, 4, 24]),
          (GammaG(Gamma0(35)), [2, 24]),
          (GammaG(Gamma0(38)), [3, 45]),
          (GammaG(Gamma0(40)), [12, 12]),
          (GammaG(Gamma0(44)), [5, 5, 15]),
          (GammaG(Gamma0(46)), [11, 22]),
          (GammaG(Gamma0(48)), [4, 4, 8]),
          (GammaG(Gamma0(50)), [15])]


@pytest.mark.parametrize("G, expected", PROVED)
def test_proved(G, expected):
    T = G.mordell_weil_torsion()
    assert [n for n, _ in T] == expected
    check_divisors(G, T)


# The 2-primary parts (the 3-primary part for X_0(54)) cannot be determined with the
# groups J(F_p).
UNDECIDED = [(GammaG(Gamma0(33)), [10, 10]),
             (GammaG(Gamma0(39)), [2, 28]),
             (GammaG(Gamma0(45)), [2, 4, 8]),
             (GammaG(Gamma0(54)), [3, 3, 9])]


@pytest.mark.parametrize("G, expected", UNDECIDED)
def test_undecided(G, expected):
    C = G.rational_cuspidal_divisor_class_group()
    assert [n for n, _ in C] == expected
    check_divisors(G, C)
    assert G._torsion().multiple_of_order() % prod(expected) == 0
    with pytest.raises(RuntimeError, match="could not be determined"):
        G.mordell_weil_torsion()


###############################################################################
# the arithmetic modulo prime numbers
###############################################################################

@pytest.mark.parametrize("G, primes", [(D10, [3, 7]), (GammaG(Gamma0(30)), [7, 11]),
                                       (GammaG(Gamma1(17)), [3, 5])])
def test_cuspidal_divisors_modulo_p(G, primes):
    # The reduction map is injective on the torsion subgroup. So the classes of the
    # divisors modulo p generate a group with the same invariants.
    C = G.rational_cuspidal_divisor_class_group()
    divisors = [D for _, D in C]
    for p in primes:
        J = JacobianModP(G, p)
        assert [J.element_order(J.divisor_class(D)) for D in divisors] == [n for n, _ in C]
        for ell in prod(n for n, _ in C).prime_factors():
            R = PrimaryPart(J, ell).relations(divisors)
            assert [n for n in R.elementary_divisors() if n != 1] == [n.p_primary_part(ell) for n, _ in C
                                                                    if n % ell == 0]


@pytest.mark.parametrize("G, p", [(Gamma_sp_plus(11), 5), (Gamma_sp_plus(11), 13), (GammaG(Gamma1(13)), 3),
                                  (GammaG(Gamma0(30)), 7), (Gamma_ns_plus(13), 5), (D10, 3), (D10, 13)])
def test_closed_points(G, p):
    # compare the numbers of points with the characteristic polynomial of Frobenius
    J = JacobianModP(G, p)
    f = frobenius_polynomial(G, p)
    g = G.genus()
    assert f.degree() == 2*g and f[0] == p**g
    s1 = -f[2*g - 1]
    s2 = s1**2 - 2*f[2*g - 2]
    N1, N2 = p + 1 - s1, p**2 + 1 - s2
    assert len(list(J._closed_points(1))) == N1
    if J._hyperelliptic:
        assert len(list(J._closed_points(2))) == (N2 - N1) // 2
    assert f(1) == J.order()


###############################################################################
# the number of elements of order two of hyperelliptic Jacobians
###############################################################################

def two_torsion_rank_brute_force(ds, linear):
    """
    Return the logarithm to the base 2 of the order of J(Q)[2], where J is the Jacobian
    of the curve y^2 = x^linear * prod(x^2 - d).

    The Weierstrass points are counted directly. The element s of the Galois group acts
    on the square root of a squarefree integer d by the product of s[q] over the primes q
    that divide d, and s[-1] if d is negative.
    """
    def squarefree(d):
        return ZZ(d).squarefree_part() if d else ZZ.zero()

    primes = sorted({q for d in ds for q in ZZ(squarefree(d)).prime_factors()} | {-1})
    # the Weierstrass points; (i, e) is the point with x-coordinate e*sqrt(ds[i])
    W = [(i, e) for i in range(len(ds)) for e in (1, -1)]
    if linear:
        W += ['zero', 'infinity']

    def act(s, w):
        if isinstance(w, str):
            return w
        i, e = w
        d = squarefree(ds[i])
        if d.is_square():
            return w
        sign = prod(s[q] for q in ZZ(d).prime_factors()) * (s[-1] if d < 0 else 1)
        return (i, e * sign)

    galois = [dict(zip(primes, signs)) for signs in product([1, -1], repeat=len(primes))]
    count = 0
    for k in range(0, len(W) + 1, 2):
        for V in combinations(W, k):
            V = frozenset(V)
            complement = frozenset(W) - V
            if all(frozenset(act(s, w) for w in V) in (V, complement) for s in galois):
                count += 1
    # V and its complement give the same element
    return ZZ(count // 2).exact_log(2)


@pytest.mark.parametrize("ds, linear", [([2, 3, 6], False), ([1, 4, 2], False), ([2, 8, 18, 32], False),
                                        ([-1, -4, 2, 8], False), ([2, 3, 5, 7], False), ([-2, -8, -18], False),
                                        ([2, 8], True), ([1, 3], True), ([-1, -4, -9], True),
                                        ([3, 12, 27, 48], False), ([-3, -12, 6, 24], False)])
def test_two_torsion_rank(ds, linear):
    x = PolynomialRing(QQ, 'x').gen()
    f = x**int(linear) * prod(x**2 - d for d in ds)
    assert two_torsion_rank(HyperellipticCurve(f)) == two_torsion_rank_brute_force(ds, linear)


@pytest.mark.parametrize("N, rank", [(22, 0), (23, 0), (26, 0), (28, 2), (29, 0), (30, 3), (31, 0), (33, 2),
                                     (35, 2), (37, 0), (39, 2), (40, 2), (41, 1), (46, 1), (47, 0), (48, 3),
                                     (50, 0)])
def test_two_torsion_rank_of_modular_curves(N, rank):
    # the number of invariants of the torsion subgroups above that are even
    assert GammaG(Gamma0(N))._torsion()._two_torsion_rank() == rank
