"""
Tests for double cosets: operators for the prime numbers that divide the level,
and degeneracy maps.
"""

import pytest
from sage.all import (QQ, Gamma0, Gamma1, GammaH, ModularSymbols as SageModularSymbols,
                      divisors, gcd, infinity, matrix, prime_divisors, prime_range, set_random_seed)

from modsym_gl2.all import GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, ModularSymbols
from modsym_gl2.double_coset import double_coset_representatives
from test_structure import groups

SAGE_GROUPS = [Gamma0(8), Gamma0(12), Gamma0(15), Gamma0(27), Gamma1(6), Gamma1(8), Gamma1(9),
               Gamma1(10), Gamma1(13), GammaH(15, [4]), GammaH(16, [9])]


def isomorphism(M, X):
    """
    Return the matrix of the isomorphism from a space of modular symbols of this
    package to a space of Sage, that maps a symbol to the one with the same name.
    """
    bound = M.level() + 3
    cusps = sorted({QQ((a, b)) for b in range(1, bound) for a in range(b)})
    symbols = [(i, a, infinity) for i in range(M.weight() - 1) for a in cusps]
    A = matrix([M(list(x)).list() for x in symbols])
    B = matrix([X(list(x)).list() for x in symbols])
    assert A.rank() == M.dimension() == X.dimension()
    return A.solve_right(B)


@pytest.mark.parametrize("group", SAGE_GROUPS, ids=str)
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("sign", [0, 1, -1])
def test_bad_primes(group, k, sign):
    """
    The operators T_p of Sage, where p divides the level.
    """
    M = ModularSymbols(GammaG(group), k, sign)
    X = SageModularSymbols(group, k, sign)
    if M.dimension() == 0:
        assert X.dimension() == 0
        return
    C = isomorphism(M, X)
    for p in prime_divisors(group.level()):
        U = M.double_coset_operator([1, 0, 0, p]).matrix()
        assert U * C == C * X.hecke_matrix(p)


@pytest.mark.parametrize("N", [11, 12, 20, 30])
@pytest.mark.parametrize("k", [2, 4])
def test_atkin_lehner(N, k):
    M = ModularSymbols(GammaG(Gamma0(N)), k)
    X = SageModularSymbols(N, k)
    C = isomorphism(M, X)
    for d in divisors(N):
        if d > 1 and gcd(d, N // d) == 1:
            W = M.double_coset_operator([0, -1, d, 0]).matrix()
            assert W**2 == d**(k - 2)
            assert W * C == C * X.atkin_lehner_operator(d).matrix()


@pytest.mark.parametrize("big,small,t", [
    (Gamma0(11), Gamma0(22), 1), (Gamma0(11), Gamma0(22), 2), (Gamma0(5), Gamma0(45), 1),
    (Gamma0(5), Gamma0(45), 3), (Gamma0(5), Gamma0(45), 9), (Gamma0(3), Gamma0(24), 4),
    (Gamma1(5), Gamma1(10), 1), (Gamma1(5), Gamma1(10), 2), (Gamma1(7), Gamma1(21), 3),
    (Gamma1(4), Gamma1(12), 3), (Gamma1(4), Gamma1(8), 2)], ids=str)
@pytest.mark.parametrize("k", [2, 3, 4])
def test_degeneracy_maps(big, small, t, k):
    M, N = (ModularSymbols(GammaG(x), k) for x in (big, small))
    X, Y = (SageModularSymbols(x, k) for x in (big, small))
    if M.dimension() == 0:
        assert X.dimension() == 0
        return
    C, D = isomorphism(M, X), isomorphism(N, Y)
    assert M.degeneracy_map(N, t).matrix() * D == C * X.degeneracy_map(Y, t).matrix()
    assert N.degeneracy_map(M, t).matrix() * C == D * Y.degeneracy_map(X, t).matrix()


@pytest.mark.parametrize("G,t", [
    (Gamma_ns_plus(7), 2), (Gamma_ns_plus(7), 3), (Gamma_ns(5), 2), (Gamma_ns(5), 3),
    (Gamma_ns(8), 3), (Gamma_S4(5), 3), (GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]]), 2),
    (GammaG(7, [[1, 4, 2, 6]]), 2), (Gamma_ns_plus(3).intersection(Gamma_ns(4)), 5)], ids=str)
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("sign", [0, 1])
def test_hecke_operator_from_degeneracy_maps(G, t, k, sign):
    """
    If t is a prime number that does not divide the level, then T_t is the
    composition of two degeneracy maps.
    """
    if sign and not G.has_determinant(-1):
        return
    H = G.intersection(GammaG(Gamma0(t)))
    M, N = ModularSymbols(G, k, sign), ModularSymbols(H, k, sign)
    if M.dimension() == 0:
        return
    A = M.degeneracy_map(N, 1).matrix() * N.degeneracy_map(M, t).matrix()
    assert A == M.hecke_matrix(t)
    # the degeneracy maps commute with the Hecke operators
    for p in [p for p in prime_range(60) if (t * G.level()) % p and H.has_determinant(p)][:3]:
        for u in (1, t):
            f = M.degeneracy_map(N, u).matrix()
            assert M.hecke_matrix(p) * f == f * N.hecke_matrix(p)
            f = N.degeneracy_map(M, u).matrix()
            assert N.hecke_matrix(p) * f == f * M.hecke_matrix(p)


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("k", [2, 3, 4])
def test_random_double_cosets(seed, k):
    """
    An operator from a double coset commutes with the Hecke operators that are
    prime to the level and to its support, and with the star involution. For the
    prime numbers that do not divide the level we get the Hecke operators.
    """
    G = groups(seed, 60)
    M = ModularSymbols(G, k)
    if M.dimension() == 0:
        return
    N = G.level()
    primes = [p for p in prime_range(200) if N % p and G.has_determinant(p)]
    good = [p for p in primes if p > 5][:2]
    for p in primes[:1]:
        if p < 12:
            assert M.double_coset_operator([1, 0, 0, p]).matrix() == M.hecke_matrix(p)
            assert M.double_coset_operator([p, 0, 0, 1]).matrix() == M.hecke_matrix(p)
    for p in prime_divisors(N):
        for alpha in ([1, 0, 0, p], [1, 1, 0, p], [0, -1, p, 0], [p, 0, 0, p]):
            for support in (None, N * p):
                if not double_coset_representatives(G, G, alpha, support):
                    continue
                A = M.double_coset_operator(alpha, support).matrix()
                for q in good:
                    assert A * M.hecke_matrix(q) == M.hecke_matrix(q) * A
                if G.has_determinant(-1):
                    star = M.star_involution().matrix()
                    assert A * star == star * A


@pytest.mark.parametrize("N", [3, 4, 5, 7, 8, 9])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_normaliser(N, k):
    """
    The group GL2(Z/N) acts on the modular symbols for Gamma(N).
    """
    set_random_seed(N)
    from sage.all import GL, SL, Zmod
    G = GammaG(N, [[1, 0, 0, 1]])
    M = ModularSymbols(G, k)
    x, y = (list(g.matrix().lift().list()) for g in (SL(2, Zmod(N)).random_element() for _ in range(2)))
    z = (matrix(Zmod(N), 2, x) * matrix(Zmod(N), 2, y)).lift().list()
    A, B, C = (M.double_coset_operator(u, support=N).matrix() for u in (x, y, z))
    assert A * B == C or B * A == C
    # the double coset of a matrix whose determinant is not in det(G)
    g = next(g for g in iter(GL(2, Zmod(N)).random_element, None) if g.matrix().det() != 1)
    with pytest.raises(ValueError):
        M.double_coset_operator(list(g.matrix().lift().list()), support=N)
