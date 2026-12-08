"""
Compare with results in the literature.
"""

import pytest
from sage.all import (GF, QQ, ZZ, CuspForms, ModularSymbols as SageModularSymbols, gcd, polygen,
                      prime_range)

from modsym_gl2.all import GammaG, Gamma_ns_plus, Gamma_S4, ModularSymbols

x = polygen(QQ)


@pytest.mark.parametrize("p,index,cusps,nu2,nu3,genus", [
    (7, 21, 3, 5, 0, 0), (11, 55, 5, 7, 1, 1), (13, 78, 6, 6, 0, 3), (17, 136, 8, 8, 1, 6),
    (97, 4656, 48, 48, 0, 353)])
def test_nonsplit_cartan_invariants(p, index, cusps, nu2, nu3, genus):
    G = Gamma_ns_plus(p)
    assert (G.index(), G.ncusps(), G.nu2(), G.nu3(), G.genus()) == (index, cusps, nu2, nu3, genus)


@pytest.mark.parametrize("p", [5, 7, 11, 13, 17])
@pytest.mark.parametrize("k", [2, 4])
def test_chen(p, k):
    """
    By a theorem of Chen, the cusp forms on the group Gamma_ns+(p) have the
    same Hecke eigenvalues as the new cusp forms of level p^2 that are
    invariant under the Atkin-Lehner involution.

    In weight 2 these are the forms such that the sign of the functional
    equation is -1.
    """
    S = ModularSymbols(Gamma_ns_plus(p), k, sign=1).cuspidal_submodule()
    X = SageModularSymbols(p**2, k).cuspidal_submodule().new_submodule()
    # this operator is not normalised, its square is p^(2*k-4)
    W = X.atkin_lehner_operator().matrix()
    V = (W - p**(k - 2)).kernel()
    for q in (2, 3, 5, 7, 11, 13):
        if q != p:
            assert S.hecke_polynomial(q)**2 == X.hecke_matrix(q).restrict(V).charpoly()


@pytest.mark.parametrize("p,dimensions", [
    (23, [4, 4, 5]), (31, [2, 2, 8, 16]), (37, [1, 1, 1, 1, 3, 3, 3, 3, 27]),
    (43, [1, 1, 2, 2, 3, 3, 10, 18, 20]), (53, [1, 3, 5, 15, 18, 18, 36])])
def test_nonsplit_cartan_decomposition(p, dimensions):
    S = ModularSymbols(Gamma_ns_plus(p), 2, sign=1).cuspidal_submodule()
    assert [A.dimension() for A in S.decomposition()] == dimensions
    assert all(A.is_simple() for A in S.decomposition())


def test_level_11():
    S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
    assert [S.eigenvalue(p) for p in (2, 3, 5, 7)] == [0, -1, -3, 0]


def test_level_13():
    """
    The modular curves for the normalisers of the Cartan subgroups of level
    13 and for the group S4 of level 13, see Banwait and Cremona.
    """
    f = x**3 + 2*x**2 - x - 1
    for G in (Gamma_ns_plus(13), Gamma_S4(13)):
        S = ModularSymbols(G, 2).cuspidal_submodule()
        K = S.hecke_eigenvalue_field('a')
        a = K.gen()
        assert K.polynomial() == f
        values = {2: a, 3: -a**2 - 2*a, 5: a**2 + 2*a - 2, 7: a**2 - 3, 11: -a**2 - 2*a - 2,
                  17: -a**2 + a + 2}
        assert {p: S.eigenvalue(p, 'a') for p in values} == values
    # the same eigenvalues in the newform of level 169
    newform, = [f1 for f1 in CuspForms(169).newforms('b') if f1[2].minpoly() == f]
    b = newform[2]
    for p in prime_range(60):
        if p != 13:
            assert S.eigenvalue(p, 'a').polynomial()(b) == newform[p]


def test_s4():
    G = GammaG(13, [[2, 0, 0, 2], [2, 0, 0, 3], [0, -1, 1, 0], [1, 1, -1, 1]])
    assert (G.index(), G.ncusps(), G.nu2(), G.nu3(), G.genus()) == (91, 7, 3, 4, 3)


def test_same_gamma_different_hecke_operators():
    """
    Two groups G with the same group Gamma_G (Assaf).
    """
    G = GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])
    H = GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]])
    S, T = (ModularSymbols(X, 2, sign=1).cuspidal_submodule() for X in (G, H))
    assert S.hecke_polynomial(2) == (x - 1) * (x**2 + x + 1)
    assert T.hecke_polynomial(2) == (x - 1)**3
    assert all(A.is_isotypic() for X in (S, T) for A in X.decomposition())
    assert [A.dimension() for A in S.decomposition()] == [1, 2]
    assert [(A.dimension(), A.isotypic_multiplicity()) for A in T.decomposition()] == [(3, 3)]


def test_genus_one_level_16():
    G = GammaG(16, [[1, 3, 12, 3], [1, 1, 12, 7], [1, 3, 0, 3], [1, 0, 2, 3]])
    S = ModularSymbols(G, 2).cuspidal_submodule()
    values = {5: -4, 13: -4, 17: -2, 29: -4, 37: 12, 41: -10}
    assert {p: S.eigenvalue(p) for p in values} == values


def test_level_8():
    G = GammaG(8, [[7, 0, 0, 7], [2, 3, 3, 5], [0, 7, 7, 7], [3, 0, 0, 3], [4, 7, 7, 3]])
    assert (G.index(), G.genus()) == (32, 1)
    S = ModularSymbols(G, 2).cuspidal_submodule()
    assert S.eigenvalue(97) == 18
    for sign in (1, -1):
        if G.has_determinant(-1):
            assert ModularSymbols(G, 2, sign).cuspidal_submodule().dimension() == 1


ROUSE_ZUREICK_BROWN = [
    ([[1, 3, 10, 7], [1, 0, 4, 13], [1, 2, 4, 13], [1, 3, 12, 15]], 16, 1),
    ([[1, 3, 0, 7], [1, 0, 4, 5], [1, 3, 14, 7], [1, 1, 6, 3]], 16, 1),
    ([[1, 3, 12, 3], [1, 0, 2, 3], [1, 0, 4, 5], [1, 2, 0, 13]], 16, 1),
    ([[13, 10, 0, 1], [13, 13, 2, 3], [15, 13, 0, 1], [11, 11, 2, 1]], 16, 1),
    ([[5, 15, 2, 3], [13, 13, 2, 3], [15, 13, 0, 1], [11, 11, 2, 1]], 16, 1),
    ([[3, 0, 0, 7], [3, 0, 0, 3], [3, 3, 2, 1], [3, 2, 0, 1]], 16, 1),
    ([[4, 7, 15, 12], [7, 14, 7, 9], [2, 1, 11, 9]], 16, 2),
    ([[9, 0, 8, 7], [15, 14, 0, 3], [7, 0, 8, 3], [1, 0, 0, 7], [15, 0, 0, 7]], 16, 2),
    ([[7, 0, 0, 3], [3, 5, 14, 7], [7, 7, 2, 1]], 16, 3),
    ([[3, 5, 6, 3], [3, 5, 14, 7], [7, 7, 2, 1]], 16, 3),
    ([[7, 14, 0, 1], [1, 5, 6, 11], [3, 0, 0, 7]], 16, 3),
    ([[7, 14, 0, 1], [5, 0, 0, 1], [1, 5, 6, 3]], 16, 3),
    ([[25, 18, 2, 7], [25, 25, 2, 7], [1, 0, 8, 1], [25, 11, 2, 7]], 32, 3),
    ([[29, 0, 4, 1], [31, 27, 0, 1], [1, 4, 0, 1], [31, 31, 2, 1]], 32, 3)]


@pytest.mark.parametrize("gens,N,genus", ROUSE_ZUREICK_BROWN)
def test_two_adic_images(gens, N, genus):
    """
    Some of the groups in the classification of the 2-adic images of Galois
    for elliptic curves by Rouse and Zureick-Brown.
    """
    G = GammaG(N, gens)
    assert G.level() == N and G.genus() == genus
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    assert S.dimension() == genus
    assert sum(A.dimension() for A in S.decomposition()) == genus


def test_level_25():
    G = GammaG(25, [[11, 19, 9, 14], [4, 16, 7, 22]])
    assert (G.index(), G.genus()) == (625, 36)
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    D = S.decomposition()
    assert [A.dimension() for A in D] == [2, 2, 2, 2, 4, 4, 4, 8, 8]
    assert sorted(A.isotypic_multiplicity() for A in D) == [1]*7 + [2]*2


def carlucci(p):
    """
    Return the order of the cuspidal divisor class group of X_ns+(p), by a formula
    of Carlucci (Cuspidal divisor class groups of non-split Cartan modular curves,
    Theorem 7.4).

    The order is 24/((p - 1)*gcd(12, p + 1)) times the product of the numbers
    p/2*sum_x B_2(<trace(x)/(2*p)>)*chi(norm(x)), where chi runs through the
    non-trivial even characters modulo p, and x through the elements of the field
    with p^2 elements, up to sign. This product is a resultant.
    """
    F, n = GF(p), (p - 1) // 2
    g = F.multiplicative_generator()
    logarithm = {g**i: i % n for i in range(p - 1)}
    c = [QQ(0)]*n
    for a in GF(p**2, 'a'):
        if a:
            t = QQ(ZZ(a.trace()/F(2)))/p
            c[logarithm[a.norm()]] += (t**2 - t + QQ((1, 6)))/2
    R = QQ['t']
    product = R([1]*n).resultant(p*R(c)/2)
    return abs(24*product/((p - 1)*gcd(12, p + 1)))


@pytest.mark.parametrize("p,order", [
    (11, 11), (13, 7 * 13**2), (17, 2**4 * 3 * 17**3), (19, 3 * 19**3 * 487),
    (23, 23**4 * 37181)])
def test_cuspidal_group(p, order):
    """
    The orders of the cuspidal divisor class groups of X_ns+(p).
    """
    assert carlucci(p) == order
    S = ModularSymbols(Gamma_ns_plus(p), 2).cuspidal_submodule()
    assert S.abvarquo_cuspidal_subgroup().cardinality() == order
