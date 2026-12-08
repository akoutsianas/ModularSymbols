"""
Compare the modular symbols of this package with those of Sage, for the groups
that Sage knows.
"""

import pytest
from sage.all import (GF, QQ, Gamma0, Gamma1, GammaH, ModularSymbols as SageModularSymbols,
                      infinity, matrix, prime_range)

from modsym_gl2.all import GammaG, ModularSymbols

CASES = ([(Gamma0(N), k) for N in (1, 5, 11, 12, 15, 23, 36) for k in (2, 4)]
         + [(Gamma0(N), 12) for N in (1, 2, 3)]
         + [(Gamma1(N), k) for N in (3, 4, 5, 7, 8, 9) for k in (2, 3, 4, 5)]
         + [(Gamma1(13), 2), (Gamma1(16), 2)]
         + [(GammaH(N, H), k) for N, H in ((15, [4]), (16, [7]), (13, [3]), (21, [8]))
            for k in (2, 3)])


@pytest.mark.parametrize("group,k", CASES, ids=str)
@pytest.mark.parametrize("sign", [0, 1, -1])
def test_hecke_polynomials(group, k, sign):
    M = ModularSymbols(GammaG(group), k, sign)
    X = SageModularSymbols(group, k, sign)
    assert M.dimension() == X.dimension()
    S, Y = M.cuspidal_submodule(), X.cuspidal_submodule()
    assert S.dimension() == Y.dimension()
    N = group.level()
    for n in [1, 2, 3, 4, 5, 6, 7, 9, 10, 11]:
        if N.gcd(n) == 1:
            assert M.hecke_polynomial(n) == X.hecke_polynomial(n)
            assert S.hecke_polynomial(n) == Y.hecke_polynomial(n)
    for d in range(1, N + 1):
        if N.gcd(d) == 1:
            assert (M.diamond_bracket_matrix(d).charpoly()
                    == X.diamond_bracket_matrix(d).charpoly())
    if sign == 0:
        assert M.star_involution().matrix().charpoly() == X.star_involution().matrix().charpoly()


@pytest.mark.parametrize("group,k", [(Gamma0(11), 2), (Gamma0(23), 2), (Gamma0(20), 4),
                                     (Gamma1(5), 3), (Gamma1(7), 4)], ids=str)
def test_modular_symbols(group, k):
    """
    The spaces are isomorphic. The isomorphism maps the modular symbol
    X^i*Y^j*{a, b} to the symbol with the same name.
    """
    M = ModularSymbols(GammaG(group), k)
    X = SageModularSymbols(group, k)
    cusps = [infinity] + sorted({QQ((a, b)) for b in range(1, 13) for a in range(-3, b)})
    pairs = [(i, a, b) for i in range(k - 1) for a, b in zip(cusps, cusps[1:])]
    A = matrix([M([i, a, b]).list() for i, a, b in pairs])
    B = matrix([X([i, a, b]).list() for i, a, b in pairs])
    assert A.rank() == M.dimension()
    # the linear relations between the rows are the same
    assert A.left_kernel() == B.left_kernel()


@pytest.mark.parametrize("group,k", [(Gamma0(11), 2), (Gamma0(37), 2), (Gamma0(45), 2),
                                     (Gamma0(64), 2), (Gamma0(33), 4), (Gamma1(13), 2),
                                     (Gamma1(9), 4), (GammaH(16, [7]), 3)], ids=str)
@pytest.mark.parametrize("sign", [0, 1])
def test_decomposition(group, k, sign):
    """
    The decomposition under the Hecke operators that are prime to the level.
    """
    M = ModularSymbols(GammaG(group), k, sign)
    X = SageModularSymbols(group, k, sign)
    N = group.level()
    good = [p for p in prime_range(30) if N % p]

    def invariants(space):
        return sorted((A.dimension(), str([A.hecke_polynomial(p) for p in good]))
                      for A in space.decomposition())

    assert invariants(M.cuspidal_submodule()) == invariants(X.cuspidal_submodule())
    assert invariants(M) == invariants(X)


@pytest.mark.parametrize("group,k", [(Gamma0(37), 2), (Gamma0(67), 2), (Gamma0(23), 4), (Gamma0(11), 6)], ids=str)
def test_eigenvalues(group, k):
    M = ModularSymbols(GammaG(group), k, 1)
    X = SageModularSymbols(group, k, 1)
    N = group.level()
    for A, B in zip(M.cuspidal_submodule().decomposition(), X.cuspidal_submodule().decomposition()):
        assert A.dimension() == B.dimension()
        for n in range(1, 40):
            if N.gcd(n) == 1:
                assert A.eigenvalue(n).minpoly() == B.eigenvalue(n).minpoly()


@pytest.mark.parametrize("p", [2, 3, 5, 7])
def test_positive_characteristic(p):
    F = GF(p)
    for group, k in ((Gamma0(11), 2), (Gamma0(14), 4), (Gamma1(5), 3)):
        for sign in (0, 1):
            M = ModularSymbols(GammaG(group), k, sign, F)
            X = SageModularSymbols(group, k, sign, F)
            assert M.dimension() == X.dimension()
            for n in (3, 13, 17):
                if group.level().gcd(n) == 1:
                    assert M.hecke_polynomial(n) == X.hecke_polynomial(n)
            assert sum(A.dimension() for A in M.decomposition()) == M.dimension()
