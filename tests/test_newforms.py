"""
Compare the systems of Hecke eigenvalues with newforms.
"""

import pytest
from sage.all import (QQ, DirichletGroup, EllipticCurve, Gamma, Gamma0, Gamma1, Newforms, polygen,
                      primes_first_n)

from modsym_gl2.all import (GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp_plus,
                            ModularSymbols)
from modsym_gl2.newform import analytic_rank


def minpoly(x):
    """
    Return the minimal polynomial over the rational numbers.
    """
    if x.parent().is_exact() and x in QQ:
        return polygen(QQ) - QQ(x)
    return x.absolute_minpoly()


@pytest.mark.parametrize("G,k", [
    (Gamma_ns_plus(11), 2), (Gamma_ns_plus(13), 2), (Gamma_ns_plus(17), 2),
    (Gamma_ns_plus(13), 4), (Gamma_ns_plus(11), 4), (Gamma_ns(8), 4), (Gamma_ns(9), 3),
    (Gamma_S4(13), 2), (Gamma_sp_plus(11), 2),
    (GammaG(Gamma0(44)), 2), (GammaG(Gamma1(13)), 2), (GammaG(Gamma1(22)), 2),
    (GammaG(Gamma1(7)), 3), (GammaG(Gamma1(9)), 4), (GammaG(Gamma(9)), 2), (GammaG(Gamma(5)), 5),
    (GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]), 2),
    (GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]]), 2),
    (GammaG(16, [[1, 3, 12, 3], [1, 1, 12, 7], [1, 3, 0, 3], [1, 0, 2, 3]]), 2),
    (GammaG(25, [[11, 19, 9, 14], [4, 16, 7, 22]]), 2),
    (GammaG(32, [[25, 18, 2, 7], [25, 25, 2, 7], [1, 0, 8, 1], [25, 11, 2, 7]]), 2)], ids=str)
def test_newforms(G, k):
    """
    The newforms have the same eigenvalues.
    """
    S = ModularSymbols(G, k, sign=1).cuspidal_submodule()
    primes = [p for p in primes_first_n(18) if G.level() % p]
    for A in S.decomposition():
        f = A.newform('b')
        assert G.newform_level_bound() % f.level() == 0
        E = A.eigensystem()
        for p in primes:
            assert minpoly(E.eigenvalue(p)) == minpoly(f[p])
        # a generic linear combination of the eigenvalues
        assert (minpoly(sum(i * E.eigenvalue(p) for i, p in enumerate(primes)))
                == minpoly(sum(i * f[p] for i, p in enumerate(primes))))


@pytest.mark.parametrize("N", [11, 13, 23, 37])
def test_gamma0(N):
    """
    For a prime level N such that there are no old forms, we find all
    newforms of level N.
    """
    S = ModularSymbols(GammaG(Gamma0(N)), 2, sign=1).cuspidal_submodule()
    newforms = [A.newform('b') for A in S.decomposition()]
    assert all(f.level() == N for f in newforms)
    assert sum(f.hecke_eigenvalue_field().degree() for f in newforms) == S.dimension()


@pytest.mark.parametrize("N,k,order,ranks", [
    (389, 2, 1, [(1, 2), (2, 1), (3, 1), (6, 1), (20, 0)]), (49, 4, 1, [(1, 0), (1, 1), (1, 1), (1, 1), (4, 0)]),
    (127, 4, 1, [(1, 2), (13, 1), (17, 0)]), (95, 6, 1, [(1, 2), (5, 1), (6, 1), (9, 0), (9, 0)]),
    (13, 12, 1, [(5, 1), (6, 0)]), (61, 2, 6, [(2, 1), (8, 0)]), (7, 3, 2, [(1, 0)]), (13, 3, 4, [(4, 0)])])
def test_analytic_rank(N, k, order, ranks):
    """
    The degrees and the analytic ranks of the newforms of level N and weight k whose
    characters have the given order. The ranks are from the LMFDB.
    """
    chi, = [chi for chi in DirichletGroup(N).galois_orbits(reps_only=True) if chi.order() == order]
    newforms = Newforms(N if order == 1 else chi.minimize_base_ring(), k, names='a')
    for f in newforms:
        # conjugate newforms have the same rank
        degree = f.base_ring().absolute_degree()
        assert analytic_rank(f, degree - 1) == analytic_rank(f)
    assert sorted((f.base_ring().absolute_degree(), analytic_rank(f)) for f in newforms) == ranks


@pytest.mark.parametrize("E,rank", [([0, -1, 1, -10, -20], 0), ([0, 0, 1, -1, 0], 1), ([0, 1, 1, -2, 0], 2),
                                    ([0, 0, 1, -7, 6], 3)], ids=str)
def test_elliptic_curves(E, rank):
    """
    The elliptic curves of rank 0, 1, 2, 3 with the smallest conductors.
    """
    E = EllipticCurve(E)
    assert E.conductor() == [11, 37, 389, 5077][rank]
    assert analytic_rank(E.modular_form()) == rank
