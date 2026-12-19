"""
Compare the systems of Hecke eigenvalues with newforms.
"""

import pytest
from sage.all import (QQ, DirichletGroup, EllipticCurve, Gamma, Gamma0, Gamma1, Newforms, divisors,
                      number_of_divisors, polygen, primes_first_n)
from sage.modular.dims import dimension_new_cusp_forms

from modsym_gl2.all import (GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp_plus,
                            ModularSymbols)
import modsym_gl2.newform as newform_module
from modsym_gl2.newform import _newform_level, analytic_rank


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


@pytest.mark.parametrize("method", ["charpoly", "newform"])
@pytest.mark.parametrize("group,N,k", [
    ("Gamma0", 22, 2), ("Gamma0", 33, 2), ("Gamma0", 44, 2), ("Gamma0", 45, 2), ("Gamma0", 54, 2), ("Gamma0", 64, 2),
    ("Gamma0", 98, 2), ("Gamma0", 128, 2), ("Gamma0", 144, 2), ("Gamma0", 196, 2), ("Gamma0", 200, 2),
    ("Gamma0", 22, 4), ("Gamma0", 26, 4), ("Gamma0", 64, 4), ("Gamma1", 13, 2), ("Gamma1", 16, 2), ("Gamma1", 18, 2),
    ("Gamma1", 25, 2), ("Gamma1", 7, 3), ("Gamma1", 10, 4)])
def test_dimension_by_level_classical(group, N, k, method):
    """
    For Gamma_0(N) and Gamma_1(N), the newforms of level L that divides N occur with the
    multiplicity sigma_0(N/L), as f(dz) for the divisors d of N/L. For the levels 64, 98,
    128, 144, 196 and 200 there are newforms with complex multiplication, and the method
    'charpoly' needs several prime numbers.
    """
    group = {"Gamma0": Gamma0, "Gamma1": Gamma1}[group]
    expected = {L: number_of_divisors(N // L) * dimension_new_cusp_forms(group(L), k) for L in divisors(N)}
    expected = {L: d for L, d in expected.items() if d}
    assert GammaG(group(N)).dimension_cusp_forms_by_level(k, method=method) == expected


@pytest.mark.parametrize("method", ["charpoly", "newform"])
@pytest.mark.parametrize("G,expected", [
    (GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]), {11: 2, 121: 4}),
    (Gamma_ns_plus(11), {121: 1}), (Gamma_ns_plus(13), {169: 3}), (Gamma_ns_plus(17), {289: 6}),
    (Gamma_sp_plus(11), {11: 1, 121: 1}), (Gamma_sp_plus(13), {169: 3}),
    (GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]), {49: 3})], ids=str)
def test_dimension_by_level(G, expected, method):
    """
    The Jacobian of X_ns+(p) is isogenous to the new part of the Jacobian of X_0+(p^2), by a
    theorem of Chen, and X_sp+(p) is isomorphic to X_0+(p^2). For X_D10(11) and for the
    group +-Gamma(7), whose newforms have the trivial character and a character of
    conductor 7, see the README.
    """
    assert G.dimension_cusp_forms_by_level(method=method) == expected
    assert sum(expected.values()) == G.dimension_cusp_forms(2)


@pytest.mark.parametrize("G,k", [
    (GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]), 4), (GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]), 2),
    (Gamma_ns_plus(13), 4), (Gamma_ns(8), 4), (GammaG(Gamma0(196)), 2), (GammaG(Gamma1(13)), 2),
    (GammaG(Gamma1(22)), 2), (GammaG(Gamma1(9)), 4), (GammaG(Gamma1(7)), 3)], ids=str)
def test_newform_level(G, k):
    """
    The level from the characteristic polynomials is the level of the newform, for each
    simple part.
    """
    assert G.has_surjective_determinant()
    S = ModularSymbols(G, k, sign=1).cuspidal_submodule()
    cache = {}
    for A in S.decomposition():
        assert _newform_level(A, cache) == A.newform('b').level()


def test_newform_level_fallback(monkeypatch):
    """
    If the characteristic polynomials do not determine the level, then the newform is found.
    For Gamma_0(64), the newforms of levels 32 and 64 have complex multiplication by Q(i), so
    T_3 does not separate them.
    """
    S = ModularSymbols(GammaG(Gamma0(64)), 2, sign=1).cuspidal_submodule()
    assert [_newform_level(A, number_of_primes=1) for A in S.decomposition()] == [None, None]
    assert [_newform_level(A, number_of_primes=2) for A in S.decomposition()] == [64, 32]
    monkeypatch.setattr(newform_module, "_newform_level", lambda A, cache: None)
    assert GammaG(Gamma0(64)).dimension_cusp_forms_by_level() == {32: 2, 64: 1}


def test_newform_level_without_the_largest_level():
    """
    The newforms for X_ns+(11) in weight 4 have level 121. The only other level with newforms
    is 11, and it is excluded, so we need no characteristic polynomial for the level 121.
    """
    S = ModularSymbols(Gamma_ns_plus(11), 4, sign=1).cuspidal_submodule()
    cache = {}
    assert [_newform_level(A, cache) for A in S.decomposition()] == [121] * 4
    assert {key[0].level() for key in cache} == {11}


def test_newform_level_size_guard():
    """
    The characteristic polynomials are not used if the cusp forms of a possible level are much
    larger than the cusp forms on the group; then the newform is found. Both give the same levels.
    """
    G = Gamma_ns_plus(7).intersection(Gamma0(2))
    S = ModularSymbols(G, 4, sign=1).cuspidal_submodule()
    levels = [A.newform('b').level() for A in S.decomposition()]
    assert sorted(levels) == [49, 49, 98, 98, 98]
    assert [_newform_level(A) for A in S.decomposition()] == levels
    assert [_newform_level(A, max_dimension=0) for A in S.decomposition()] == [None] * len(levels)
    assert G.dimension_cusp_forms_by_level(4, method='charpoly') == G.dimension_cusp_forms_by_level(4, method='newform')
