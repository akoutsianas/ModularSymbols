"""
Tests for Fourier expansions of modular forms. They are computed without modular
symbols, so the Hecke operators are an independent check of both.
"""

import random

import pytest
from sage.all import (CC, GL, QQ, CuspForms as SageCuspForms, DirichletGroup, Gamma0, Gamma1, GammaH, I, Integer,
                      ModularForms as SageModularForms, SL2Z, Zmod, divisors, euler_phi, exp, gcd, inverse_mod,
                      matrix, number_of_divisors, pi, set_random_seed)
from sage.modular.dims import dimension_new_cusp_forms

from modsym_gl2.all import (CuspForms, GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp_plus,
                            ModularForms, ModularSymbols)
from modsym_gl2.eisenstein import EisensteinTraces


def random_group(seed, surjective, max_index=60):
    """
    Return a random subgroup of GL2(Z/N). If ``surjective`` is true, then its
    determinants are all units.
    """
    set_random_seed(seed)
    rng = random.Random(seed)
    while True:
        N = rng.choice([3, 4, 5, 6, 7, 8, 9, 10, 12])
        R = GL(2, Zmod(N))
        gens = []
        for _ in range(rng.choice([1, 2, 2, 3])):
            g = R.random_element()
            gens.append(g**rng.choice(Integer(g.order()).divisors()[:-1] or [1]))
        if rng.random() < 0.5:
            gens.append(R([-1, 0, 0, -1]))
        G = GammaG(N, [list(x.list()) for x in gens])
        if (G.level() > 2 and 3 <= G.index() <= max_index and G.has_surjective_determinant() == surjective
                and EisensteinTraces(G, 2)._elements[0].size <= 3000):
            return G


NAMED = [Gamma_ns_plus(7), Gamma_ns_plus(8), Gamma_ns_plus(9), Gamma_ns_plus(11), Gamma_ns_plus(13),
         Gamma_ns(5), Gamma_ns(7), Gamma_ns(8), Gamma_ns(11), Gamma_sp_plus(7), Gamma_S4(11), Gamma_S4(13),
         GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]]), GammaG(7, [[1, 4, 2, 6]]),
         GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]),
         Gamma_ns_plus(3).intersection(Gamma_ns(4)), Gamma_ns_plus(3).intersection(Gamma_ns_plus(5)),
         GammaG(16, [[1, 3, 12, 3], [1, 1, 12, 7], [1, 3, 0, 3], [1, 0, 2, 3]])]


def same_span(f, g, prec):
    A, B = (matrix(QQ, [x.padded_list(prec) for x in y]) for y in (f, g))
    return A.nrows() == B.nrows() and A.row_space() == B.row_space()


@pytest.mark.parametrize("group", [Gamma0(1), Gamma0(2), Gamma0(3), Gamma0(4), Gamma0(11), Gamma0(12),
                                   Gamma0(25), Gamma0(30), Gamma1(3), Gamma1(4), Gamma1(5), Gamma1(7),
                                   Gamma1(8), Gamma1(9), Gamma1(13), GammaH(15, [4]), GammaH(16, [9])],
                         ids=str)
@pytest.mark.parametrize("k", [2, 3, 4, 6])
def test_compare_with_sage(group, k):
    """
    The Fourier expansions generate the same vector space as those of Sage.
    """
    G = GammaG(group)
    for ours, sages in ((ModularForms, SageModularForms), (CuspForms, SageCuspForms)):
        M, X = ours(G, k), sages(group, k)
        assert M.dimension() == X.dimension()
        if M.dimension() == 0:
            assert M.q_expansion_basis(10) == []
            continue
        prec = 2*X.sturm_bound() + 5
        assert M.coefficient_field() is QQ
        assert same_span(M.q_expansion_basis(prec), X.q_expansion_basis(prec), prec)


@pytest.mark.parametrize("G", NAMED + [random_group(seed, True) for seed in range(25)], ids=str)
@pytest.mark.parametrize("k", [2, 3, 4])
def test_hecke_operators(G, k):
    """
    The Hecke operators on cusp forms and on modular symbols.
    """
    if not G.has_surjective_determinant():
        return
    S = CuspForms(G, k)
    X = ModularSymbols(G, k, sign=1).cuspidal_submodule()
    assert S.dimension() == X.dimension() == len(S.q_expansion_basis(3))
    if S.dimension() == 0:
        return
    primes = [p for p in (2, 3, 5, 7) if G.level() % p][:2]
    T = [S.hecke_matrix(p) for p in primes]
    for p, A in zip(primes, T):
        assert A.charpoly() == X.hecke_polynomial(p)
    assert T[0] * T[1] == T[1] * T[0]
    M = ModularForms(G, k)
    f = M.hecke_matrix(primes[0]).charpoly()
    Y = ModularSymbols(G, k, sign=1)
    assert f.degree() == M.dimension() and f % X.hecke_polynomial(primes[0]) == 0
    # The Eisenstein parts have the same eigenvalues up to multiplicities, if
    # the weight is greater than two.
    e = f // X.hecke_polynomial(primes[0])
    if k > 2:
        e1 = Y.hecke_polynomial(primes[0]) // X.hecke_polynomial(primes[0])
        assert set(e.radical().factor()) >= set(e1.radical().factor())


def small_element(G, h):
    """
    Return an element of Gamma_G with a small positive entry c.
    """
    for c in range(1, 50):
        for d in range(1, c*h + 1):
            if gcd(c, d) == 1:
                a0 = inverse_mod(d, c) if c > 1 else 0
                for j in range(h):
                    a = a0 + c*j
                    b = (a*d - 1) // c
                    if SL2Z([a, b, c, d]) in G:
                        return a, b, c, d


@pytest.mark.parametrize("G", NAMED + [random_group(seed, seed % 2) for seed in range(100, 140)], ids=str)
@pytest.mark.parametrize("k", [2, 3, 4])
def test_transformation(G, k):
    """
    Evaluate modular forms at two points that are equivalent under the group.
    """
    M = ModularForms(G, k)
    if M.dimension() == 0:
        return
    h = M.period()
    a, b, c, d = small_element(G, h)
    # the imaginary parts of the following two points are 1/c
    tau = CC(-d/c, 1/c)
    tau1 = (a*tau + b)/(c*tau + d)
    prec = int(5.5*c*h) + 10
    if prec > 300 or M.dimension() * prec > 8000:
        return
    basis = M.q_expansion_basis(prec)
    K = M.coefficient_field()
    embedding = CC if K is QQ else K.hom([CC(exp(2*pi*I/K._n()))], check=False)

    def value(coefficients, tau):
        q = CC(exp(2*pi*I*tau/h))
        result = CC(0)
        for x in reversed(coefficients):
            result = result*q + x
        return result

    for f in basis:
        f = [embedding(x) for x in f.padded_list(prec)]
        x, y = value(f, tau1), value(f, tau) * (c*tau + d)**k
        assert abs(x - y) < 1e-7 * max(abs(u) for u in f)
        # this is not satisfied for another weight
        z = value(f, tau) * (c*tau + d)**(k + 1)
        assert abs(x - z) > 1e-4 * abs(x) or abs(x) < 1e-4


@pytest.mark.parametrize("G", NAMED[:6] + [random_group(seed, False) for seed in range(200, 215)], ids=str)
@pytest.mark.parametrize("k", [2, 3])
def test_cusp_forms(G, k):
    """
    The cusp forms vanish at all cusps, and the dimensions are right.
    """
    S, M = CuspForms(G, k), ModularForms(G, k)
    assert len(S.q_expansion_basis(4)) == S.dimension() == G.dimension_cusp_forms(k)
    assert len(M.q_expansion_basis(4)) == M.dimension() == G.dimension_modular_forms(k)
    for g in G.coset_reps()[::5]:
        assert all(f[0] == 0 for f in S.q_expansion_basis(1, gamma=g))
    # the degree of the base field
    n = euler_phi(S._eisenstein().level()) // len(S._eisenstein()._dets)
    assert S.base_ring().degree() == n
    # the modular forms are linearly independent over the complex numbers
    if M.dimension():
        K = M.coefficient_field()
        prec = M.sturm_bound() + 1
        assert matrix(K, [f.padded_list(prec) for f in M.q_expansion_basis(prec)]).rank() == M.dimension()
    # the precision does not change the basis
    for X in (S, M):
        f, g = X.q_expansion_basis(5), X.q_expansion_basis(X.sturm_bound() + 10)
        assert [x.add_bigoh(5) for x in g] == f


@pytest.mark.parametrize("N,H,k", [(13, [3], 2), (15, [4], 2), (16, [9], 3), (21, [4], 2), (28, [9], 2), (33, [4], 2),
                                   (44, [5], 2), (45, [4], 2), (52, [3], 2), (13, [3], 4), (25, [6], 2), (20, [9], 3)],
                         ids=str)
def test_dimension_by_level(N, H, k):
    """
    The cusp forms on Gamma_H(N) are the sum of the spaces S_k(N, eps) for the characters eps
    that are trivial on H, and a newform of level L occurs sigma_0(N/L) times in S_k(N, eps).
    """
    expected = {}
    for eps in DirichletGroup(N):
        if all(eps(h) == 1 for h in H):
            for L in divisors(N):
                if L % eps.conductor() == 0:
                    d = number_of_divisors(N // L) * dimension_new_cusp_forms(eps.restrict(L), k)
                    if d:
                        expected[L] = expected.get(L, 0) + d
    S = CuspForms(GammaG(GammaH(N, H)), k)
    assert sum(expected.values()) == S.dimension() == SageCuspForms(GammaH(N, H), k).dimension()
    for method in ("charpoly", "newform"):
        assert S.dimension_by_level(method=method) == dict(sorted(expected.items()))
    with pytest.raises(ValueError, match="only spaces of cusp forms"):
        ModularForms(GammaG(GammaH(N, H)), k).dimension_by_level()
