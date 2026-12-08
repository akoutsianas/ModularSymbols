"""
Consistency checks for random subgroups of GL2(Z/N).
"""

import random

import pytest
from sage.all import GL, QQ, Cusp, Integer, Zmod, prod, set_random_seed
from sage.modular.modsym.apply import apply_to_monomial

from modsym_gl2.all import GammaG, ModularSymbols


def random_group(N, rng, max_index):
    """
    Return a random subgroup of GL2(Z/N), without any condition on the
    determinants.
    """
    R = GL(2, Zmod(N))
    while True:
        gens = []
        for _ in range(rng.choice([1, 2, 2, 3])):
            g = R.random_element()
            n = g.order()
            gens.append(g**rng.choice(Integer(n).divisors()[:-1] or [1]))
        if rng.random() < 0.3:
            gens.append(R([-1, 0, 0, -1]))
        G = GammaG(N, [list(x.list()) for x in gens])
        if G.level() > 1 and 4 <= G.index() <= max_index:
            return G


def groups(seed, max_index=200):
    set_random_seed(seed)
    rng = random.Random(seed)
    N = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16])
    return random_group(N, rng, max_index)


SEEDS = range(60)


@pytest.mark.parametrize("seed", SEEDS)
def test_group(seed):
    G = groups(seed)
    P = G.as_permutation_group()
    assert (P.index(), P.ncusps(), P.nu2(), P.nu3(), P.genus()) == (G.index(), G.ncusps(), G.nu2(), G.nu3(), G.genus())
    assert P.is_even() == G.is_even()
    assert (P.nregcusps(), P.nirregcusps()) == (G.nregcusps(), G.nirregcusps())
    assert sorted(P.cusp_widths()) == sorted(G.cusp_width(c) for c in G.cusps())
    assert P.generalised_level().divides(G.sl2_level() * 2)
    assert G.level() % G.sl2_level() == 0
    assert all(x in G for x in G.gens())
    assert all(x in P for x in G.gens())
    reps = G.coset_reps()
    assert len(reps) == G.index()
    assert [G.coset_index(x) for x in reps] == list(range(G.index()))
    # the group is determined by its elements
    H = G.gl2_group()
    assert GammaG(G.level(), [list(x.list()) for x in H.gens()]) == G
    assert H.order() * G.gl2_index() == GL(2, Zmod(G.level())).order()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_space(seed, k):
    G = groups(seed, 100)
    M = ModularSymbols(G, k)
    S = M.cuspidal_submodule()
    E = M.eisenstein_submodule()
    # this is also checked when the spaces are created
    assert S.dimension() == 2 * G.dimension_cusp_forms(k)
    assert E.dimension() == G.dimension_eis(k)
    assert S.intersection(E).dimension() == 0
    # Hecke operators commute with each other and with the star involution
    N = G.level()
    good = [n for n in range(2, 60) if N.gcd(n) == 1 and G.has_determinant(n)][:5]
    T = [M.hecke_matrix(n) for n in good]
    assert all(A * B == B * A for A in T for B in T)
    assert all(A.restrict(S.free_module()) is not None for A in T)
    assert all(A.restrict(E.free_module()) is not None for A in T)
    diamonds = [M.diamond_bracket_matrix(d) for d in range(1, N) if N.gcd(d) == 1 and G.has_determinant(d**2)]
    assert all(A * B == B * A for A in T for B in diamonds)
    if G.has_determinant(-1):
        star = M.star_involution().matrix()
        assert star**2 == 1
        assert all(A * star == star * A for A in T + diamonds)
        dims = []
        for sign in (1, -1):
            X = ModularSymbols(G, k, sign)
            assert X.cuspidal_submodule().dimension() == G.dimension_cusp_forms(k)
            assert X.dimension() == M.sign_submodule(sign).dimension()
            for n in good[:3]:
                assert X.hecke_polynomial(n) == M.sign_submodule(sign).hecke_polynomial(n)
            dims.append(X.dimension())
        assert sum(dims) == M.dimension()
    # relations between Hecke operators
    for p in good:
        if Integer(p).is_prime() and p < 8:
            assert (M._hecke_rows(p**2) == M.hecke_matrix(p)**2
                    - p**(k - 1) * M.diamond_bracket_matrix(p))
        for q in good:
            if p < q < 12 and Integer(p).gcd(q) == 1:
                assert M._hecke_rows(p * q) == M.hecke_matrix(p) * M.hecke_matrix(q)


@pytest.mark.parametrize("seed", SEEDS)
def test_larger_determinants(seed):
    """
    If G is contained in H, and the groups have the same elements of
    determinant 1, then the Hecke operators of G are also Hecke operators of H.
    """
    G = groups(seed, 100)
    sl2 = GammaG(G.level(), [list(x.list()) for x in G.gl2_group().gens()])
    # the elements of determinant 1
    N = int(G.level())
    H = GammaG(N, [list(x) for x in G._sl2_gens])
    if H.level() != N or H.sl2_level() != G.sl2_level():
        return
    for k in (2, 3):
        M, X = ModularSymbols(sl2, k), ModularSymbols(H, k)
        assert M.dimension() == X.dimension()
        for n in range(N + 1, 3*N + 2, N):
            assert M.hecke_polynomial(n) == X.hecke_polynomial(n)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("k", [2, 3])
def test_decomposition(seed, k):
    G = groups(seed, 60)
    M = ModularSymbols(G, k)
    D = M.decomposition()
    assert sum(A.dimension() for A in D) == M.dimension()
    N = G.level()
    good = [n for n in range(2, 100) if N.gcd(n) == 1 and G.has_determinant(n)][:8]
    for A in D:
        E = A.eigensystem()
        assert A.dimension() == E.multiplicity() * E.degree()
        for n in good:
            f = E.eigenvalue(n).minpoly()
            e = A.dimension() // f.degree()
            assert A.hecke_polynomial(n) == f**e
        w = A.dual_eigenvector()
        for n in good:
            assert M.hecke_matrix(n) * w == E.eigenvalue(n) * w
        V = A.dual_free_module()
        assert V.rank() == A.rank()
        assert (V.basis_matrix() * A.basis_matrix().transpose()).is_invertible()
    assert sum(A.dimension() for A in D if A.is_cuspidal()) == 2 * G.dimension_cusp_forms(k)
    fac = M.factorization()
    assert sum(A.dimension() * m for A, m in fac) == M.dimension()
    assert all(A.is_simple() for A, _ in fac)


@pytest.mark.parametrize("seed", SEEDS)
def test_modular_symbols(seed):
    """
    Modular symbols are invariant under Gamma.
    """
    G = groups(seed, 60)
    rng = random.Random(seed)
    for k in (2, 3, 4):
        M = ModularSymbols(G, k)
        for _ in range(4):
            g = prod(rng.choice(G.gens())**rng.choice([-1, 1]) for _ in range(4))
            a, b, c, d = g.matrix().list()
            i = rng.randint(0, k - 2)
            alpha, beta = (Cusp(QQ((rng.randint(-20, 20), rng.randint(1, 20)))) for _ in range(2))
            # g acts on polynomials by (g.P)(X, Y) = P(g^-1 (X, Y))
            P = apply_to_monomial(i, k - 2, d, -b, -c, a)
            lhs = sum((P[j] * M([j, alpha.apply([a, b, c, d]), beta.apply([a, b, c, d])])
                       for j in range(k - 1)), M(0))
            assert lhs == M([i, alpha, beta])
        # modular symbols and Manin symbols
        for x in M.basis():
            assert M(x.modular_symbol_rep()) == x
            assert M(x.manin_symbol_rep()) == x
        # the boundary map
        C = M.boundary_space()
        for j in range(M.dimension()):
            x = M.basis()[j]
            assert C(x).element().list() == list(M.boundary_map().matrix().row(j))[:len(C(x).element())]
        if k == 2:
            x = M([alpha, beta])
            # this is the sign convention in Sage
            assert C(x) == C(alpha) - C(beta)
