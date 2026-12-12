"""
Tests for the holomorphic differentials on modular curves.

The differentials in the coordinates of the models are compared with the Fourier expansions of
the cusp forms, far beyond the precision that proves the formulas. On plane quartics F = 0 the
cubic form of the differentials must be a multiple of dF/dz. The decomposition under the Hecke
operators is compared with the coefficients of the newforms, and the Hecke operators must
commute with the pullbacks of differentials along maps between modular curves.
"""

import pytest
from sage.all import QQ, Gamma0, Gamma1, PolynomialRing, matrix, prime_range
from test_maps import ATKIN_LEHNER, MAPS
from test_mordell_weil import D10

from modsym_gl2.all import GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus

CANONICAL = [Gamma_ns_plus(13), Gamma_S4(13), Gamma_sp_plus(13), Gamma_ns_plus(17), Gamma_ns(11), D10,
             GammaG(Gamma0(34)), GammaG(Gamma0(43)), GammaG(Gamma0(64)), GammaG(Gamma0(73)),
             GammaG(Gamma0(97)), GammaG(Gamma1(17)), Gamma_sp(8), GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])]

HYPERELLIPTIC = [Gamma_ns_plus(16), Gamma_sp_plus(11), GammaG(Gamma0(35)), GammaG(Gamma0(37)),
                 GammaG(Gamma0(48)), GammaG(Gamma1(13)), GammaG(Gamma1(18))]


@pytest.mark.parametrize("G", CANONICAL + HYPERELLIPTIC, ids=str)
def test_fourier_expansions(G):
    "The differential R dt is R(f) theta(t(f)) dq/q, where f are the Fourier expansions."
    D = G.holomorphic_differentials()
    g = D.dimension()
    X = D.model()
    f = [w.q_expansion(6*g + 20) for w in D.basis()]
    q = f[0].parent().gen()
    if G in HYPERELLIPTIC:
        F, H = X.hyperelliptic_polynomials()
        x = f[1] / f[0]
        y = (q * x.derivative() / f[0] - H(x)) / 2
        assert y**2 + H(x) * y == F(x)
        coordinates = (x, y)
    else:
        assert all(P(*f) == 0 for P in X.defining_polynomials())
        coordinates = f
    for w, h in zip(D.basis(), f):
        R, t = w.coefficient(), w.variable()
        assert R(*coordinates) * q * t(*coordinates).derivative() == h


@pytest.mark.parametrize("G", [G for G in CANONICAL if G.genus() == 3], ids=str)
def test_plane_quartics(G):
    "The differentials on a plane quartic F = 0 are L x^2 d(y/x) / (c dF/dz)."
    D = G.holomorphic_differentials('x,y,z')
    F, = D.model().defining_polynomials()
    C = D.basis()[0].coefficient().denominator()
    dF = F.derivative(F.parent().gen(2))
    assert C * dF.lc() == dF * C.lc()


@pytest.mark.parametrize("G", CANONICAL + HYPERELLIPTIC, ids=str)
def test_decomposition(G):
    "The characteristic polynomial of T_p on the differentials of a newform f is that of a_p(f)."
    D = G.holomorphic_differentials()
    decomposition = D.decomposition()
    assert matrix(QQ, [v for V in decomposition for v in V.basis_matrix()]).rank() == D.dimension()
    x = PolynomialRing(QQ, 'x').gen()
    primes = [p for p in prime_range(20) if G.level() % p][:3]
    for V in decomposition:
        f = V.newform(proof=False)
        for p in primes:
            a = f[p]
            P = x - a if f.base_ring() is QQ else a.charpoly('x')
            assert V.hecke_matrix(p).charpoly('x') == P**(V.dimension() // P.degree())


@pytest.mark.parametrize("name", list(MAPS))
def test_pullbacks(name):
    "The pullbacks of differentials along maps commute with the Hecke operators."
    G, H, c, _, _ = MAPS[name]
    A = G.map_to(H, c).cusp_forms()
    DG, DH = G.holomorphic_differentials(), H.holomorphic_differentials()
    for p in [p for p in prime_range(12) if G.level() % p][:2]:
        assert DH.hecke_matrix(p) * A == A * DG.hecke_matrix(p)
    # the pullbacks of the differentials of a newform belong to the differentials of the
    # same newform
    for W in DH.decomposition():
        pullbacks = (W.basis_matrix() * A).row_space()
        assert any(pullbacks.is_subspace(V.basis_matrix().row_space()) for V in DG.decomposition())


@pytest.mark.parametrize("name", list(ATKIN_LEHNER))
def test_atkin_lehner(name):
    "The Atkin-Lehner involutions w_Q commute with the Hecke operators T_p for p prime to N."
    G, Q, _ = ATKIN_LEHNER[name]
    if G.genus() < 2:
        return
    A = G.atkin_lehner_involution(Q).cusp_forms()
    D = G.holomorphic_differentials()
    for p in [p for p in prime_range(12) if G.level() % p][:2]:
        assert D.hecke_matrix(p) * A == A * D.hecke_matrix(p)
    for V in D.decomposition():
        B = V.basis_matrix()
        assert (B * A).row_space() == B.row_space()


def test_d10_chabauty():
    "The differentials of the newforms of rank zero on X_D10(11), see arXiv:2501.17602."
    D = D10.holomorphic_differentials()
    ranks = [V.newform().analytic_rank() for V in D.decomposition()]
    assert sorted(ranks) == [0, 0, 0, 0, 1]
    V, = [V for V, r in zip(D.decomposition(), ranks) if r == 1]
    assert [w.polynomial() for w in V.basis()] == [D.model().ambient_space().coordinate_ring().gen(0)]
    # the newform of rank one is 121b, with a_2 = 0
    assert V.newform()[2] == 0 and V.newform().level() == 121
