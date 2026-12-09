"""
Tests for the maps between modular curves.

The maps must not change the j-invariants of points, neither modulo prime numbers nor of
Heegner points, and they must map Heegner points to Heegner points with the same
discriminant. The inverse images of the rational points of X_sp+(11) are compared with the
quadratic points of X_D10(11) in the paper arXiv:2501.17602.
"""

import pytest
from sage.all import Gamma0, Gamma1
from test_j_map import points_modulo_p
from test_mordell_weil import D10, paper_points

from modsym_gl2.all import GammaG, Gamma_ns, Gamma_ns_plus, Gamma_sp_plus
from modsym_gl2.gl2zn import gl2_inv, gl2_mul


# A conjugate c^(-1) H c of the normaliser H of the non-split Cartan subgroup modulo 13. The
# matrix c gives an isomorphism from its modular curve to X_ns+(13).
C13 = (2, 1, 3, 5)
NS13_CONJUGATE = GammaG(13, [gl2_mul(gl2_mul(gl2_inv(C13, 13), g, 13), C13, 13)
                             for g in Gamma_ns_plus(13)._gens])

# the groups G, H, the matrix c, primes p, and discriminants of Heegner points on X_G
MAPS = {
    "D10 -> sp+(11)": (D10, Gamma_sp_plus(11), None, [3, 7], [-7, -8, -24]),
    "D10 -> D10": (D10, D10, (1, 0, 0, 2), [3, 5], [-7, -8]),
    "ns(13) -> ns+(13)": (Gamma_ns(13), Gamma_ns_plus(13), None, [3], [-7, -8, -11]),
    "X0(46) -> X0(23)": (GammaG(Gamma0(46)), GammaG(Gamma0(23)), None, [3, 5, 7], [-7, -15, -20]),
    "X1(13) -> X1(13)": (GammaG(Gamma1(13)), GammaG(Gamma1(13)), (2, 0, 0, 1), [3, 5, 7], []),
    "conjugate -> ns+(13)": (NS13_CONJUGATE, Gamma_ns_plus(13), C13, [3, 5], [-7, -8]),
}


def get_map(name):
    G, H, c, primes, discriminants = MAPS[name]
    return G, H, G.map_to(H, c), primes, discriminants


@pytest.mark.parametrize("name", list(MAPS))
def test_j_invariants(name):
    G, H, pi, primes, discriminants = get_map(name)
    jG, jH = G.j_map(), H.j_map()
    for p in primes:
        for P in points_modulo_p(pi.domain(), p):
            assert jG(P) == jH(pi._image(P))
    for D in discriminants:
        for P in G.heegner_points(D):
            # compare in the field of the point
            x = list(P.coordinates())
            assert jG(x) == jH(pi._image(x))


@pytest.mark.parametrize("name", list(MAPS))
def test_heegner_points(name):
    G, H, pi, _, discriminants = get_map(name)
    for D in discriminants:
        points = H.heegner_points(D)
        for P in G.heegner_points(D):
            Q = pi(P)
            assert Q in points and Q.discriminant() == D
        # the degrees of the points in the inverse images are at most this
        degree = pi.degree() * max(Q.degree() for Q in points)
        heegner = G.heegner_points(D, max_degree=degree)
        for Q in points:
            F = pi.inverse_image(Q)
            assert len(set(F)) == len(F)
            assert set(F) == {P for P in heegner if pi(P) == Q}
            assert all(P.discriminant() == D for P in F)
            assert sum(P.degree() for P in F) <= pi.degree() * Q.degree()


def test_paper_points():
    "The quadratic points in Table 1 of the paper are the inverse images of rational points."
    pi = D10.map_to(Gamma_sp_plus(11))
    assert pi.degree() == 2
    points = pi.codomain().rational_points(bound=10)
    assert len(points) == 6
    fibres = [pi.inverse_image(Q) for Q in points]
    assert all(len(F) == 1 and F[0].degree() == 2 for F in fibres)
    assert {F[0] for F in fibres} == set(paper_points())


@pytest.mark.parametrize("name", ["D10 -> sp+(11)", "ns(13) -> ns+(13)"])
def test_ramification(name):
    "The base points of maps of degree two are the ramification points (Riemann-Hurwitz)."
    G, H, pi, _, _ = get_map(name)
    g, h = G.genus(), H.genus()
    assert sum(P.degree() for P, _ in pi._base_points()) == 2*g - 2 - pi.degree() * (2*h - 2)
    for P, Q in pi._base_points():
        assert pi(P) == Q
        assert pi.inverse_image(Q) == [P]


def test_no_base_points():
    pi = GammaG(Gamma0(46)).map_to(Gamma0(23))
    assert pi._base_points() == []
    # the cusp at infinity of X_0(23) has two cusps in its inverse image, one is ramified
    assert [P.degree() for P in pi.inverse_image([1, 0, 0])] == [1, 1]


def test_composition():
    G = GammaG(Gamma1(13))
    w = {a: G.map_to(G, (a, 0, 0, 1)) for a in range(1, 13)}
    # the diamond operators: <-1> is the identity
    assert w[12] == w[1] == G.map_to(G)
    assert len({tuple(w[a].defining_polynomials()) for a in range(1, 13)}) == 6
    for p in (3, 5):
        for P in points_modulo_p(G.hyperelliptic_model(), p):
            for a, b in ((2, 2), (2, 3), (3, 4), (5, 7)):
                assert w[a]._image(w[b]._image(P)) == w[a*b % 13]._image(P)


def test_coset():
    "The map only depends on the coset of c modulo H."
    H = Gamma_sp_plus(11)
    pi = D10.map_to(H)
    for h in H._gens:
        assert D10.map_to(H, h) == pi
    w = D10.map_to(D10, (1, 0, 0, 2))
    assert w == D10.map_to(D10, (0, 10, 1, 0))
    assert w != D10.map_to(D10)
    # w is an involution, and pi o w = pi
    for P in points_modulo_p(D10._model()[0], 7):
        assert w._image(w._image(P)) == w._normalized(P)
        assert pi._image(w._image(P)) == pi._image(P)


def test_conjugators():
    assert D10.normalizer() == Gamma_sp_plus(11)
    assert len(D10.conjugators(D10)) == 2
    assert Gamma_ns(7).normalizer() == Gamma_ns_plus(7)
    G = GammaG(Gamma1(13))
    assert len(G.conjugators(G)) == 6
    # the normaliser of H is H, so there is only one map to X_H
    H = Gamma_ns_plus(13)
    C = NS13_CONJUGATE.conjugators(H)
    assert len(C) == 1
    assert NS13_CONJUGATE.map_to(H) == NS13_CONJUGATE.map_to(H, C13)


def test_errors():
    with pytest.raises(ValueError, match="not contained"):
        D10.map_to(Gamma_ns_plus(11))
    with pytest.raises(ValueError, match="genus"):
        GammaG(Gamma0(22)).map_to(Gamma0(11))
    with pytest.raises(ValueError, match="not on the modular curve"):
        D10.map_to(Gamma_sp_plus(11)).inverse_image([1, 2, 3])
