"""
Tests for the maps between modular curves.

The maps must not change the j-invariants of points, neither modulo prime numbers nor of
Heegner points, and they must map Heegner points to Heegner points with the same
discriminant. The inverse images of the rational points of X_sp+(11) are compared with the
quadratic points of X_D10(11) in the paper arXiv:2501.17602.

The Atkin-Lehner involutions w_Q change the j-invariants: j(P) and j(w_Q(P)) are the
j-invariants of elliptic curves that are related by a cyclic isogeny of degree Q. They are
compared with the Atkin-Lehner operators on modular symbols. The quotients of modular curves
by groups of automorphisms are checked by counting points modulo prime numbers: the traces of
Frobenius are the traces of the Hecke operators on the invariant cusp forms.

The degeneracy maps tau -> d tau change the j-invariants by cyclic isogenies of degree d. If d
is prime to the level of the target, then they are compositions of Atkin-Lehner involutions and
of natural maps. They are composed with each other, compared with the Fourier expansions
d f(d tau), and the old forms that they give are counted with the dimensions of new forms in
Sage.
"""

import pytest
from sage.all import (GF, ZZ, O, Gamma0, Gamma1, Infinity, ModularSymbols, PolynomialRing, divisors,
                      number_of_divisors, prime_range, vector)
from sage.modular.dims import dimension_new_cusp_forms
from sage.schemes.elliptic_curves.mod_poly import classical_modular_polynomial
from test_j_map import points_modulo_p
from test_mordell_weil import D10, paper_points

from modsym_gl2.all import CuspForms, GammaG, Gamma_ns, Gamma_ns_plus, Gamma_sp_plus
from modsym_gl2.gl2zn import gl2_inv, gl2_mul
from modsym_gl2.maps import atkin_lehner_matrix, degeneracy_matrix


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


# The Atkin-Lehner involutions: the group G, the number Q, and primes p
ATKIN_LEHNER = {
    "X0(37), w_37": (GammaG(Gamma0(37)), 37, [3, 5, 7]),
    "X0(46), w_2": (GammaG(Gamma0(46)), 2, [3, 5, 7]),
    "X0(46), w_23": (GammaG(Gamma0(46)), 23, [3, 5, 7]),
    "X0(46), w_46": (GammaG(Gamma0(46)), 46, [3, 5]),
    "X0(67), w_67": (GammaG(Gamma0(67)), 67, [3, 5, 7]),
    "X0(74), w_37": (GammaG(Gamma0(74)), 37, [3, 5]),
    "B(13) x ns+(4)": (GammaG(Gamma0(13)).intersection(Gamma_ns_plus(4)), 13, [5, 7, 11]),
    "B(7) x ns+(5)": (GammaG(Gamma0(7)).intersection(Gamma_ns_plus(5)), 7, [11, 13]),
}


@pytest.mark.parametrize("name", list(ATKIN_LEHNER))
def test_atkin_lehner(name):
    G, Q, primes = ATKIN_LEHNER[name]
    w = G.atkin_lehner_involution(Q)
    assert w.cusp_forms()**2 == 1
    assert w.degree() == 1 and w.codomain() == w.domain()
    # W is congruent to (0, *; 0, 0) modulo Q
    W = w.matrix()
    assert W.det() == Q and W[0, 0] % Q == W[1, 0] % Q == W[1, 1] % Q == 0
    j = G.j_map()
    Phi = PolynomialRing(ZZ, "X,Y")(classical_modular_polynomial(Q)) if ZZ(Q).is_prime() else None
    for p in primes:
        for P in points_modulo_p(w.domain(), p):
            wP = w._image(P)
            assert w._image(wP) == w._normalized(P)
            a, b = j(P), j(wP)
            if Infinity in (a, b):
                # w_Q maps cusps to cusps
                assert a == b
            elif Phi is not None:
                assert Phi(a, b) == 0


def test_atkin_lehner_traces():
    "The traces agree with those of Sage, and w_2 w_23 = w_46 on X_0(46)."
    for N, Qs in ((37, [37]), (46, [2, 23, 46]), (67, [67]), (74, [2, 37, 74])):
        G = GammaG(Gamma0(N))
        S = ModularSymbols(Gamma0(N), 2, sign=1).cuspidal_subspace()
        for Q in Qs:
            A = G.atkin_lehner_involution(Q).cusp_forms()
            assert A.trace() == S.atkin_lehner_operator(Q).matrix().trace()
    G = GammaG(Gamma0(46))
    A = {Q: G.atkin_lehner_involution(Q).cusp_forms() for Q in (2, 23, 46)}
    assert A[2] * A[23] == A[23] * A[2] == A[46]


# The quotients of X_0(N) by Atkin-Lehner involutions: N and the numbers Q
QUOTIENTS = {
    "X0+(67)": (67, [67]),
    "X0+(97)": (97, [97]),
    "X0(46)/w_2": (46, [2]),
    "X0(46)/w_46": (46, [46]),
    "X0*(85)": (85, [5, 17]),
}


@pytest.mark.parametrize("name", list(QUOTIENTS))
def test_quotient_point_counts(name):
    N, Qs = QUOTIENTS[name]
    pi = GammaG(Gamma0(N)).quotient_map(Qs)
    assert pi.degree() == 2**len(Qs)
    C = pi.codomain()
    # the projection onto the invariant cusp forms
    S = ModularSymbols(Gamma0(N), 2, sign=1).cuspidal_subspace()
    P = S.hecke_matrix(1)
    for Q in Qs:
        P = P * (1 + S.atkin_lehner_operator(Q).matrix()) / 2
    assert P.trace() == pi.cusp_forms().nrows()
    for p in prime_range(3, 30):
        if N % p:
            if hasattr(C, "hyperelliptic_polynomials"):
                n = C.change_ring(GF(p)).count_points(1)[0]
            else:
                n = len(points_modulo_p(C, p))
            assert n == p + 1 - (S.hecke_matrix(p) * P).trace()


@pytest.mark.parametrize("name", list(QUOTIENTS))
def test_quotient_fibres(name):
    N, Qs = QUOTIENTS[name]
    G = GammaG(Gamma0(N))
    pi = G.quotient_map(Qs)
    automorphisms = pi.automorphisms()
    # the quotient map is invariant under the automorphisms
    for P in points_modulo_p(pi.domain(), 3):
        assert all(pi._image(w._image(P)) == pi._image(P) for w in automorphisms)
    C = pi.codomain()
    if hasattr(C, "hyperelliptic_polynomials"):
        points = [list(Q) for Q in C.rational_points(bound=10)]
    else:
        from sage.all import Curve
        points = [list(Q) for Q in Curve(C).rational_points(bound=10)]
    assert points
    for Q in points:
        F = pi.inverse_image(Q)
        y = pi._codomain_coordinates(Q)
        assert all(list(pi(P).coordinates()) == y for P in F)
        # the automorphisms permute the points of the fibre, and the stabilisers of the
        # geometric points have the same order
        assert all({w(P) for P in F} == set(F) for w in automorphisms)
        assert pi.degree() % sum(P.degree() for P in F) == 0


def test_quotient_isomorphisms():
    "X_0(121)/w_121 and X_D10(11)/w are isomorphic to X_sp+(11)."
    D = Gamma_sp_plus(11).hyperelliptic_model()
    C = GammaG(Gamma0(121)).quotient_map([121]).codomain()
    assert C.absolute_igusa_invariants_kohel() == D.absolute_igusa_invariants_kohel()
    w = D10.map_to(D10, [0, -1, 1, 0])
    pi = D10.quotient_map([w])
    C = pi.codomain()
    assert C.absolute_igusa_invariants_kohel() == D.absolute_igusa_invariants_kohel()
    # the inverse images of the rational points are the quadratic points of the paper
    points = C.rational_points(bound=10)
    assert len(points) == 6
    fibres = [pi.inverse_image(Q) for Q in points]
    assert all(len(F) == 1 and F[0].degree() == 2 for F in fibres)
    assert {F[0] for F in fibres} == set(paper_points())


def test_atkin_lehner_errors():
    with pytest.raises(ValueError, match="must be a divisor"):
        GammaG(Gamma0(46)).atkin_lehner_involution(4)
    with pytest.raises(ValueError, match="upper triangular"):
        Gamma_ns_plus(13).atkin_lehner_involution(13)
    with pytest.raises(ValueError, match="upper triangular"):
        GammaG(Gamma1(13)).atkin_lehner_involution(13)
    # the elements (b, g) of B(Z/3) x GL_2(Z/2) such that det(b) = sign(g)
    G = GammaG(6, [[1, 4, 0, 1], [5, 0, 0, 5], [1, 3, 3, 4], [2, 3, 3, 4]])
    with pytest.raises(ValueError, match="product"):
        atkin_lehner_matrix(G, 3)
    G = GammaG(Gamma0(37))
    with pytest.raises(ValueError, match="genus of the quotient"):
        G.quotient_map([37])
    with pytest.raises(ValueError, match="automorphisms"):
        G.quotient_map([GammaG(Gamma0(74)).atkin_lehner_involution(37)])


###############################################################################
# degeneracy maps
###############################################################################

# the groups G and H, the integer d, primes p, and discriminants of Heegner points on X_G
DEGENERACY = {
    "X0(46) -> X0(23), d = 2": (GammaG(Gamma0(46)), GammaG(Gamma0(23)), 2, [3, 5, 7], [-7, -15]),
    "X0(44) -> X0(22), d = 2": (GammaG(Gamma0(44)), GammaG(Gamma0(22)), 2, [3, 5, 17, 19], [-7, -28]),
    "X0(68) -> X0(34), d = 2": (GammaG(Gamma0(68)), GammaG(Gamma0(34)), 2, [3, 5], [-4]),
    "X0(69) -> X0(23), d = 3": (GammaG(Gamma0(69)), GammaG(Gamma0(23)), 3, [5, 7, 11], [-15, -20]),
    "X0(92) -> X0(46), d = 2": (GammaG(Gamma0(92)), GammaG(Gamma0(46)), 2, [3], [-7, -28]),
    "B(2) x sp+(11) -> sp+(11), d = 2": (GammaG(Gamma0(2)).intersection(Gamma_sp_plus(11)),
                                         Gamma_sp_plus(11), 2, [3, 5], [-7]),
    "B(2) x ns+(13) -> ns+(13), d = 2": (GammaG(Gamma0(2)).intersection(Gamma_ns_plus(13)),
                                         Gamma_ns_plus(13), 2, [3], [-7]),
}


@pytest.mark.parametrize("name", list(DEGENERACY))
def test_degeneracy_j_invariants(name):
    "j(P) and j(alpha_d(P)) belong to elliptic curves that are related by an isogeny of degree d."
    G, H, d, primes, discriminants = DEGENERACY[name]
    alpha = G.degeneracy_map(H, d)
    assert alpha.factor() == d
    assert alpha.degree() == G.projective_index() // H.projective_index()
    jG, jH = G.j_map(), H.j_map()
    Phi = PolynomialRing(ZZ, "X,Y")(classical_modular_polynomial(d))
    pairs = []
    for p in primes:
        for P in points_modulo_p(alpha.domain(), p):
            a, b = jG(P), jH(alpha._image(P))
            if Infinity in (a, b):
                # cusps map to cusps
                assert a == b
            else:
                pairs.append((a, b))
    for D in discriminants:
        for P in G.heegner_points(D):
            # compare in the field of the point
            x = list(P.coordinates())
            pairs.append((jG(x), jH(alpha._image(x))))
    assert all(Phi(a, b) == 0 for a, b in pairs)
    # The map changes some j-invariants. (For small primes p, the j-invariants modulo p are
    # often equal, and some Heegner points only have isogenies that do not change them.)
    assert any(a != b for a, b in pairs)


@pytest.mark.parametrize("name", ["X0(46) -> X0(23), d = 2", "X0(69) -> X0(23), d = 3",
                                  "B(2) x sp+(11) -> sp+(11), d = 2"])
def test_degeneracy_atkin_lehner(name):
    "If d is prime to the level of H, then alpha_d is the composition of w_d and alpha_1."
    G, H, d, primes, _ = DEGENERACY[name]
    alpha = G.degeneracy_map(H, d)
    pi, w = G.map_to(H), G.atkin_lehner_involution(d)
    assert G.degeneracy_map(H, 1) == pi
    # the pullback of differentials by pi o w is w^* pi^*
    assert alpha.cusp_forms() == pi.cusp_forms() * w.cusp_forms()
    for p in primes:
        for P in points_modulo_p(alpha.domain(), p):
            assert alpha._image(P) == pi._image(w._image(P))


def test_degeneracy_composition():
    "The maps X_0(92) -> X_0(46) -> X_0(23); 2 divides both levels."
    alpha = {(N, M, d): GammaG(Gamma0(N)).degeneracy_map(Gamma0(M), d)
             for N, M, ds in ((92, 46, [1, 2]), (46, 23, [1, 2]), (92, 23, [1, 2, 4])) for d in ds}
    A = {key: phi.cusp_forms() for key, phi in alpha.items()}
    assert A[92, 23, 1] == A[46, 23, 1] * A[92, 46, 1]
    assert A[92, 23, 2] == A[46, 23, 2] * A[92, 46, 1] == A[46, 23, 1] * A[92, 46, 2]
    assert A[92, 23, 4] == A[46, 23, 2] * A[92, 46, 2]
    for P in points_modulo_p(alpha[92, 23, 4].domain(), 3):
        assert alpha[92, 23, 4]._image(P) == alpha[46, 23, 2]._image(alpha[92, 46, 2]._image(P))


@pytest.mark.parametrize("N, M, d", [(46, 23, 2), (44, 22, 2), (69, 23, 3), (92, 23, 4), (68, 34, 2)])
def test_degeneracy_q_expansions(N, M, d):
    "The pullback of f(tau) d tau is d f(d tau) d tau."
    G, H = GammaG(Gamma0(N)), GammaG(Gamma0(M))
    A = G.degeneracy_map(H, d).cusp_forms()
    prec = 40
    f = G._model()[1] * vector(CuspForms(G, 2).q_expansion_basis(prec))
    g = H._model()[1] * vector(CuspForms(H, 2).q_expansion_basis(prec // d + 1))
    q = f[0].parent().gen()
    assert A * f == vector(d * h(q**d) + O(q**prec) for h in g)


@pytest.mark.parametrize("N, M", [(44, 22), (92, 46), (69, 23)])
def test_degeneracy_old_forms(N, M):
    "The pullbacks by all maps X_0(N) -> X_0(M) span the old forms that come from level M."
    G = GammaG(Gamma0(N))
    V = sum(G.degeneracy_map(Gamma0(M), d).cusp_forms().row_space() for d in divisors(N // M))
    assert V.dimension() == sum(dimension_new_cusp_forms(Gamma0(L), 2) * number_of_divisors(N // L)
                                for L in divisors(M))


def test_degeneracy_gamma1():
    """
    The map X_1(26) -> X_1(13). Since Gamma_1(2) = Gamma_0(2), there is the involution w_2 of
    X_1(26). If W = gamma diag(2, 1) is its matrix, then gamma is congruent to g diag(1/2, 1)
    modulo 13, with g in G. So pi o w_2 is alpha_2, followed by the diamond operator that
    belongs to the matrix diag(1/2, -1) modulo 13.
    """
    G, H = GammaG(Gamma1(26)), GammaG(Gamma1(13))
    pi, w = G.map_to(H), G.atkin_lehner_involution(2)
    B = pi.cusp_forms() * w.cusp_forms()
    # the automorphisms of X_1(13) that come from the normaliser: the diamond operators
    C = [tuple(int(x) for x in c.list()) for c in H.conjugators(H)]
    assert len(C) == 6
    assert [c for c in C if degeneracy_matrix(G, H, 2, c) == B] == [(7, 0, 0, 12)]
    alpha = G.degeneracy_map(H, 2, (7, 0, 0, 12))
    for p in (3, 5):
        for P in points_modulo_p(alpha.domain(), p):
            assert alpha._image(P) == pi._image(w._image(P))
    # the pullback of f(tau) d tau by alpha_2 is 2 f(2 tau) d tau
    A = G.degeneracy_map(H, 2).cusp_forms()
    prec = 40
    f = G._model()[1] * vector(CuspForms(G, 2).q_expansion_basis(prec))
    g = H._model()[1] * vector(CuspForms(H, 2).q_expansion_basis(prec // 2 + 1))
    q = f[0].parent().gen()
    assert A * f == vector(2 * h(q**2) + O(q**prec) for h in g)
