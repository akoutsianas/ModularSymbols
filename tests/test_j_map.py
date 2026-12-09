"""
Tests for the maps from modular curves to the j-line.

The j-invariants of the points modulo p are compared with the action of Frobenius on the
torsion points of elliptic curves, the j-invariants of Heegner points with Hilbert class
polynomials, and the j-invariants of rational points with the literature.
"""

import itertools
from collections import Counter

import numpy as np
import pytest
from sage.all import (GF, QQ, ZZ, Curve, EllipticCurve, Gamma0, Gamma1, Infinity, Permutations,
                      hilbert_class_polynomial, identity_matrix, matrix, pari, random_matrix, set_random_seed,
                      sigma, vector)
from test_mordell_weil import D10, paper_points

from modsym_gl2.all import CuspForms, GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus
from modsym_gl2.j_map import short_relations


def points_modulo_p(X, p):
    """
    Return the points of a model of a modular curve over the field with p elements.
    """
    F = GF(p)
    if hasattr(X, 'hyperelliptic_polynomials'):
        return [list(P) for P in X.change_ring(F).rational_points()]
    n = len(X.ambient_space().gens())
    result = []
    for i in range(n):
        # the points (0 : ... : 0 : 1 : * : ... : *)
        free = n - i - 1
        x = np.array(list(itertools.product(range(p), repeat=free)), dtype=np.int64).reshape(p**free, free)
        x = np.concatenate([np.zeros((len(x), i), dtype=np.int64), np.ones((len(x), 1), dtype=np.int64), x], axis=1)
        for f in X.defining_polynomials():
            value = np.zeros(len(x), dtype=np.int64)
            for e, c in f.dict().items():
                term = np.full(len(x), int(F(c)), dtype=np.int64)
                for j, m in enumerate(e):
                    for _ in range(m):
                        term = term * x[:, j] % p
                value += term
            x = x[value % p == 0]
        result += [[F(int(c)) for c in row] for row in x]
    return result


def frobenius(j):
    """
    Return an integral matrix that describes the action of Frobenius on the torsion points of
    an elliptic curve with j-invariant j over a prime field. The j-invariant must not be 0 or
    1728.

    This is the matrix of Duke and Toth, The splitting of primes in division fields of elliptic
    curves, Experiment. Math. 11 (2002). Let a be the trace of Frobenius, and Delta the
    discriminant of the ring of endomorphisms over the prime field. Then a^2 - 4p = b^2 Delta.
    """
    p = j.parent().order()
    E = EllipticCurve(j=j)
    a = ZZ(E.trace_of_frobenius())
    if a == 0 and p % 4 == 3 and len(E(0).division_points(2)) == 4:
        # supersingular, and the endomorphisms are Z[(1 + sqrt(-p))/2]
        b = 2
    elif a == 0:
        b = 1
    else:
        b, = (b for b in range(1, 2*p) if (a**2 - 4*p) % b**2 == 0 and (a**2 - 4*p) // b**2 % 4 < 2
              and hilbert_class_polynomial((a**2 - 4*p) // b**2)(j) == 0)
    D = (a**2 - 4*p) // b**2
    d = D % 2
    M = matrix(ZZ, [[(a + b*d) // 2, b], [b*(D - d) // 4, (a - b*d) // 2]])
    assert M.trace() == a and M.det() == p
    return M


def rational_points_modulo_p(P, p):
    """
    Return the number of points over the field with p elements that belong to a closed point.
    """
    K = P.field()
    if K is QQ:
        return 1
    return sum(1 for q in K.primes_above(p) if q.residue_class_degree() == 1)


CURVES = [Gamma_ns_plus(13), Gamma_S4(13), Gamma_sp_plus(13), D10, Gamma_ns(11), Gamma_ns_plus(17),
          GammaG(Gamma0(43)), GammaG(Gamma0(64)), GammaG(Gamma1(17)), Gamma_sp(8),
          Gamma_ns_plus(4).intersection(Gamma_ns_plus(9)), GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]),
          Gamma_ns_plus(16), Gamma_sp_plus(11), GammaG(Gamma0(35)), GammaG(Gamma0(37)), GammaG(Gamma0(48)),
          GammaG(Gamma1(13)), Gamma_ns(9)]


@pytest.mark.parametrize("G", CURVES, ids=str)
def test_points_modulo_p(G):
    """
    Let E be an elliptic curve over the field with p elements, whose j-invariant is not 0 or
    1728. The points of the modular curve with the same j-invariant are the level structures
    on E that are fixed by Frobenius.
    """
    X = G._model()[0]
    j = G.j_map()
    H = G._heegner()
    N = int(G.level())
    hyperelliptic = hasattr(X, 'hyperelliptic_polynomials')
    for p in (2, 3, 5, 7, 11, 13):
        if N % p == 0 or (not hyperelliptic and p**(G.genus() - 1) > 3 * 10**5):
            continue
        count = Counter(j(P) for P in points_modulo_p(X, p))
        for x in GF(p):
            if x in (0, 1728):
                continue
            action = H._action(tuple(int(c) % N for c in frobenius(x).list()))
            assert count[x] == (action == np.arange(len(action))).sum(), (p, x)
        assert count[Infinity] == sum(rational_points_modulo_p(P, p) for P in H.cusps()), p


HEEGNER = [D10, Gamma_ns_plus(13), Gamma_S4(13), Gamma_sp_plus(11), GammaG(Gamma0(37)), GammaG(Gamma1(13)),
           Gamma_ns_plus(16), GammaG(Gamma0(35))]


@pytest.mark.parametrize("G", HEEGNER, ids=str)
def test_heegner_points(G):
    """
    The j-invariants of Heegner points are the zeros of Hilbert class polynomials.
    """
    j = G.j_map()
    H = G._heegner()
    for P in H.points(30, max_degree=4, cusps=True):
        if P.discriminant():
            assert hilbert_class_polynomial(P.discriminant())(j(P)) == 0
        else:
            assert j(P) == Infinity


def test_paper_points():
    """
    The quadratic points on X_D10(11) in Table 1 of arXiv:2501.17602.
    """
    j = D10.j_map()
    assert [j(P) for P in paper_points()] == [-3375, 16581375, Infinity, 8000, -884736, -884736000]


def test_rational_points_s4():
    """
    The rational points on X_S4(13), see Banwait and Cremona, Tetrahedral elliptic curves and
    the local-global principle for isogenies, Algebra & Number Theory 8 (2014).
    """
    G = Gamma_S4(13)
    j = G.j_map()
    values = {j(P) for P in Curve(G.canonical_model()).rational_points(bound=5)}
    assert values == {0, QQ(2**4 * 5 * 13**4 * 17**3) / 3**13, -QQ(2**12 * 5**3 * 11 * 13**4) / 3**13,
                      QQ(2**18 * 3**3 * 13**4 * 127**3 * 139**3 * 157**3 * 283**3 * 929) / (5**13 * 61**13)}


def test_rational_points_ns16():
    """
    The rational points on X_ns+(16). Two of them are not CM points, see Remark 1.4 in Rouse
    and Zureick-Brown, Elliptic curves over Q and 2-adic images of Galois, Res. Number Theory 1
    (2015).
    """
    G = Gamma_ns_plus(16)
    C = G.hyperelliptic_model()
    f, h = C.hyperelliptic_polynomials()
    j = G.j_map()
    values = {j([QQ(x), (QQ(w) - h(QQ(x))) / 2]) for x, w in pari.hyperellratpoints(4*f + h**2, 1000)}
    values |= {j(P) for P in C.points_at_infinity()}
    non_cm = {x for x in values if x not in (0, 1728, -3375, 8000, -32768, 54000, 287496, -884736, -12288000,
                                             16581375, -884736000, -147197952000, -262537412640768000)}
    assert non_cm == {-QQ(2**18 * 3 * 5**3 * 13**3 * 41**3 * 107**3) / 17**16,
                      -QQ(2**21 * 3**3 * 5**3 * 7 * 13**3 * 23**3 * 41**3 * 179**3 * 409**3) / 79**16}


def test_rational_points_x0_37():
    """
    The rational points on X_0(37): two cusps, and two points that belong to elliptic curves
    with isogenies of degree 37.
    """
    G = GammaG(Gamma0(37))
    j = G.j_map()
    values = [j(P) for P in G.hyperelliptic_model().rational_points(bound=10)]
    assert sorted(values, key=str) == sorted([Infinity, Infinity, -7 * 11**3, -7 * 137**3 * 2083**3], key=str)


@pytest.mark.parametrize("G", [Gamma_ns_plus(17), Gamma_sp_plus(13)], ids=str)
def test_rational_cm_points(G):
    """
    The rational points on X_ns+(17) are seven CM points, see Balakrishnan, Dogra, Müller,
    Tuitman and Vonk, Quadratic Chabauty for modular curves: algorithms and examples, Compos.
    Math. 159 (2023). Those on X_sp+(13) are six CM points and a cusp, see the same authors,
    Explicit Chabauty-Kim for the split Cartan modular curve of level 13, Ann. of Math. 189
    (2019).
    """
    j = G.j_map()
    values = {}
    for D in (-3, -4, -7, -8, -11, -12, -16, -19, -27, -28, -43, -67, -163):
        for P in G.heegner_points(D, max_degree=1):
            values[D] = j(P)
            assert hilbert_class_polynomial(D)(j(P)) == 0
    if G == Gamma_ns_plus(17):
        assert sorted(values) == [-163, -28, -27, -12, -11, -7, -3]
    else:
        assert sorted(values) == [-43, -27, -16, -12, -4, -3]
        assert [j(P) for P in G._heegner().cusps() if P.degree() == 1] == [Infinity]


@pytest.mark.parametrize("G", [Gamma_sp(8), GammaG(Gamma0(43)), GammaG(Gamma0(64)), GammaG(Gamma0(23)),
                               GammaG(Gamma0(37)), GammaG(Gamma0(35))], ids=str)
def test_fourier_expansions(G):
    """
    The rational functions are the Eisenstein series E_4 and E_6, with more Fourier
    coefficients than the computation used. (These groups have Fourier expansions with
    rational coefficients.)
    """
    E4, E6 = G.j_map().eisenstein_series()
    X, T = G._model()
    f = T * vector(CuspForms(G, 2).q_expansion_basis(200))
    q = f[0].parent().gen()
    h = CuspForms(G, 2).period()
    if hasattr(X, 'hyperelliptic_polynomials'):
        H = X.hyperelliptic_polynomials()[1]
        x = f[1] / f[0]
        y = (q*x.derivative() / f[0] - H(x)) / 2
        values = [f[0]**2 * E4.numerator()(x, y) / E4.denominator()(x, y),
                  f[0]**3 * E6.numerator()(x, y) / E6.denominator()(x, y)]
    else:
        values = [E.numerator()(*f) / E.denominator()(*f) for E in (E4, E6)]
    prec = min(E.prec() for E in values)
    assert prec > 100
    for E, c, k in zip(values, (240, -504), (3, 5)):
        # E can be a Laurent series
        assert E.valuation() == 0
        assert [E[n] for n in range(prec)] == [1 if n == 0 else c * sigma(n // h, k) if n % h == 0 else 0
                                               for n in range(prec)]


def test_groups_without_minus_one():
    """
    The groups G and <G, -1> have the same modular curve.
    """
    for G in (GammaG(Gamma1(13)), GammaG(Gamma1(16)), GammaG(Gamma1(17))):
        H = G.to_even_subgroup()
        assert not G.is_even() and G._model() == H._model()
        j, k = G.j_map(), H.j_map()
        for P in G._heegner().points(20, max_degree=2, cusps=True):
            assert j(P) == k(P)


def test_fields():
    """
    Points with coordinates in different fields, and invalid points.
    """
    G = Gamma_ns_plus(13)
    j = G.j_map()
    X = G.canonical_model()
    assert j([1, 1, 0]) == j((QQ(1), QQ(1), QQ(0))) == j(X([1, 1, 0])) == -3375
    P, = G.heegner_points(-20)
    assert j(P) == j(P.point()) == j(P.coordinates())
    assert j([GF(5)(1), 1, 0]) == GF(5)(-3375)
    with pytest.raises(ValueError, match="not on the modular curve"):
        j([1, 2, 3])
    with pytest.raises(ValueError, match="not on the modular curve"):
        j([0, 0, 0])
    with pytest.raises(ValueError, match="must not be 13"):
        j([GF(13)(1), 1, 0])
    # a hyperelliptic curve
    j = GammaG(Gamma0(37)).j_map()
    # the weights of the coordinates are 1, 3, 1
    assert j([-1, -1]) == j([-1, -1, 1]) == j([-2, -8, 2]) == -9317
    with pytest.raises(ValueError, match="not on the modular curve"):
        j([0, 1, 0])
    # the genus must be at least 2
    with pytest.raises(ValueError, match="at least 2"):
        Gamma_ns_plus(11).j_map()


def test_names():
    G = Gamma_S4(13)
    j, k = G.j_map(), G.j_map('x,y,z')
    R = k.domain().ambient_space().coordinate_ring()
    assert str(R.gens()) == '(x, y, z)'
    for E, F in zip(j.eisenstein_series(), k.eisenstein_series()):
        assert E.numerator()(*R.gens()) == F.numerator() and E.denominator()(*R.gens()) == F.denominator()


@pytest.mark.parametrize("seed", range(10))
def test_short_relations(seed):
    """
    Some rows of a random matrix are combinations of the other ones, with small coefficients.
    """
    set_random_seed(seed)
    n = ZZ.random_element(1, 20)
    r = ZZ.random_element(1, 10)
    W = random_matrix(ZZ, n, n + ZZ.random_element(1, 30), x=-10**20, y=10**20)
    C = random_matrix(ZZ, r, n, x=-5, y=6)
    order = [i - 1 for i in Permutations(n + r).random_element()]
    A = W.stack(C * W).matrix_from_rows(order)
    relations = (-C).augment(identity_matrix(ZZ, r)).matrix_from_columns(order)
    assert short_relations(A).row_module() == relations.row_module()
