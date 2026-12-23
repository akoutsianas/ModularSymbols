"""
Tests for the period matrices of the Jacobians of modular curves.

The integrals over closed paths in the upper half plane are computed in a second way, only with
the Fourier expansions at the cusp at infinity, and the integrals over the Manin symbols must
satisfy the relations of Manin. The cycles are compared with the generators of Gamma_G that Sage
finds with a Farey symbol. The Hecke operators and complex conjugation act on the differentials
and on H_1(X_G, Z), and the period matrix must be compatible with them.

The intersection numbers of the cycles are computed from the graph of the Manin symbols on X_G.
Their matrix must have determinant one, and the bilinear relations of Riemann must hold. The
periods of the newforms with rational coefficients are compared with the period lattices of
elliptic curves and with the degrees of their modular parametrizations.

Maps between modular curves must map H_1(X_G, Z) to H_1(X_H, Z), and the isomorphism of Baran
between X_sp+(13) and X_ns+(13) must give an isomorphism of the lattices.
"""

from itertools import count, product

import pytest
from isomorphisms import isomorphism
from sage.all import QQ, ZZ, ComplexField, Cusp, Gamma0, Gamma1, Permutation, SL2Z, block_matrix, cremona_optimal_curves, imag_part, matrix, oo, prime_range, real_part, vector
from test_maps import MAPS
from test_mordell_weil import D10

from modsym_gl2 import periods
from modsym_gl2.all import GammaG, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus
from modsym_gl2.heegner import HeegnerPoints

PREC = 100

X0 = {N: GammaG(Gamma0(N)) for N in (26, 37)}

# four curves of genus three, the curve X_D10(11) of genus six, and five curves of genus two; the
# last group does not contain -1
GROUPS = [Gamma_ns_plus(13), Gamma_S4(13), Gamma_sp(8), GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]), D10,
          Gamma_sp_plus(11), Gamma_ns_plus(16), X0[26], X0[37], GammaG(Gamma1(13))]


def periods_and_cycles(G):
    "Return the period matrix, and the coordinates of the cycles in the space of modular symbols."
    P, cycles = G.period_matrix(PREC, cycles=True)
    return P, matrix(QQ, [x.element() for x in cycles])


def is_zero(A, error=1e-25):
    return all(abs(a) < error for a in A.list())


def lattice_coordinates(P, A):
    "Return the integral matrix X with A = P*X, if the columns of P are a basis of a lattice that contains those of A."
    P, A = (block_matrix([[B.apply_map(real_part)], [B.apply_map(imag_part)]]) for B in (P, A))
    X = P.solve_right(A)
    Y = X.apply_map(lambda x: x.round())
    assert is_zero(X - Y)
    return Y


def intersection_matrix(G):
    """
    Return the intersection numbers of the cycles.

    The paths x{0, oo}, for the cosets x of Gamma_G in SL2(Z), are the edges of a graph on X_G, whose
    vertices are the cusps. The edges at the cusp x(0) are those of x, xU, xU^2, ..., in clockwise
    order, where U = (1, 0; 1, 1). If two cycles leave the cusp along these edges with the
    multiplicities a_i and b_i, which are negative if they arrive there, then the cusp contributes
    sum_(i < j) (a_j b_i - a_i b_j)/2 to their intersection number.
    """
    C = periods_and_cycles(G)[1]
    H = G.to_even_subgroup()
    S, U = ([H.coset_index(x.matrix() * g) for x in H.coset_reps()]
            for g in (matrix(ZZ, 2, [0, -1, 1, 0]), matrix(ZZ, 2, [1, 0, 1, 1])))
    A = matrix(QQ, C.nrows(), H.index())
    for x, column in zip(G.modular_symbols().manin_symbols_basis(), C.columns()):
        # the edge of xS is the edge of x in the opposite direction
        j = H.coset_index(x.lift_to_sl2z())
        A.set_column(j, A.column(j) + column)
        A.set_column(S[j], A.column(S[j]) - column)
    E = matrix(QQ, C.nrows())
    for cusp in Permutation([j + 1 for j in U]).to_cycles():
        B = A.matrix_from_columns([j - 1 for j in cusp])
        X = B * matrix(QQ, len(cusp), lambda i, j: i < j) * B.transpose()
        E += (X.transpose() - X) / 2
    return E.change_ring(ZZ)


def hermitian_form(G):
    "Return the matrix of the integrals of i w_j conj(w_k) over X_G, for the basis w_1, ..., w_g."
    P, _ = periods_and_cycles(G)
    return -P.base_ring().gen() * P * intersection_matrix(G).inverse() * P.conjugate_transpose()


@pytest.mark.parametrize("G", GROUPS, ids=str)
def test_cycles(G):
    "The paths from oo to g(oo), for generators g of Gamma_G, generate the group H_1(X_G, Z)."
    _, C = periods_and_cycles(G)
    M = G.modular_symbols()
    X = C.solve_left(matrix(QQ, [M([Cusp(oo), Cusp(g.a(), g.c())]).element() for g in G.gens()]))
    assert X.denominator() == 1
    assert X.change_ring(ZZ).elementary_divisors()[:C.nrows()] == [1] * (2 * G.genus())


def closed_paths(G):
    """
    Return triples (a, c, d) with small c for matrices (a, b; c, d) in Gamma_G, and the classes of
    the paths from oo to a/c, which are a basis of H_1(X_G, Q).
    """
    M = G.modular_symbols()
    h = G.cusp_width(Cusp(oo))
    paths, classes = [], matrix(QQ, 0, M.dimension())
    for c in count(1):
        for a, d in product(range(h * c), repeat=2):
            if (a*d - 1) % c == 0 and SL2Z([a, (a*d - 1) // c, c, d]) in G:
                new = classes.stack(M([Cusp(oo), Cusp(a, c)]).element())
                if new.rank() > len(paths):
                    paths, classes = [*paths, (a, c, d)], new
                    if len(paths) == 2 * G.genus():
                        return paths, classes


@pytest.mark.parametrize("G", GROUPS, ids=str)
def test_closed_paths(G):
    """
    The matrix (a, b; c, d) maps z = (-d + i)/c to (a + i)/c. The integral of f dq/q over the path
    between these points follows from the Fourier expansion of f at the cusp at infinity alone.
    """
    P, C = periods_and_cycles(G)
    paths, classes = closed_paths(G)
    h = G.cusp_width(Cusp(oo))
    # the last term has the size exp(-2 pi n/(h c)) < 10^-13
    n = 5 * h * max(c for _, c, _ in paths)
    expansions = [w.q_expansion(n) for w in G.holomorphic_differentials().basis()]
    K = P.base_ring()
    F = expansions[0].base_ring()
    zeta = K(1) if F is QQ else K.zeta(F.gen().multiplicative_order())
    A = matrix(K, [[sum(b * zeta**j for j, b in enumerate(f[m].list())) / m for m in range(1, n)] for f in expansions])

    def integral(z):
        q = (2 * K.pi() * K.gen() * z / h).exp()
        return A * vector([q**m for m in range(1, n)])

    X = C.solve_left(classes)
    assert X.denominator() == 1
    for x, (a, c, d) in zip(X.rows(), paths):
        assert is_zero(P * x - integral((a + K.gen()) / c) + integral((-d + K.gen()) / c), 1e-10)


@pytest.mark.parametrize("G", GROUPS, ids=str)
def test_manin_relations(G):
    "The integrals over the sides of the triangle x(0), x(oo), x(1) add up to zero, for all cosets x."
    H = G.to_even_subgroup()
    symbols = [x.matrix() for x in H.coset_reps()]
    integrals = periods._manin_integrals(G._heegner(), [tuple(int(a) for a in x.list()) for x in symbols], 53)
    # the matrix R maps 0, oo, 1 to oo, 1, 0
    R = [H.coset_index(x * matrix(ZZ, 2, [1, -1, 1, 0])) for x in symbols]
    assert not is_zero(integrals)
    for j, k in enumerate(R):
        assert is_zero(integrals[j] + integrals[k] + integrals[R[k]], 1e-15)


@pytest.mark.parametrize("G", GROUPS, ids=str)
def test_hecke_operators(G):
    "The integral of T_p(w) over x is that of w over T_p(x), and complex conjugation acts on x as the star involution."
    P, C = periods_and_cycles(G)
    M = G.modular_symbols()
    for p in [p for p in prime_range(12) if G.level() % p][:3]:
        T = C.solve_left(C * M.hecke_matrix(p))
        assert T.denominator() == 1
        assert is_zero(G.holomorphic_differentials().hecke_matrix(p) * P - P * T.transpose())
    T = C.solve_left(C * M.star_involution().matrix())
    assert T.denominator() == 1 and T**2 == 1
    assert is_zero(P.conjugate() - P * T.transpose())


@pytest.mark.parametrize("G", GROUPS, ids=str)
def test_riemann_relations(G):
    "If E is the intersection matrix, then P E^(-1) P^t = 0, and -i P E^(-1) conj(P)^t is positive definite."
    P, _ = periods_and_cycles(G)
    E = intersection_matrix(G)
    assert E.det() == 1
    assert is_zero(P * E.inverse() * P.transpose())
    H = hermitian_form(G)
    assert all(H[:k, :k].det().real() > 1e-10 for k in range(1, G.genus() + 1))


@pytest.mark.parametrize("G", [*X0.values(), D10, Gamma_sp_plus(11), Gamma_sp(8)], ids=str)
def test_elliptic_curves(G):
    """
    Let w be a differential whose newform has rational coefficients. The periods of w generate a
    lattice L that is commensurable with the period lattice of the elliptic curve of the newform.
    The integral of i w conj(w) over X_G is two times the area of C/L times the degree of the map
    from X_G to C/L.

    The cusp forms on Gamma0(26) and Gamma0(37) are new. For these groups L is the period lattice of
    the optimal curve, and the degree is the one of its modular parametrization.
    """
    P, _ = periods_and_cycles(G)
    H = hermitian_form(G)
    for V in G.holomorphic_differentials().decomposition():
        f = V.newform()
        E, = (E for E in cremona_optimal_curves([f.level()]) if all(E.ap(p) == f[p] for p in prime_range(50)))
        lattice = E.period_lattice()
        for w in V.basis():
            v = w.vector()
            X = lattice_coordinates(matrix([lattice.basis(prec=PREC)]), 60 * matrix(v * P))
            # the lattice 60 L is generated by a*w1 and b*w2, for a basis w1, w2 of the lattice of E
            a, b = X.elementary_divisors()
            assert a * b != 0
            degree = v * H * v / (2 * lattice.complex_area(prec=PREC) * a * b / 60**2)
            assert abs(degree - degree.real().round()) < 1e-25
            if G in X0.values():
                assert a == b == 60 and degree.real().round() == E.modular_degree()


def map_on_homology(G, H, pi):
    """
    Return the matrix of the homomorphism from H_1(X_G, Z) to H_1(X_H, Z) for a map from X_G to X_H.

    The composition with its adjoint for the intersection numbers must be the degree of the map.
    """
    X = lattice_coordinates(periods_and_cycles(H)[0], pi.cusp_forms() * periods_and_cycles(G)[0])
    assert X * intersection_matrix(G).inverse() * X.transpose() * intersection_matrix(H) == pi.degree()
    return X


@pytest.mark.parametrize("name", ["D10 -> sp+(11)", "D10 -> D10", "X1(13) -> X1(13)", "conjugate -> ns+(13)"])
def test_maps(name):
    "These maps have degree one or are ramified of degree two, so they are surjective on the homology."
    G, H, c, _, _ = MAPS[name]
    X = map_on_homology(G, H, G.map_to(H, c))
    assert X.elementary_divisors() == [1] * (2 * H.genus())


@pytest.mark.parametrize("N, Q", [(26, 2), (26, 13), (37, 37)])
def test_atkin_lehner(N, Q):
    "The map w_Q is an involution."
    X = map_on_homology(X0[N], X0[N], X0[N].atkin_lehner_involution(Q))
    assert X != 1 and X**2 == 1


def test_baran():
    """
    The curves X_sp+(13) and X_ns+(13) are isomorphic. The isomorphism x -> A*x of the models maps the
    differentials to those of the other curve up to a common factor, which is 13.
    """
    G, H = Gamma_sp_plus(13), Gamma_ns_plus(13)
    A = isomorphism(*(list(X.canonical_model().defining_polynomials()) for X in (G, H)), 13)
    X = lattice_coordinates(periods_and_cycles(H)[0], 13 * A * periods_and_cycles(G)[0])
    assert X.transpose() * intersection_matrix(H) * X == intersection_matrix(G)


@pytest.mark.parametrize("G", [Gamma_ns_plus(13), Gamma_sp_plus(11)], ids=str)
def test_precision(G):
    "The error of an entry z is at most (1 + |z|)*2^(-prec)."
    exact, _ = periods_and_cycles(G)
    for prec in (1, 20, 53, 80):
        P = G.period_matrix(prec)
        assert P.base_ring() is ComplexField(prec)
        P = P.change_ring(exact.base_ring())
        assert all(abs(a - z) <= (1 + abs(z)) / 2**prec for a, z in zip(P.list(), exact.list()))


def test_number_of_terms(monkeypatch):
    """
    The Fourier expansions at the four cusps of X_0(26) are computed only once. If the first guess for
    the size of the coefficients is too small, then they are computed again with more terms.
    """
    G = GammaG(Gamma0(26))
    calls = []
    function = HeegnerPoints._fourier_coefficients
    monkeypatch.setattr(HeegnerPoints, "_fourier_coefficients", lambda *args: calls.append(args) or function(*args))
    P = G.period_matrix(PREC)
    assert sorted(k for _, k, _ in calls) == [0, 1, 2, 3]
    monkeypatch.setattr(periods, "COEFFICIENT_BOUND", 0.001)
    assert is_zero(P - G.period_matrix(PREC + 20))
    assert sorted(k for _, k, _ in calls[4:]) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_errors(monkeypatch):
    G = Gamma_sp_plus(11)
    for prec in (0, -53):
        with pytest.raises(ValueError, match="the precision must be positive"):
            G.period_matrix(prec)
    with pytest.raises(ValueError, match="the genus of the modular curve must be at least 2"):
        Gamma_ns_plus(11).period_matrix()
    with pytest.raises(ValueError, match="the determinants of G must be all units"):
        GammaG(7, [[-1, 0, 0, -1]]).period_matrix()
    monkeypatch.setattr(periods, "MAX_MEMORY", 10**5)
    with pytest.raises(ArithmeticError, match="too many Fourier coefficients are needed for"):
        G.period_matrix()
