"""
Tests for the holomorphic differentials on modular curves.

The differentials in the coordinates of the models are compared with the Fourier expansions of
the cusp forms, far beyond the precision that proves the formulas. On plane quartics F = 0 the
cubic form of the differentials must be a multiple of dF/dz. The decomposition under the Hecke
operators is compared with the coefficients of the newforms, and the Hecke operators must
commute with the pullbacks of differentials along maps between modular curves.

The local expansions at the cusp at infinity are compared with the Fourier expansions, the
orders of vanishing modulo p with the hyperelliptic formulas and with the intersection
multiplicities of hyperplanes, and the tiny integrals with the integrals of the Fourier
expansions. The tiny integrals must be additive in every residue disc, and they must be
compatible with the hyperelliptic involution.

The power series of the integrals in a residue disc must give the tiny integrals. The bounds of
Strassmann must be at least the numbers of known rational points and at most the bounds of
Chabauty and Coleman, and the zeros of the integrals in a residue disc must contain the known
rational points.
"""

import pytest
from sage.all import GF, QQ, ZZ, Gamma0, Gamma1, PolynomialRing, Qp, gcd, matrix, prime_range, vector
from test_maps import ATKIN_LEHNER, MAPS
from test_mordell_weil import D10

from modsym_gl2.all import GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus
from modsym_gl2.heegner import HeegnerPoints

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


def _cusp(G, D, prec):
    """
    The coordinates of the model as Fourier expansions, the Fourier expansions of the
    differentials, and the coordinates of the cusp at infinity.

    For a hyperelliptic model, the coordinates are the affine coordinates x, y and the
    weighted homogeneous coordinates X, Y, Z.
    """
    f = [w.q_expansion(prec) for w in D.basis()]
    if G not in HYPERELLIPTIC:
        m = min(h.valuation() for h in f)
        return f, f, f, [h[m] for h in f]
    q = f[0].parent().gen()
    g = len(f)
    _, H = D.model().hyperelliptic_polynomials()
    x = f[1] / f[0]
    y = (q * x.derivative() / f[0] - H(x)) / 2
    X, Y, Z = f[1], y * f[0]**(g + 1), f[0]
    m = min(X.valuation(), Z.valuation())
    return (x, y), (X, Y, Z), f, [(X / q**m)[0], (Y / q**(m*(g + 1)))[0], (Z / q**m)[0]]


def _value(h, z):
    "The value of a Fourier expansion h at q = z."
    h = h.power_series() if hasattr(h, 'power_series') else h
    return h.polynomial()(z)


def _lift(D, P, p, N, s):
    "A point with p-adic coordinates, whose reduction is P, where the local parameter is p*s."
    equations, _, _ = D._local_model()
    _, free, rows, dependent = D._chart(list(P))
    K = Qp(p, N)
    x = [K(ZZ(c)) for c in P]
    x[free] += p * s
    variables = equations[0].parent().gens()
    for _ in range(8):
        J = matrix(K, [[equations[r].derivative(variables[j])(*x) for j in dependent] for r in rows])
        e = J.solve_right(vector(K, [equations[r](*x) for r in rows]))
        for j, c in zip(dependent, e):
            x[j] -= c
    assert all(F(*x).valuation() >= N - 2 for F in equations)
    return x


LOCAL = [GammaG(Gamma0(43)), GammaG(Gamma0(97)), Gamma_S4(13), Gamma_ns_plus(13), Gamma_ns_plus(17), D10,
         GammaG(Gamma0(37)), Gamma_sp_plus(11), Gamma_ns_plus(16), GammaG(Gamma0(35))]


@pytest.mark.parametrize("G", LOCAL, ids=str)
def test_expansions_at_cusp(G):
    "At the cusp at infinity, the local expansion a(t) dt is f dq/q, where t is a series in q."
    D = G.holomorphic_differentials()
    coordinates, _, f, P = _cusp(G, D, 30)
    q = f[0].parent().gen()
    s = D.local_parameter(P)(*coordinates)
    s = s.power_series() if hasattr(s, 'power_series') else s
    assert s.valuation() == 1
    for w, h in zip(D.basis(), f):
        assert (w.expansion(P, 15)(s) * q * s.derivative() - h).add_bigoh(15) == 0


@pytest.mark.parametrize("G, p", [(GammaG(Gamma0(37)), 3), (GammaG(Gamma0(37)), 5), (Gamma_sp_plus(11), 5),
                                  (Gamma_sp_plus(11), 7), (Gamma_ns_plus(16), 3), (Gamma_ns_plus(16), 7),
                                  (GammaG(Gamma0(35)), 3)], ids=str)
def test_vanishing_orders_hyperelliptic(G, p):
    "The divisor of x^i dx/(2y + h(x)) is i div_0(x) + (g - 1 - i) div_infinity(x)."
    D = G.holomorphic_differentials()
    g = D.dimension()
    f, h = (P.change_ring(GF(p)) for P in D.model().hyperelliptic_polynomials())
    orders = [D.span([w]).vanishing_orders(p) for w in D.basis()]
    assert len(orders[0]) == D.model().change_ring(GF(p)).count_points(1)[0]
    for P in orders[0]:
        x, y, z = P
        if z:
            e = 2 if 2*y + h(x) == 0 else 1
            expected = [e * i if x == 0 else 0 for i in range(g)]
        else:
            e = 2 if (4*f + h**2).degree() == 2*g + 1 else 1
            expected = [e * (g - 1 - i) for i in range(g)]
        assert [n[P] for n in orders] == expected


@pytest.mark.parametrize("G, p", [(D10, 3), (D10, 5), (Gamma_ns_plus(13), 3), (GammaG(Gamma0(43)), 5)], ids=str)
def test_vanishing_orders_canonical(G, p):
    "The order of the differential of a linear form L at P is the intersection multiplicity of L = 0."
    D = G.holomorphic_differentials()
    g = D.dimension()
    X = D.model()
    S = X.ambient_space().coordinate_ring().change_ring(GF(p))
    curve = S.ideal([S(F) for F in X.defining_polynomials()])
    differentials = D.basis() + [V.basis()[0] for V in D.decomposition()] + [D([1] * g), D(range(1, g + 1))]
    for w in differentials:
        orders = D.span([w]).vanishing_orders(p)
        v = w.vector()
        L = S(w.polynomial() * v.denominator() / gcd(v.denominator() * v))
        components = (curve + S.ideal([L])).primary_decomposition()
        for P, n in orders.items():
            ideal = S.ideal([S.gen(i) * P[j] - S.gen(j) * P[i] for i in range(g) for j in range(i)])
            assert n == sum(Q.hilbert_polynomial() for Q in components if Q.radical() == ideal)


@pytest.mark.parametrize("G, p", [(GammaG(Gamma0(43)), 3), (GammaG(Gamma0(43)), 5), (GammaG(Gamma0(97)), 3),
                                  (GammaG(Gamma0(37)), 3), (GammaG(Gamma0(37)), 7), (Gamma_sp_plus(11), 5),
                                  (GammaG(Gamma0(35)), 3)], ids=str)
def test_tiny_integrals_at_cusp(G, p):
    "The integral of f dq/q from the cusp at infinity to the point q = z is sum a_n(f) z^n/n."
    D = G.holomorphic_differentials()
    N = 15
    _, coordinates, f, P = _cusp(G, D, 3*N + 30)
    K = Qp(p, N + 20)
    z = K(2 * p)
    Q = [_value(c, z) for c in coordinates]
    integrals = D.tiny_integrals(P, Q, prec=N)
    for a, h in zip(integrals, f):
        assert (a - sum(h[n] * z**n / n for n in range(1, h.prec()))).valuation() >= N


@pytest.mark.parametrize("G, p", [(D10, 3), (D10, 5), (Gamma_ns_plus(17), 3), (GammaG(Gamma0(97)), 3),
                                  (Gamma_sp_plus(11), 7), (GammaG(Gamma0(37)), 3), (Gamma_ns_plus(16), 7)], ids=str)
def test_tiny_integrals_additivity(G, p):
    "The tiny integrals are additive in every residue disc."
    D = G.holomorphic_differentials()
    N = 12
    for P in D.vanishing_orders(p):
        Q = [_lift(D, P, p, N + 20, s) for s in (0, 1, p + 2)]
        assert all(D.reduction(R, p) == P for R in Q)
        A = D.tiny_integrals(Q[0], Q[1], prec=N)
        B = D.tiny_integrals(Q[1], Q[2], prec=N)
        C = D.tiny_integrals(Q[0], Q[2], prec=N)
        assert all((a + b - c).valuation() >= N for a, b, c in zip(A, B, C))


@pytest.mark.parametrize("G", [GammaG(Gamma0(37)), Gamma_sp_plus(11), GammaG(Gamma0(35))], ids=str)
def test_tiny_integrals_weierstrass(G):
    "The hyperelliptic involution i gives int_P^i(P) w = -2 int_W^P w if W is a Weierstrass point."
    D = G.holomorphic_differentials()
    f, h = D.model().hyperelliptic_polynomials()
    p = next(p for p in prime_range(3, 100) if G.level() % p and (4*f + h**2).change_ring(GF(p)).roots())
    N = 12
    r = (4*f + h**2).change_ring(Qp(p, N + 20)).roots(multiplicities=False)[0]
    W = [r, -h(r) / 2, 1]
    for s in (1, p + 2):
        P = _lift(D, D.reduction(W, p), p, N + 20, s)
        assert D.local_parameter(P).numerator().degree() == 1 and P[2] == 1
        iP = [P[0], -P[1] - h(P[0]), P[2]]
        A = D.tiny_integrals(P, iP, prec=N)
        B = D.tiny_integrals(W, P, prec=N)
        assert all((a + 2*b).valuation() >= N for a, b in zip(A, B))


def test_tiny_integrals_rational():
    "The tiny integrals between rational points are the sums of the rational expansions."
    D = Gamma_ns_plus(17).holomorphic_differentials()
    P, Q = [-2/QQ(5), 4/QQ(5), 2/QQ(5), 3/QQ(5), 6/QQ(5), 1], [-1, -1, 1, 0, 0, 1]
    tau = D.local_parameter(P)(*Q)
    assert tau.valuation(3) == 1
    integrals = D.tiny_integrals(P, Q, 3, 20)
    for a, w in zip(integrals, D.basis()):
        b = sum(c * tau**(k + 1) / (k + 1) for k, c in enumerate(w.expansion(P, 40).list()))
        assert (a - b).valuation() >= 20


def _rational_points(G, D):
    "Rational points of the model: rational cusps and CM points, and a search on hyperelliptic models."
    points = [P.coordinates() for P in HeegnerPoints(G).points(100, 1, cusps=True)]
    if G in HYPERELLIPTIC:
        f, h = D.model().hyperelliptic_polynomials()
        y = PolynomialRing(QQ, 'y').gen()
        for a in range(-20, 21):
            for b in range(1, 21):
                if gcd(a, b) == 1:
                    points += [[a / QQ(b), c] for c in (y**2 + h(a / QQ(b)) * y - f(a / QQ(b))).roots(QQ, False)]
        g = D.dimension()
        points += [[1, c, 0] for c in (y**2 + h[g + 1] * y - f[2*g + 2]).roots(QQ, False)]
    # remove the points that were found twice
    return list({tuple(D._local_data(D._coordinates(P))[0]): P for P in points}.values())


@pytest.mark.parametrize("G", [GammaG(Gamma0(37)), GammaG(Gamma0(43)), GammaG(Gamma0(97))], ids=str)
def test_chabauty_bounds(G):
    "The bounds of Chabauty and Coleman are at least the numbers of known rational points."
    D = G.holomorphic_differentials()
    V = D.rank_zero_subspace()
    points = _rational_points(G, D)
    assert len(points) >= {37: 4, 43: 2, 97: 2}[G.level()]
    for p in [p for p in prime_range(3, 14) if G.level() % p]:
        bounds = V.chabauty_bounds(p)
        orders = V.vanishing_orders(p)
        assert all(bounds[P] == (n + 1 if n < p - 2 else bounds[P]) for P, n in orders.items())
        reductions = [D.reduction(P, p) for P in points]
        assert all(reductions.count(P) <= bounds[P] for P in set(reductions))


def test_siksek_matrix():
    "The quadratic point of discriminant -7 on X_D10(11) satisfies the criterion of Siksek modulo 3."
    D = D10.holomorphic_differentials()
    V = D.rank_zero_subspace()
    P, = D10.heegner_points(-7)
    K = P.field()
    F = K.residue_field(K.prime_above(3))
    assert F.cardinality() == 9
    Q = [F(c) for c in P.coordinates()]
    M = V.expansion_matrix(Q, 2)
    assert M.ncols() == 2 and M.nrows() == V.dimension()
    assert M.matrix_from_columns([0]).augment(V.expansion_matrix([c**3 for c in Q], 1)).rank() == 2


@pytest.mark.parametrize("G, p", [(D10, 5), (Gamma_ns_plus(17), 3), (GammaG(Gamma0(97)), 3), (Gamma_sp_plus(11), 7),
                                  (GammaG(Gamma0(37)), 5)], ids=str)
def test_integrals_in_disc(G, p):
    "The power series of the integrals in a residue disc give the tiny integrals."
    D = G.holomorphic_differentials()
    N = 10
    for P in D.vanishing_orders(p):
        Q = [_lift(D, P, p, N + 20, s) for s in (0, 1, p + 2)]
        f = D.integrals_in_disc(Q[0], prec=N)
        K = f[0].base_ring()
        for s, R in zip((1, p + 2), Q[1:]):
            integrals = D.tiny_integrals(Q[0], R, prec=N)
            assert all((h(K(p * s)) - a).valuation() >= N for h, a in zip(f, integrals))


@pytest.mark.parametrize("G, primes", [(GammaG(Gamma0(37)), [3, 5, 7, 11]), (GammaG(Gamma0(43)), [3, 5, 7]),
                                       (Gamma_sp_plus(11), [3, 5, 7, 13]), (GammaG(Gamma0(97)), [3])], ids=str)
def test_disc_bound(G, primes):
    "The bounds of Strassmann are between the numbers of known points and the bounds of Coleman."
    D = G.holomorphic_differentials()
    V = D.rank_zero_subspace()
    points = _rational_points(G, D)
    for p in primes:
        coleman = V.chabauty_bounds(p)
        reductions = [D.reduction(P, p) for P in points]
        for P, n in coleman.items():
            known = [Q for Q, R in zip(points, reductions) if R == P]
            m = V.disc_bound(known[0] if known else [GF(p)(c) for c in P], p)
            assert len(known) <= m <= n
            if known:
                zeros = V.zeros_in_disc(known[0], p, 12)
                assert len(known) <= len(zeros) <= m
                K = Qp(p, 12)
                for Q in known:
                    Q = D._local_data(D._coordinates([K(c) for c in Q]))[0]
                    assert any(all((a - b).valuation() >= 6 for a, b in zip(Q, R)) for R in zeros)
