"""
Tests for the search for rational points of bounded height.

The three algorithms are compared with each other, with naive searches and with the function
sieve of Sage, also on random curves, on reducible curves, and on curves in a line or a plane
of a projective space. On the models of the modular curves of the file lmfdb_points.json, the
search must find the rational points that the LMFDB lists. Over number fields, the p-adic
method is compared with the enumeration of Sage, and with the points of degree two of
X_D10(11). The bounds for the heights are small, so that the tests are fast.
"""

from itertools import combinations, product
from random import Random

import pytest
from sage.all import AA, GF, QQ, ZZ, AffineSpace, Gamma0, HyperellipticCurve, NumberField, PolynomialRing, ProjectiveSpace, QuadraticField, RealField, gcd, identity_matrix, matrix, oo, vector
from sage.schemes.projective.projective_rational_point import sieve
from test_lmfdb import POINTS, group, label, maps_to_our_model
from test_mordell_weil import D10

from modsym_gl2.all import Gamma_ns_plus, GammaG
from modsym_gl2.points import _critical_values, _Equations, _LatticeSearch, _projection, _real_points, _smooth_modulo, elkies_points, padic_points, rational_points, ratpoints


def normalize(P, hyperelliptic=False, genus=None):
    """
    Return the coordinates of a point, scaled such that the last nonzero coordinate is 1. The
    coordinates of a point of a hyperelliptic curve of genus g have the weights 1, g + 1, 1.
    """
    P = [QQ(a) for a in P]
    if hyperelliptic:
        c = 1 / (P[2] if P[2] else P[0])
        return (c * P[0], c**(genus + 1) * P[1], c * P[2])
    i = max(k for k, a in enumerate(P) if a)
    return tuple(a / P[i] for a in P)


def height(P, hyperelliptic=False):
    "Return the height of a point, see modsym_gl2.points."
    P = [QQ(a) for a in P]
    if hyperelliptic:
        if P[2] == 0:
            return 1
        x = P[0] / P[2]
        return max(abs(x.numerator()), x.denominator())
    d = ZZ(1)
    for a in P:
        d = d.lcm(a.denominator())
    x = [ZZ(a * d) for a in P]
    return max(abs(a) for a in x) // gcd(x)


def naive_hyperelliptic(C, B):
    "Return the normalized coordinates of the points of C whose height is at most B."
    f, h = C.hyperelliptic_polynomials()
    g = C.genus()
    points = set()
    for b in range(1, B + 1):
        for a in range(-B, B + 1):
            if gcd(a, b) != 1:
                continue
            x = QQ(a) / b
            d = 4 * f(x) + h(x)**2
            if d.is_square():
                for w in {d.sqrt(), -d.sqrt()}:
                    points.add((x, (w - h(x)) / 2, QQ(1)))
    # the points at infinity are (1 : y : 0) with y^2 + h_{g+1} y = f_{2g+2}
    hc, fc = h[g + 1], f[2 * g + 2]
    d = hc**2 + 4 * fc
    if d.is_square():
        for w in {d.sqrt(), -d.sqrt()}:
            points.add((QQ(1), (w - hc) / 2, QQ(0)))
    return points


R = PolynomialRing(QQ, "x")
x = R.gen()
HYPERELLIPTIC = [
    (x**6 - 3 * x**4 + x**2 + 1, 0),
    (x**5 - x + 1, 0),
    (-x**6 - 3 * x**5 - 6 * x**4 - 7 * x**3 - 5 * x**2 - 2 * x, 1),
    (x**7 - 2 * x**6 + x**5 - 3 * x**4 - x**3 - 2 * x**2 - x, x**4 + x**2 + 1),
    (x**6 + 2 * x**5 - 7 * x**2 + 4, x**3 + x),
    (4 * x**6 + 1, 0),
    ((x**6 - 3 * x**4 + x**2 + 1) / 4, 0),
    (x**6 + 2 * x**5 - 7 * x**2 + 4, (x**3 + x) / 2),
]


@pytest.mark.parametrize("f, h", HYPERELLIPTIC)
def test_ratpoints(f, h):
    "ratpoints agrees with a naive search."
    C = HyperellipticCurve(f, h)
    for B in (1, 2, 7, 30):
        found = [normalize(P, True, C.genus()) for P in ratpoints(C, B)]
        assert len(found) == len(set(found))
        assert set(found) == naive_hyperelliptic(C, B)


P2 = ProjectiveSpace(QQ, 2, "x,y,z")
X, Y, Z = P2.gens()
P3 = ProjectiveSpace(QQ, 3, "x0,x1,x2,x3")
X0, X1, X2, X3 = P3.gens()
P4 = ProjectiveSpace(QQ, 4, "y0,y1,y2,y3,y4")
CURVES = [
    ("conic", P2.subscheme(X**2 + Y**2 - Z**2), 20),
    ("cubic with two ovals", P2.subscheme(Y**2 * Z - X**3 + 7 * X * Z**2 - 6 * Z**3), 20),
    ("elliptic curve 11a3", P2.subscheme(Y**2 * Z + Y * Z**2 - X**3 + X**2 * Z), 20),
    ("Fermat quartic", P2.subscheme(X**4 + Y**4 - 17 * Z**4), 20),
    ("acnode", P2.subscheme((X**2 + Y**2) * Z**2 + X**4 + Y**4), 10),
    ("no real points", P2.subscheme(X**4 + Y**4 + Z**4), 10),
    ("twisted cubic", P3.subscheme([X0 * X2 - X1**2, X1 * X3 - X2**2, X0 * X3 - X1 * X2]), 10),
    ("genus one in P^3", P3.subscheme([X0**2 + X1**2 - X2**2 - X3**2, X0 * X1 - 2 * X2 * X3 + X3**2]), 10),
    ("rational normal quartic", P4.subscheme(matrix([P4.gens()[:4], P4.gens()[1:]]).minors(2)), 6),
]


@pytest.mark.parametrize("name, X, B", CURVES, ids=[c[0] for c in CURVES])
def test_projective_curves(name, X, B):
    "The p-adic method, the method of Elkies and the sieve of Sage agree."
    expected = sieve(X, B)
    assert padic_points(X, B) == expected
    assert elkies_points(X, B) == expected
    assert all(height(P) <= B for P in expected)


MODULAR_CURVES = {
    "X0(43)": (lambda: GammaG(Gamma0(43)), 100),
    "X0(38)": (lambda: GammaG(Gamma0(38)), 300),
    "Xns+(13)": (lambda: Gamma_ns_plus(13), 300),
    "44.110.4.a.1": (lambda: lmfdb_group("44.110.4.a.1"), 100),
    "55.72.5.a.1": (lambda: lmfdb_group("55.72.5.a.1"), 100),
}


def lmfdb_group(name):
    "Return the group of a curve of the file lmfdb_points.json."
    return group(next(curve for curve in POINTS if curve["label"] == name))


@pytest.mark.parametrize("name", MODULAR_CURVES)
def test_modular_curves(name):
    "The p-adic method and the method of Elkies agree on canonical models."
    G, B = MODULAR_CURVES[name][0](), MODULAR_CURVES[name][1]
    points = G.rational_points(B)
    assert points and G.rational_points(B, algorithm="elkies") == points
    assert G.rational_points(B, primes=[3, 5]) == points


def test_d10_11():
    "The curve X_D10(11) has no rational points, see the Mordell-Weil sieve."
    assert D10.rational_points(10**4) == []
    assert D10.rational_points(30, algorithm="elkies") == []


@pytest.mark.parametrize("curve", POINTS, ids=label)
def test_lmfdb_points(curve):
    """
    The rational points that the LMFDB lists are found. The file does not contain all rational
    points of every curve: for example, the rational cusps of X_0(23) and X_0(37), some points
    with complex multiplication, and the point (1/2 : -2 : 1) of 13.91.3.a.1, which is the curve
    X_S4(13), with the j-invariant 2^18 3^3 13^4 127^3 139^3 157^3 283^3 929/(5^13 61^13) of
    Banwait and Cremona.
    """
    G = group(curve)
    C = G._model()[0]
    hyperelliptic = curve["hyperelliptic"]
    genus = G.genus()
    f = maps_to_our_model(curve, C, G.level())[0]
    known = {normalize(f([QQ(a) for a in c.split(":")]), hyperelliptic, genus)
             for P in curve["points"] if P["degree"] == 1 for c in P["coordinates"]}
    bound = max([1000] + [height(P, hyperelliptic) for P in known])
    found = G.rational_points(bound)
    normalized = {normalize(P, hyperelliptic, genus) for P in found}
    assert len(normalized) == len(found)
    assert known <= normalized


ACNODE = Y**2 * Z - (X - Z)**2 * (X - 2 * Z)
CHANGES = [((0, 0, -1), (0, -1, 0), (1, -1, 0)), ((1, -1, 2), (0, 2, -1), (1, 2, 0))]


@pytest.mark.parametrize("M", CHANGES, ids=["M1", "M2"])
def test_acnode_in_a_critical_fibre(M):
    """
    The cubic y^2 z = (x - z)^2 (x - 2 z) has an acnode, an isolated real singular point, at
    (1 : 0 : 1). After these changes of coordinates, the acnode lies in the fibre of the projection
    over a critical value that is the simplest rational number of an interval between two critical
    values, so a method that samples the closed interval samples the fibre with the acnode. The
    fibres of the samples must not be over critical values, because an isolated singular point
    cannot be covered by tubes.
    """
    F = ACNODE(*(matrix(ZZ, M) * vector([X, Y, Z])))
    C = P2.subscheme(F)
    expected = sieve(C, 12)
    assert expected and padic_points(C, 12) == expected
    assert elkies_points(C, 12) == expected


def test_reducible_curves():
    "Components are allowed, also if they cross at real points, which are not rational here."
    C = P2.subscheme((X - Z) * (X**2 + Y**2 - 3 * Z**2))
    expected = sieve(C, 10)
    assert len(expected) > 20 and padic_points(C, 10) == expected and elkies_points(C, 10) == expected
    # a line in the real locus: its tubes lie in a plane, and the forms that vanish on the plane
    # have bounds that come only from the rounding errors
    C = P2.subscheme((X + Y) * (6 * X**2 - 11 * X * Y - 6 * Y**2 - X * Z - 7 * Y * Z + 3 * Z**2))
    expected = sieve(C, 10)
    assert len(expected) > 100 and elkies_points(C, 10) == expected and padic_points(C, 10) == expected
    # the arcs of the real locus of a line and a conic run into their two real crunodes
    L = P2.subscheme((-5 * X + 2 * Y - 4 * Z) * (-2 * X**2 + 15 * X * Y + 10 * Y**2 - 2 * X * Z - 3 * Y * Z - 4 * Z**2))
    assert elkies_points(L, 10) == sieve(L, 10)
    # the equations of the double conic have no real points
    D = P2.subscheme((X**2 + Y**2 + Z**2)**2)
    assert padic_points(D, 10) == []
    with pytest.raises(ValueError, match="reduced"):
        elkies_points(D, 10)


@pytest.mark.parametrize("name, C, B", [
    ("line", P3.subscheme([X2 - 2 * X0, X3 + X1]), 12),
    ("conic in a plane", P3.subscheme([X3, X0**2 + X1**2 - X2**2]), 15),
    ("oblique plane", P3.subscheme([X0 + X1 + 3 * X2 - 2 * X3, X0**2 + X1**2 - X2**2]), 12),
], ids=["line", "plane conic", "conic in an oblique plane"])
def test_curves_in_a_subspace(name, C, B):
    "The osculating spaces of a curve in a plane or a line do not span the space, which is no problem."
    expected = sieve(C, B)
    assert expected and padic_points(C, B) == expected
    assert elkies_points(C, B) == expected


HYPERPLANE_CURVES = [
    ("line y = x", P2.subscheme((X - Y) * (X**2 + Y**2 - 3 * Z**2)), 10),
    ("line x = 0", P2.subscheme(X * (X**2 + Y**2 - 2 * Z**2)), 10),
    ("two lines y = 2x, y = -x", P2.subscheme((Y - 2 * X) * (Y + X) * (X**2 + Y**2 + Z**2)), 10),
    ("lines modulo 17", P2.subscheme(X**4 + Y**4 - 17 * Z**4), 10),
    ("conic in x_1 = x_0", P3.subscheme([X1 - X0, X2 * X3 - X0**2]), 8),
    ("line x_0 = x_1 = 0", P3.subscheme([X0, X1]), 8),
    ("line and twisted cubic", P3.subscheme([f * q for f in (X1 - 2 * X0, X3 - X2)
                                             for q in (X0 * X2 - X1**2, X1 * X3 - X2**2, X0 * X3 - X1 * X2)]), 6),
]


@pytest.mark.parametrize("name, C, B", HYPERPLANE_CURVES, ids=[c[0] for c in HYPERPLANE_CURVES])
def test_components_in_the_hyperplanes(name, C, B):
    """
    The points modulo p are enumerated in the hyperplanes x_1 = a x_0 and in the subspaces x_0 =
    ... = x_(i-1) = 0; components of the curve in them are cut further, also modulo 17 for the
    quartic, whose reduction consists of four lines y = a x.
    """
    expected = sieve(C, B)
    assert expected and padic_points(C, B) == expected
    if name == "lines modulo 17":
        assert padic_points(C, B, primes=[17]) == expected
    assert padic_points(C, 4, field=NUMBER_FIELDS["Q(i)"]) == rational_points(C, 4, field=NUMBER_FIELDS["Q(i)"],
                                                                                algorithm="sieve")


SINGULAR_CURVES = [
    ("nodal cubic", P2.subscheme(Y**2 * Z - X**2 * (X + Z)), 30),
    ("cusp", P2.subscheme(Y**2 * Z - X**3), 30),
    ("tacnode", P2.subscheme((Y * Z - X**2) * (Y * Z + X**2)), 20),
    ("ordinary triple point", P2.subscheme((X**3 - 3 * X * Y**2) * Z + X**4 + Y**4), 20),
    ("ramphoid cusp", P2.subscheme(Y**2 * Z**3 - X**5), 20),
    ("branches tangent to order three", P2.subscheme((Y * Z**2 - X**3) * (Y * Z**2 + X**3)), 20),
    ("two ellipses", P2.subscheme((X**2 + 4 * Y**2 - 4 * Z**2) * (4 * X**2 + Y**2 - 4 * Z**2)), 20),
    ("nodal intersection of two quadrics", P3.subscheme([X0 * X3 - X1**2 + 2 * X2**2, X0 * X3 + X1 * X2 - X0**2]), 8),
]


@pytest.mark.parametrize("name, C, B", SINGULAR_CURVES, ids=[c[0] for c in SINGULAR_CURVES])
def test_singular_curves(name, C, B):
    """
    The method of Elkies puts boxes around the real singular points, whose points are enumerated
    directly; the tubes near a box are thinner than the distances between the branches at its
    boundary, which are small if the branches are tangent.
    """
    expected = sieve(C, B)
    assert expected and elkies_points(C, B) == expected and padic_points(C, B) == expected


def random_singular_quartic(rng):
    "Return a random plane quartic with a double point at a random rational point."
    while True:
        # z^2 q2 + z q3 + q4 has a double point at (0 : 0 : 1), with the tangent cone q2 = 0
        q = [sum(rng.randint(-3, 3) * X**i * Y**(d - i) for i in range(d + 1)) for d in (2, 3, 4)]
        F = Z**2 * q[0] + Z * q[1] + q[2]
        M = matrix(ZZ, 3, 3, [rng.randint(-2, 2) for _ in range(9)])
        if M.det() and q[0] and F.is_squarefree():
            return P2.subscheme(F(*(M * vector([X, Y, Z]))))


def test_random_singular_curves():
    """
    Random plane quartics with a double point at a random rational point, which is a crunode or
    an acnode, and random products of two conics, whose components cross.
    """
    rng = Random(int(2027))
    S = P2.coordinate_ring()
    curves = [random_singular_quartic(rng) for _ in range(4)]
    while len(curves) < 6:
        F = random_form(rng, S, 2, random_points(rng, 2, 3, 3)) * random_form(rng, S, 2, random_points(rng, 2, 3, 3))
        if F.is_squarefree():
            curves.append(P2.subscheme(F))
    for C in curves:
        expected = sieve(C, 10)
        assert elkies_points(C, 10) == expected, C
        assert padic_points(C, 10) == expected, C


def test_unbalanced_equations():
    "The Jacobian matrix of the equations is well conditioned, whatever the generators of the ideal are."
    q1, q2, q3 = X0 * X2 - X1**2, X1 * X3 - X2**2, X0 * X3 - X1 * X2
    expected = sieve(P3.subscheme([q1, q2, q3]), 10)
    for equations in ([q1, q2 + 10**12 * q3, q3], [q1 + 10**8 * q3, q2, q3],
                      [q1, q2 + 10**12 * q3, q3 + 10**6 * q1 + 7 * q2]):
        C = P3.subscheme(equations)
        assert padic_points(C, 10) == expected
        assert elkies_points(C, 10) == expected


def elimination_critical_values(curve, l0, l1):
    "Return the critical values of a projection with an elimination ideal and all the minors, as before."
    S = l0.parent()
    x = S.gens()
    F = [S(f) for f in curve.equations]
    J = [[f.derivative(xi) for xi in x] for f in F]
    L = [[form.monomial_coefficient(xi) for xi in x] for form in (l0, l1)]
    minors = [matrix(S, [J[r] for r in rows] + L).det() for rows in combinations(range(len(F)), len(x) - 2)]
    T = PolynomialRing(QQ, list(S.variable_names()) + ["t"])
    U = PolynomialRing(QQ, "t")
    E = T.ideal([T(f) for f in F + minors] + [T(l0) - 1, T(l1) - T.gens()[-1]])
    delta = U.zero()
    for g in E.elimination_ideal(list(T.gens()[:-1])).gens():
        delta = delta.gcd(g.univariate_polynomial(U))
    return delta.radical().monic()


def test_critical_values_and_fibres(monkeypatch):
    """
    The critical values and the real points of the fibres of the projection, which the method of
    Elkies computes with the quotient ring of a Groebner basis, agree with an elimination ideal and
    with ``variety(AA)``, on random plane quartics, smooth and singular, and on the rational normal
    quartic; with random subsets of its equations, the critical values include the true ones.
    """
    rng = Random(int(2028))
    curves = [P4.subscheme(matrix([P4.gens()[:4], P4.gens()[1:]]).minors(2))]
    while len(curves) < 3:
        F = random_form(rng, P2.coordinate_ring(), 4, random_points(rng, 2, 4, 3))
        if F and F.is_squarefree():
            curves.append(P2.subscheme(F))
    curves += [random_singular_quartic(rng) for _ in range(2)]
    for C in curves:
        curve = _Equations(C)
        l0, l1 = _projection(curve)
        S = l0.parent()
        delta = _critical_values(curve, l0, l1)[0]
        assert delta == elimination_critical_values(curve, l0, l1), C
        F = [S(f) for f in curve.equations]
        for t in [QQ(rng.randint(-20, 20)) / rng.randint(1, 5) for _ in range(3)]:
            if delta(t):
                ideal = S.ideal(F + [l0 - 1, l1 - t])
                expected = [[P[xi] for xi in S.gens()] for P in ideal.variety(AA)]
                assert _real_points(ideal) == sorted(expected, key=lambda P: [float(a) for a in P]), (C, t)
    curve = _Equations(curves[0])
    l0, l1 = _projection(curve)
    delta = _critical_values(curve, l0, l1)[0]
    monkeypatch.setattr("modsym_gl2.points.CRITICAL_SUBSETS", 0)
    assert delta.divides(_critical_values(curve, l0, l1)[0])


def test_smoothness_modulo_primes():
    """
    The test of smoothness modulo prime numbers, which avoids the singular points over the rational
    numbers, never says that a singular curve is smooth; it says that random smooth curves are smooth.
    """
    rng = Random(int(2029))
    S = P2.coordinate_ring()
    singular = [C for _, C, _ in SINGULAR_CURVES] + [random_singular_quartic(rng) for _ in range(4)]
    while len(singular) < 16:
        # two conics, which meet at four points, often not rational or not real
        F = random_form(rng, S, 2, random_points(rng, 2, 3, 3)) * random_form(rng, S, 2, random_points(rng, 2, 2, 3))
        if F.is_squarefree():
            singular.append(P2.subscheme(F))
    smooth = [P4.subscheme(matrix([P4.gens()[:4], P4.gens()[1:]]).minors(2))]
    while len(smooth) < 6:
        F = random_form(rng, S, rng.choice([3, 4]), random_points(rng, 2, 3, 3))
        if F and F.is_squarefree() and P2.subscheme(F).is_smooth():
            smooth.append(P2.subscheme(F))
    for C, expected in [(C, False) for C in singular] + [(C, True) for C in smooth]:
        F = list(C.defining_polynomials())
        n = C.ambient_space().dimension()
        assert any(_smooth_modulo(F, n, p) for p in (32003, 31991)) == expected, C


def test_wrong_input():
    "The schemes must be curves in a projective space over the rational numbers."
    S = PolynomialRing(GF(7), "u")
    with pytest.raises(ValueError, match="defined over QQ"):
        ratpoints(HyperellipticCurve(S.gen()**6 + S.gen()**3 + 1), 10)
    A = AffineSpace(QQ, 2, "u,v")
    for algorithm in (padic_points, elkies_points):
        with pytest.raises(ValueError, match="projective space over QQ"):
            algorithm(A.subscheme([A.gen(0)**2 + A.gen(1)**2 - 1]), 10)
        with pytest.raises(ValueError, match="projective space over QQ"):
            algorithm(ProjectiveSpace(GF(7), 2, "x,y,z").subscheme([]), 10)
        # a surface and a point
        for equations in ([X0], [X0, X1, X2]):
            with pytest.raises(ValueError, match="must be a curve"):
                algorithm(P3.subscheme(equations), 10)


def random_form(rng, ring, degree, points):
    "Return a form of the given degree with small random coefficients that vanishes at the points."
    monomials = ring.monomials_of_degree(degree)
    kernel = matrix(ZZ, [[m(*p) for m in monomials] for p in points]).right_kernel_matrix(basis="LLL")
    for _ in range(20):
        v = sum(rng.randint(-2, 2) * row for row in kernel.rows())
        if v:
            return sum(c * m for c, m in zip(v, monomials))


def random_points(rng, n, k, height):
    "Return k different points of a projective space, with coprime integral coordinates."
    points = {}
    while len(points) < k:
        v = [rng.randint(-height, height) for _ in range(n + 1)]
        if gcd(v) == 1 and any(v):
            points[normalize(v)] = v
    return list(points.values())


def test_random_curves():
    """
    The methods agree with the sieve on random plane curves of degree three and four through some
    points, and on random intersections of two quadrics in P^3. Some of these curves have
    components in a hyperplane x_1 = a x_0, or two real branches that cross, and both methods
    accept them; the method of Elkies only refuses curves that are not reduced.
    """
    rng = Random(2026)
    results = {"padic": 0, "elkies": 0}
    curves = []
    for degree, count in [(3, 4), (4, 2)]:
        while count:
            F = random_form(rng, P2.coordinate_ring(), degree, random_points(rng, 2, degree + 2, 4))
            if F and F.is_squarefree():
                curves.append(P2.subscheme(F))
                count -= 1
    while len(curves) < 8:
        points = random_points(rng, 3, 3, 3)
        q = [random_form(rng, P3.coordinate_ring(), 2, points) for _ in range(2)]
        if all(q):
            C = P3.subscheme(q)
            if C.dimension() == 1:
                curves.append(C)
    for C in curves:
        B = 10 if C.ambient_space().dimension() == 2 else 6
        expected = sieve(C, B)
        for name, algorithm in [("padic", padic_points), ("elkies", elkies_points)]:
            try:
                assert algorithm(C, B) == expected
                results[name] += 1
            except ValueError as e:
                assert name == "elkies" and "reduced" in str(e), (C, e)
    assert results["padic"] == len(curves) and results["elkies"] >= len(curves) - 1


T = PolynomialRing(QQ, "t").gen()
NUMBER_FIELDS = {
    "Q(i)": QuadraticField(-1, "i"),  # units of finite order
    "Q(sqrt(-23))": QuadraticField(-23, "b"),  # class number 3
    "Q(sqrt(10))": QuadraticField(10, "c"),  # class number 2 and a unit of infinite order
    "Q(cbrt(2))": NumberField(T**3 - 2, "d"),  # degree 3, one real and one complex place
}
NUMBER_FIELD_CURVES = {
    "elliptic curve 37a": P2.subscheme(Y**2 * Z + Y * Z**2 - X**3 + X * Z**2),
    "Fermat quartic": P2.subscheme(X**4 + Y**4 - Z**4),
    "conic": P2.subscheme(X**2 + Y**2 - 2 * Z**2),
    "line and conic": P2.subscheme((X - Z) * (X**2 + Y**2 - 3 * Z**2)),
    "twisted cubic": P3.subscheme([X0 * X2 - X1**2, X1 * X3 - X2**2, X0 * X3 - X1 * X2]),
    "genus one in P^3": P3.subscheme([X0**2 + X1**2 - X2**2 - X3**2, X0 * X1 - 2 * X2 * X3 + X3**2]),
    "line in P^3": P3.subscheme([X2 - 2 * X0, X3 + X1]),
}


def relative_height(P):
    "Return the relative height of a point over a number field, as a real number."
    coordinates = list(P)
    K = coordinates[0].parent()
    R = RealField(100)
    r1 = K.signature()[0]
    H = R(1)
    for k, phi in enumerate(K.places(prec=100)):
        H *= max(abs(phi(c)) for c in coordinates)**(1 if k < r1 else 2)
    return H / R(K.ideal(coordinates).norm())


@pytest.mark.parametrize("field", NUMBER_FIELDS, ids=list(NUMBER_FIELDS))
@pytest.mark.parametrize("curve", NUMBER_FIELD_CURVES, ids=list(NUMBER_FIELD_CURVES))
def test_points_over_number_fields(curve, field):
    """
    Over number fields, the p-adic method agrees with the enumeration of Sage, also on rational
    and reducible curves, which have many points, and on a line in P^3. The enumeration is slow
    in P^3 (about 20 s for the bound 5 over Q(i)), so the bound is 4 there.
    """
    C, K = NUMBER_FIELD_CURVES[curve], NUMBER_FIELDS[field]
    B = 5 if C.ambient_space().dimension() == 2 else 4
    points = padic_points(C, B, field=K)
    assert points == rational_points(C, B, field=K, algorithm="sieve")
    assert all(relative_height(P) <= B * (1 + 1e-20) for P in points)
    # the rational points of height h have the relative height h^d
    rational = [P for P in padic_points(C, int(B**(1 / K.degree()) + 1e-9)) if C(K)(list(P)) in points]
    assert len(rational) == len([P for P in points if all(c in QQ for c in P)])


def test_d10_11_quadratic_points():
    """
    The points of X_D10(11) over the fields of the paper: two cusps over Q(sqrt(-11)), of relative
    height 3, and two points with complex multiplication by the order of discriminant -7 over
    Q(sqrt(77)), of relative height about 8.9. Over other fields there are no points.
    """
    j = D10.j_map()
    points = D10.rational_points(5, field=QuadraticField(-11, "a"))
    assert len(points) == 2 and all(j(list(P)) == oo for P in points)
    assert all(abs(relative_height(P) - 3) < 1e-20 for P in points)
    points = D10.rational_points(10, field=QuadraticField(77, "a"))
    assert len(points) == 2 and all(j(list(P)) == -3375 for P in points)
    for d in (-1, -3, 2):
        assert D10.rational_points(5, field=QuadraticField(d, "a")) == []
    # the enumeration of Sage is much too slow in P^5, so it is not compared here
    K = QuadraticField(-11, "a")
    assert D10.rational_points(5, field=K, proof=False) == D10.rational_points(5, field=K)


def test_field_of_degree_one():
    "Over a number field of degree one, the points are the rational points."
    F = NumberField(T - 1, "e")
    for C in (NUMBER_FIELD_CURVES["elliptic curve 37a"], NUMBER_FIELD_CURVES["twisted cubic"]):
        for B in (5, 100):
            assert [list(P) for P in padic_points(C, B, field=F)] == [list(P) for P in padic_points(C, B)]


def test_number_fields_wrong_input():
    "The field must be an absolute number field, and the primes must be prime ideals of degree one."
    K = NUMBER_FIELDS["Q(i)"]
    i = K.gen()
    E = NUMBER_FIELD_CURVES["elliptic curve 37a"]
    with pytest.raises(NotImplementedError, match="hyperelliptic"):
        rational_points(HyperellipticCurve(x**5 - x + 1), 5, field=K)
    with pytest.raises(ValueError, match="'padic' or 'sieve'"):
        rational_points(E, 5, algorithm="elkies", field=K)
    for L in (K.extension(T**2 - 2, "w"), RealField(53)):
        with pytest.raises(ValueError, match="absolute number field"):
            padic_points(E, 5, field=L)
    with pytest.raises(ValueError, match="no unramified prime ideal of degree one above 3"):
        padic_points(E, 5, field=K, primes=[3])
    with pytest.raises(ValueError, match="not a prime number"):
        padic_points(E, 5, field=K, primes=[15])
    for P in (K.ideal(3), K.ideal(1 + i)):
        with pytest.raises(ValueError, match="not an unramified prime ideal of degree one"):
            padic_points(E, 5, field=K, primes=[P])
    with pytest.raises(ValueError, match="distinct"):
        padic_points(E, 5, field=K, primes=[K.ideal(2 + i), K.ideal(2 + i)])
    assert padic_points(E, 5, field=K, primes=[K.ideal(2 + i), K.ideal(2 - i)]) == padic_points(E, 5, field=K)
    assert padic_points(E, QQ(1) / 2, field=K) == []


class Vectors(_LatticeSearch):
    "The search of a lattice without a curve: it collects the vectors, up to multiples."

    def __init__(self):
        self._subspace_limit = 10**9
        self.vectors = set()

    def record(self, x):
        self.vectors.add(primitive(x))

    def line(self, v, y, lo, hi):
        for c in range(lo, hi + 1):
            if c or any(y):
                self.vectors.add(primitive([c * a + b for a, b in zip(v, y)]))

    def subspace(self, basis):
        return False


def primitive(v):
    "Return the primitive vector with the same direction as v whose first nonzero entry is positive."
    g = gcd(v)
    v = [ZZ(a) // g for a in v]
    return tuple(v) if next(a for a in v if a) > 0 else tuple(-a for a in v)


def test_enumeration():
    """
    The enumeration of the lattice points, with fixed-point numbers, finds the vectors of norm
    at most the bound, up to multiples, as a naive search does. The quadratic forms are not
    reduced, and their entries are as large as 2^40 times those of a random matrix.
    """
    rng = Random(2026)
    tested = 0
    while tested < 300:
        m = rng.randint(2, 6)
        A = matrix(ZZ, m, m, [rng.randint(-9, 9) for _ in range(m * m)])
        if not A.det():
            continue
        scale = 2**rng.randint(0, 40)
        G = A * A.transpose() * scale
        bound2 = rng.randint(1, 60) * scale
        box = [(bound2 * t).floor().isqrt() + 1 for t in G.inverse().diagonal()]
        if prod(2 * b + 1 for b in box) > 20000:
            continue
        g = [[int(t) for t in row] for row in G.rows()]
        expected = set()
        for c in product(*[range(-b, b + 1) for b in box]):
            if any(c) and sum(c[i] * g[i][j] * c[j] for i in range(m) for j in range(m)) <= bound2:
                expected.add(primitive(c))
        S = Vectors()
        S.lattice([list(row) for row in identity_matrix(ZZ, m).rows()], g, bound2)
        assert S.vectors == expected, (G, bound2)
        tested += 1


def prod(numbers):
    "Return the product of some integers."
    result = 1
    for a in numbers:
        result *= a
    return result
