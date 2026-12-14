"""
Tests for the search for rational points of bounded height.

The three algorithms are compared with each other, with naive searches and with the function
sieve of Sage, also on random curves, on reducible curves, and on curves in a line or a plane
of a projective space. On the models of the modular curves of the file lmfdb_points.json, the
search must find the rational points that the LMFDB lists.
"""

from random import Random

import pytest
from sage.all import GF, QQ, ZZ, AffineSpace, Gamma0, HyperellipticCurve, PolynomialRing, ProjectiveSpace, gcd, matrix, vector
from sage.schemes.projective.projective_rational_point import sieve
from test_lmfdb import POINTS, group, label, maps_to_our_model
from test_mordell_weil import D10

from modsym_gl2.all import Gamma_ns_plus, GammaG
from modsym_gl2.points import elkies_points, padic_points, ratpoints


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
    "Components are allowed, but the method of Elkies needs real points that are not singular."
    C = P2.subscheme((X - Z) * (X**2 + Y**2 - 3 * Z**2))
    expected = sieve(C, 10)
    assert len(expected) > 20 and padic_points(C, 10) == expected
    with pytest.raises(ValueError, match="singular at a real point"):
        elkies_points(C, 10)
    # a line in the real locus: its tubes lie in a plane, and the forms that vanish on the plane
    # have bounds that come only from the rounding errors
    C = P2.subscheme((X + Y) * (6 * X**2 - 11 * X * Y - 6 * Y**2 - X * Z - 7 * Y * Z + 3 * Z**2))
    assert len(sieve(C, 10)) > 100 and elkies_points(C, 10) == sieve(C, 10)
    with pytest.raises(ValueError, match="hyperplanes"):
        padic_points(C, 10)
    # a component in a hyperplane x_1 = a x_0 is not accepted by the p-adic method
    with pytest.raises(ValueError, match="hyperplanes"):
        padic_points(P2.subscheme((X - Y) * (X**2 + Y**2 - 3 * Z**2)), 10)
    # the arcs of the real locus of a line and a conic run into their two real crunodes
    L = (-5 * X + 2 * Y - 4 * Z) * (-2 * X**2 + 15 * X * Y + 10 * Y**2 - 2 * X * Z - 3 * Y * Z - 4 * Z**2)
    with pytest.raises(ValueError, match="singular at a real point"):
        elkies_points(P2.subscheme(L), 10)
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


def test_unbalanced_equations():
    "The Jacobian matrix of the equations is well conditioned, whatever the generators of the ideal are."
    q1, q2, q3 = X0 * X2 - X1**2, X1 * X3 - X2**2, X0 * X3 - X1 * X2
    expected = sieve(P3.subscheme([q1, q2, q3]), 10)
    for equations in ([q1, q2 + 10**12 * q3, q3], [q1 + 10**8 * q3, q2, q3],
                      [q1, q2 + 10**12 * q3, q3 + 10**6 * q1 + 7 * q2]):
        C = P3.subscheme(equations)
        assert padic_points(C, 10) == expected
        assert elkies_points(C, 10) == expected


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
    components in a hyperplane x_1 = a x_0, or two real branches that cross, and the methods
    refuse them with the errors that explain it.
    """
    rng = Random(2026)
    results = {"padic": 0, "elkies": 0}
    refused = {"padic": "hyperplanes", "elkies": "singular at a real point"}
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
                assert refused[name] in str(e) or "reduced" in str(e), (C, e)
    # most of the curves are accepted, so that the test does not only check the errors
    assert results["padic"] >= 4 and results["elkies"] >= 4
