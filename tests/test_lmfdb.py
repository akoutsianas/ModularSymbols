"""
Compare with the modular curves and the newforms in the LMFDB, https://www.lmfdb.org

The data are in the file lmfdb.json. There are ten curves of each genus from two to five.
Their groups are not conjugate to Gamma0(N), Gamma1(N) or Gamma(N).

The file lmfdb_points.json contains ten curves of each genus from two to five, with points
of low degree and their j-invariants.
"""

import json
from collections import Counter
from pathlib import Path

import pytest
from isomorphisms import isomorphism, isomorphisms
from sage.all import QQ, Infinity, NumberField, PolynomialRing, kronecker, prime_range, vector
from test_curves import hyperelliptic_model

from modsym_gl2.all import GammaG, ModularSymbols

with open(Path(__file__).parent / "lmfdb.json") as file:
    DATA = json.load(file)
CURVES = DATA["curves"]
NEWFORMS = DATA["newforms"]
with open(Path(__file__).parent / "lmfdb_points.json") as file:
    POINTS = json.load(file)["curves"]


def label(curve):
    return curve["label"]


def group(curve):
    # the LMFDB uses another convention
    return GammaG(int(curve["label"].split(".")[0]), curve["generators"]).transpose()


@pytest.mark.parametrize("curve", CURVES, ids=label)
def test_invariants(curve):
    G = group(curve)
    level, _, genus = curve["label"].split(".")[:3]
    assert G.level() == int(level)
    assert G.genus() == int(genus)
    assert G.index() == curve["index"]
    assert G.nu2() == curve["nu2"]
    assert G.nu3() == curve["nu3"]
    assert Counter(G.cusp_width(c) for c in G.cusps()) == {w: n for w, n in curve["widths"]}
    assert G.has_surjective_determinant()


def coefficients(name):
    "Return the Fourier coefficients of a newform of the LMFDB."
    an = NEWFORMS[name]["an"]
    f = PolynomialRing(QQ, "x")(NEWFORMS[name]["field"])
    if f.degree() == 1:
        return QQ, an
    K = NumberField(f, "nu")
    return K, [K(a) for a in an]


def same(K, a, L, b):
    "Return whether there is an isomorphism of number fields that maps the list a to the list b."
    if K.degree() != L.absolute_degree():
        return False
    if K is QQ:
        return a == b
    if L.is_relative():
        F = L.absolute_field("t")
        b = [F.structure()[1](x) for x in b]
        L = F
    return any([s(x) for x in a] == b for s in K.embeddings(L))


@pytest.mark.parametrize("curve", CURVES, ids=label)
def test_newforms(curve):
    G = group(curve)
    missing = dict(curve["newforms"])
    for A in ModularSymbols(G, 2, sign=1).cuspidal_submodule().decomposition():
        E = A.eigensystem()
        f = A.newform("a", proof=False)
        chi = f.character()
        for name, multiplicity in missing.items():
            if (f.level() == int(name.split(".")[0]) and [chi.order(), chi.conductor()] == NEWFORMS[name]["character"]
                    and E.multiplicity() == multiplicity):
                K, an = coefficients(name)
                # the Fourier expansion of the newform
                q = f.q_expansion(len(an) + 1)
                if same(K, an, f.hecke_eigenvalue_field(), [q[n] for n in range(1, len(an) + 1)]):
                    break
        else:
            raise AssertionError(f"the newform {f} is not in the LMFDB")
        # the eigenvalues of the Hecke operators for the group G
        primes = [p for p in prime_range(len(an)) if G.level() % p]
        assert same(K, [an[p - 1] for p in primes], E.field(), [E.eigenvalue(p) for p in primes])
        assert f.analytic_rank() == NEWFORMS[name]["analytic_rank"]
        del missing[name]
    assert not missing


def rank(curve):
    "Return the rank of the Jacobian, according to the LMFDB."
    result = 0
    for name, multiplicity in curve["newforms"].items():
        f = NEWFORMS[name]
        result += multiplicity * (len(f["field"]) - 1) * f["analytic_rank"]
    return result


@pytest.mark.parametrize("curve", CURVES, ids=label)
def test_rank(curve):
    assert group(curve).mordell_weil_rank() == rank(curve)


# the other curves need more time
@pytest.mark.parametrize("curve", [C for C in CURVES if rank(C) and int(C["label"].split(".")[0]) <= 25], ids=label)
def test_mordell_weil_subgroup(curve):
    divisors = group(curve).mordell_weil_subgroup()
    assert len(divisors) == rank(curve)
    for E in divisors:
        assert sum(n * P.degree() for n, P in E) == 0
        for _, P in E:
            # this raises an error if the point is not on the curve
            P.point()


def binary_form(C):
    "Return the binary form F such that the hyperelliptic curve C is (2y + h(x))^2 = F(x)."
    P, Q = C.hyperelliptic_polynomials()
    R = PolynomialRing(QQ, "x,z")
    x, z = R.gens()
    d = 2*C.genus() + 2
    return sum(c * x**i * z**(d - i) for i, c in enumerate(4*P + Q**2))


def equations(G, hyperelliptic):
    "Return equations of our curve."
    if hyperelliptic:
        return [binary_form(hyperelliptic_model(G))]
    return list(G.canonical_model("x").defining_polynomials())


def lmfdb_equations(curve):
    "Return equations of the curve in the LMFDB."
    if curve["hyperelliptic"]:
        # y^2 + h*y + f = 0
        R = PolynomialRing(QQ, "x,y,z")
        x, y, z = R.gens()
        F = R(curve["equations"][0])
        assert F.coefficient(y**2) == 1 and F.degree(y) == 2
        h, f = F.coefficient({y: 1}), F.coefficient({y: 0})
        S = PolynomialRing(QQ, "x,z")
        return [S((h**2 - 4*f)(S.gen(0), 0, S.gen(1)))]
    g = int(curve["label"].split(".")[2])
    R = PolynomialRing(QQ, ["x", "y", "z", "w", "t"][:g])
    return [R(f) for f in curve["equations"]]


@pytest.mark.parametrize("curve", CURVES + DATA["transposed"], ids=label)
def test_equations(curve):
    G = group(curve)
    assert isomorphism(equations(G, curve["hyperelliptic"]), lmfdb_equations(curve), G.level()) is not None


@pytest.mark.parametrize("curve", DATA["transposed"], ids=label)
def test_transpose(curve):
    # for these curves the convention makes a difference
    G = group(curve).transpose()
    X, Y = equations(G, curve["hyperelliptic"]), lmfdb_equations(curve)
    assert isomorphism(X, Y, G.level()) is None
    # but the numbers of points modulo p are the same
    if curve["hyperelliptic"]:
        for p in prime_range(3, 60):
            if G.level() % p:
                points = [(1, 0)] + [(a, 1) for a in range(p)]
                assert sum(kronecker(X[0](*P), p) for P in points) == sum(kronecker(Y[0](*P), p) for P in points)



def element(K, coordinates):
    "Return the element of K with these coordinates with respect to the power basis."
    c = [QQ(a) for a in coordinates.split(",")]
    return c[0] if K is QQ else K(c)


def maps_to_our_model(curve, X, level):
    """
    Return the isomorphisms from the model of the LMFDB to our model X, as functions on the
    coordinates of points.
    """
    if not curve["hyperelliptic"]:
        inverses = [M.inverse() for M in isomorphisms(list(X.defining_polynomials()), lmfdb_equations(curve), level)]
        return [lambda P, N=N: list(N * vector(P)) for N in inverses]
    # The LMFDB uses the curve y^2 + h(x)*y + f(x) = 0. Both curves are (2y + h)^2 = F(x).
    g = X.genus()
    F, = lmfdb_equations(curve)
    E = PolynomialRing(QQ, "x,y,z")(curve["equations"][0])
    h = E.coefficient({E.parent().gen(1): 1})
    our_h = X.hyperelliptic_polynomials()[1].list()
    maps = []
    for M in isomorphisms([binary_form(X)], [F], level):
        # F(M*x) = c*binary_form(X)(x)
        c = F(*(M * vector(F.parent().gens()))).lc() / binary_form(X).lc()
        assert c.is_square()
        N = M.inverse()
        for root in (c.sqrt(), -c.sqrt()):
            def f(P, N=N, root=root):
                x, z = N * vector([P[0], P[2]])
                w = (2*P[1] + h(P[0], 0, P[2])) / root
                return [x, (w - sum(a * x**i * z**(g + 1 - i) for i, a in enumerate(our_h))) / 2, z]
            maps.append(f)
    return maps


@pytest.mark.parametrize("curve", POINTS, ids=label)
def test_points(curve):
    """
    The LMFDB gives points of low degree on its model of the curve, and their j-invariants.
    Some isomorphism from this model to ours must map them to points with the same
    j-invariants. The other isomorphisms need not do this, for example the hyperelliptic
    involution of X_0(23) maps the j-invariant of E to that of E/C, where C is the kernel of
    the isogeny of degree 23.
    """
    G = group(curve)
    j = G.j_map()
    maps = maps_to_our_model(curve, j.domain(), G.level())
    values = []
    for P in curve["points"]:
        K = QQ if P["degree"] == 1 else NumberField(PolynomialRing(QQ, "a")(P["polynomial"]), "a")
        expected = Infinity if P["cusp"] else element(K, P["j"])
        for coordinates in P["coordinates"]:
            Q = [element(K, c) for c in coordinates.split(":")]
            values.append((expected, [j(f(Q)) for f in maps]))
    assert maps and values
    assert any(all(v[i] == e for e, v in values) for i in range(len(maps)))
