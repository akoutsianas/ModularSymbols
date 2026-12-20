r"""
Newforms that belong to systems of Hecke eigenvalues

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` such that `\det(G)` contains all
units, and let `(a_n)` be a system of Hecke eigenvalues in the cuspidal modular
symbols of weight `k` for the group `\Gamma_G`, where `n` is prime to `N`. Then
there is a newform `f` of weight `k` whose coefficients are `a_n(f) = a_n` for
all `n` prime to `N`. It is unique up to conjugation, and its level divides the
number returned by :meth:`~modsym_gl2.group.GammaG_class.newform_level_bound`,
which is a divisor of `N^2`. This file implements the search for `f`.

The newform is not a modular form on `\Gamma_G` in general, only its
eigenvalues are the same. See :mod:`modsym_gl2.eigensystem` for the eigenvalues.

EXAMPLES:

The modular curve `X_{\mathrm{ns}}^+(11)` has genus one. The eigenvalues belong
to the elliptic curve 121b1::

    sage: from modsym_gl2.all import *
    sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
    sage: S.newform()
    q - q^3 - 2*q^4 - 3*q^5 + O(q^6)
    sage: S.newform().level()
    121
    sage: E = EllipticCurve('121b1')
    sage: all(E.ap(p) == S.eigenvalue(p) for p in prime_range(50) if p != 11)
    True
    sage: S.newform().analytic_rank()
    1

ALGORITHM:

The eigenvalues of the diamond operators give the character of `f`. Let
`\theta` be the Hecke operator that generates the field of eigenvalues, and
write the eigenvalues as `a_p = P_p(\theta)`, where `P_p` is a polynomial. For
all possible levels, in increasing order, we compute the space of cuspidal
modular symbols where the minimal polynomial of `\theta` is zero, and where
`T_p = P_p(\theta)` for some small prime numbers `p`. If this space is not zero,
then we have found a candidate for `f`.

We know that `f` exists. So the candidate is the right one if `T_p =
P_p(\theta)` for all prime numbers `p` up to a Sturm bound, which is the number
returned by :meth:`~modsym_gl2.group.GammaG_class.hecke_bound`. To test this, we
only need one row of the matrix of each operator `T_p`.

The newforms of all parts of a space are found in the same spaces of modular
symbols, so we compute each of these spaces only once, see :class:`_LevelData`.
If the character is trivial and `\theta` has degree at least `3`, then the
newform belongs to the summand of the decomposition under `T_p`, for the smallest
prime number `p` that does not divide `N`, where the minimal polynomial of `a_p`
is zero. We compute this decomposition also only once, and the kernel of the
minimal polynomial of `\theta` only on the summand.

If only the level of `f` is needed, it can be found faster from characteristic
polynomials of Hecke operators, see
:meth:`~modsym_gl2.group.GammaG_class.dimension_cusp_forms_by_level`.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from itertools import product
from math import gcd
from weakref import WeakKeyDictionary

from sage.arith.misc import euler_phi, moebius, number_of_divisors, primes_first_n
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.matrix.special import block_matrix
from sage.misc.cachefunc import cached_function, cached_method
from sage.misc.verbose import verbose
from sage.modular.arithgroup.congroup_gamma0 import Gamma0_constructor as Gamma0
from sage.modular.dims import dimension_cusp_forms, dimension_new_cusp_forms
from sage.modular.dirichlet import DirichletGroup
from sage.modular.modform.constructor import CuspForms
from sage.modular.modform.element import Newform
from sage.modular.modsym.modsym import ModularSymbols as SageModularSymbols
from sage.rings.complex_mpfr import ComplexField
from sage.rings.fast_arith import prime_range
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import CyclotomicField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from .verbose import quiet

# The precision in bits for the values of L-functions.
PRECISION = 128

# For each ambient space of modular symbols for a group Gamma_G, the data at the levels
# where its newforms are searched, see _level_data.
_LEVEL_DATA = WeakKeyDictionary()


class Newform_gammaG(Newform):
    r"""
    A newform that has the same Hecke eigenvalues as a cusp form on `\Gamma_G`.

    This class should not be used directly, use
    :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`. It has all methods
    of the newforms of Sage, and in addition the methods :meth:`analytic_rank` and
    :meth:`lmfdb_label`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: f = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule().newform(); f
        q - q^3 - 2*q^4 - 3*q^5 + O(q^6)
        sage: f.abelian_variety()
        Newform abelian subvariety 121b of dimension 1 of J0(121)
        sage: f.analytic_rank()
        1

    TESTS::

        sage: f in Newforms(121, 2, names='a')
        True
        sage: g = loads(dumps(f))
        sage: g == f, g.analytic_rank()
        (True, 1)
    """
    @cached_method
    def analytic_rank(self, embedding=0):
        r"""
        Return the analytic rank of this newform.

        This is the order of vanishing of the `L`-function `L(f, s)` of the newform
        `f` at the point `s = k/2`, where `k` is the weight. It is computed
        numerically, see :func:`analytic_rank`.

        INPUT:

        - ``embedding`` -- integer (default: `0`); the number of an embedding of the
          field of coefficients into the complex numbers

        EXAMPLES:

        The modular curve 11.132.6.b.1 in the LMFDB has genus six. One of its newforms
        has rank one, and the other ones have rank zero::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
            sage: for A in S.decomposition():
            ....:     f = A.newform()
            ....:     print(f.level(), f.analytic_rank(), f)
            121 0 q - q^2 + 2*q^3 - q^4 + q^5 + O(q^6)
            121 1 q - q^3 - 2*q^4 - 3*q^5 + O(q^6)
            121 0 q + q^2 + 2*q^3 - q^4 + q^5 + O(q^6)
            121 0 q + 2*q^2 - q^3 + 2*q^4 + q^5 + O(q^6)
            11 0 q - 2*q^2 - q^3 + 2*q^4 + q^5 + O(q^6)

        The Jacobian of the modular curve `X_{\mathrm{ns}}^+(13)` has analytic rank
        three. The newform has three conjugates, and each of them has rank one::

            sage: f = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule().newform()
            sage: f.base_ring().degree()
            3
            sage: [f.analytic_rank(i) for i in range(3)]
            [1, 1, 1]
        """
        return analytic_rank(self, embedding)

    @cached_method
    def lmfdb_label(self):
        r"""
        Return the label of the Galois orbit of this newform in the LMFDB.

        See :func:`lmfdb_label`.

        EXAMPLES:

        The modular curve 11.132.6.b.1 in the LMFDB has the newforms 11.2.a.a and
        121.2.a.a--d::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: [A.newform().lmfdb_label() for A in G._cuspidal_symbols().decomposition()]
            ['121.2.a.a', '121.2.a.b', '121.2.a.c', '121.2.a.d', '11.2.a.a']
        """
        return lmfdb_label(self)


def analytic_rank(f, embedding=0):
    r"""
    Return the analytic rank of a newform.

    This is the order of vanishing of the `L`-function `L(f, s)` at the point
    `s = k/2`, where `k` is the weight of `f`.

    INPUT:

    - ``f`` -- a newform of this package or of Sage

    - ``embedding`` -- integer (default: `0`); the number of an embedding of the field
      of coefficients into the complex numbers. One expects that the rank does not
      depend on the embedding.

    OUTPUT: integer

    ALGORITHM:

    PARI computes the derivatives of `L(f, s)` at `s = k/2`, and the result is the
    order of the first one that is not zero. A number is considered to be zero if its
    absolute value is less than `2^{-64}`. If the character of `f` is trivial, then the
    sign in the functional equation tells whether the rank is even or odd.

    So the analytic rank is not larger than the result. It is equal to the result if
    this is `0`, or if it is `1` and the character is trivial. In the other cases this
    is not proved.

    EXAMPLES::

        sage: from modsym_gl2.newform import analytic_rank
        sage: [analytic_rank(f) for f in Newforms(389, 2, names='a')]
        [2, 1, 1, 1, 0]

    A character of order six::

        sage: chi = (DirichletGroup(61).gen()^10).minimize_base_ring()
        sage: [analytic_rank(f) for f in Newforms(chi, 2, names='a')]
        [1, 0]

    TESTS:

    The weight is odd, and the coefficients are rational numbers::

        sage: analytic_rank(Newforms(Gamma1(7), 3)[0])
        0

    The method ``lseries`` of Sage does not work for this newform::

        sage: chi = DirichletGroup(100, QQ)([1, -1])
        sage: f, = Newforms(chi, 2, names='a')
        sage: [analytic_rank(f, i) for i in range(2)]
        [0, 0]

    A modular form that is not a newform::

        sage: analytic_rank(CuspForms(37, 2).basis()[1])
        Traceback (most recent call last):
        ...
        ValueError: the functional equation is not satisfied
    """
    tm = verbose(f"computing the analytic rank of a newform of level {f.level()}", level=2)
    real = f.character().is_trivial()
    for i in range(1, 8):
        # If the degree of the field of coefficients is large, then many bits can get
        # lost when the coefficients are embedded into the complex numbers. In this
        # case the functional equation is wrong, and we need a higher precision.
        precision = 2**i * PRECISION
        C = RealField(precision) if real else ComplexField(precision)
        phi = f.base_ring().embeddings(C)[embedding]

        def coefficients(n):
            a = f.q_expansion(int(n) + 1)
            return [phi(a[m]) for m in range(1, int(n) + 1)]

        # PARI needs the coefficients, those of the dual L-function (0 means that they
        # are the same, 1 means that they are conjugate), the Gamma factors, the weight,
        # the level, and the sign in the functional equation (0 means that PARI must
        # find it).
        L = pari.lfuncreate([coefficients, 0 if real else 1, [0, 1], f.weight(), f.level(), 0])
        if L.lfuncheckfeq(precision=PRECISION) < -PRECISION // 2:
            result = ZZ(L.lfunorderzero(precision=PRECISION))
            verbose(f"the analytic rank of a newform of level {f.level()} is {result}", tm, level=2)
            return result
        verbose(f"the functional equation is not satisfied with {precision} bits of precision", level=2)
    raise ValueError("the functional equation is not satisfied")


def lmfdb_label(f):
    r"""
    Return the label of the Galois orbit of a newform in the LMFDB.

    The label is `N.k.c.x`, where `N` is the level of the newform `f`, `k` is the
    weight, `c` gives the Galois orbit of the character `\chi` of `f` among the
    Galois orbits of Dirichlet characters modulo `N`, and `x` gives the Galois orbit
    of `f` among the Galois orbits of newforms of level `N`, weight `k` and with a
    character in the Galois orbit of `\chi`. The letters `a, b, \ldots, z, ba, bb,
    \ldots` give the positions in the orders of the LMFDB:

    - the Galois orbits of characters are ordered by the order of the characters, and
      then lexicographically by the traces of the values at `1, 2, \ldots, N`;

    - the Galois orbits of newforms are ordered lexicographically by their trace
      forms `\sum_n \mathrm{Tr}(a_n) q^n`, where the first coefficient
      `\mathrm{Tr}(a_1)` is the dimension of the orbit.

    We compute all Galois orbits of newforms of level `N`, weight `k` and with a
    character in the orbit of `\chi`, and compare their trace forms up to a bound
    where they are all different, so the order is exact. These rules give the labels
    of all newforms in the file ``tests/lmfdb.json``, and the labels of the Galois
    orbits of characters modulo `12` and `15` in the LMFDB.

    INPUT:

    - ``f`` -- newform

    EXAMPLES::

        sage: from modsym_gl2.newform import lmfdb_label
        sage: [lmfdb_label(f) for f in Newforms(37, 2, names='a')]
        ['37.2.a.a', '37.2.a.b']
        sage: [lmfdb_label(f) for f in Newforms(DirichletGroup(13).0^2, 2, names='a')]
        ['13.2.e.a']

    The characters of order two modulo `12` have the conductors `12, 3, 4`, in the
    order of the LMFDB. The newform of level `12` and weight `3` with complex
    multiplication by `\QQ(\sqrt{-3})` has a character of conductor `3`::

        sage: chi = DirichletGroup(12).gens()[1]; chi.conductor()
        3
        sage: [lmfdb_label(f) for f in Newforms(chi, 3, names='a')]
        ['12.3.c.a']

    TESTS::

        sage: from modsym_gl2.newform import _letters
        sage: [_letters(n) for n in (1, 2, 26, 27, 52, 53, 677)]
        ['a', 'b', 'z', 'ba', 'bz', 'ca', 'baa']
    """
    N, k = f.level(), f.weight()
    c = [key for key, _ in _character_orbits(N)].index(_character_key(f.character())) + 1
    B, forms = _newform_orbits(N, k, c)
    # f is the orbit with the same mean values of the coefficients
    K = f.base_ring()
    d = 1 if K is QQ else K.absolute_degree()
    mean = tuple(_absolute_trace(a) / d for a in f.coefficients(range(1, B + 1)))
    x = next(i for i, form in enumerate(forms, 1) if tuple(a / form[0] for a in form) == mean)
    return f"{N}.{k}.{_letters(c)}.{_letters(x)}"


def _letters(n):
    r"""
    Return the letters for the position `n` in the labels of the LMFDB.

    These are the digits of `n - 1` in base `26`, with the digits `a, b, \ldots, z`.

    EXAMPLES::

        sage: from modsym_gl2.newform import _letters
        sage: _letters(1), _letters(28)
        ('a', 'bb')
    """
    letters, n = '', n - 1
    while True:
        letters, n = chr(ord('a') + n % 26) + letters, n // 26
        if not n:
            return letters


def _character_key(chi):
    r"""
    Return the order of a Dirichlet character and the traces of its values.

    The traces are those from the field `\QQ(\chi)` to `\QQ` of the values
    `\chi(1), \ldots, \chi(N)`, where `N` is the modulus.

    EXAMPLES::

        sage: from modsym_gl2.newform import _character_key
        sage: _character_key(DirichletGroup(5).0)
        (4, (2, 0, 0, -2, 0))
        sage: _character_key(DirichletGroup(5, QQ).0)
        (2, (1, -1, -1, 1, 0))
    """
    # The values on the generators g_i of the units are zeta^e_i, where zeta is a root of
    # unity of order m. So the value at prod g_i^a_i has the order m/gcd(sum e_i a_i, m).
    N, d = chi.modulus(), chi.order()
    m = int(chi.parent().zeta_order())
    gens = [(int(g), int(g.multiplicative_order())) for g in chi.parent().unit_gens()]
    exponents = [int(e) for e in chi.element()]
    # the trace of a primitive o-th root of unity from Q(zeta_d) to QQ
    trace = {o: moebius(o) * (euler_phi(d) // euler_phi(o)) for o in ZZ(m).divisors()}
    traces = [0] * N
    for a in product(*[range(n) for _, n in gens]):
        u = 1 % N
        for (g, _), i in zip(gens, a):
            u = u * pow(g, i, N) % N
        traces[u] = trace[m // gcd(sum(e * i for e, i in zip(exponents, a)), m)]
    return d, tuple(traces[1:] + traces[:1])


@cached_function
def _character_orbits(N):
    r"""
    Return the Galois orbits of Dirichlet characters modulo `N`, in the order of the
    LMFDB.

    OUTPUT: a list of pairs; each pair consists of the key of an orbit, see
    :func:`_character_key`, and of a character in the orbit

    EXAMPLES:

    The characters of order two modulo `15` have the conductors `5, 3, 15`, and those
    modulo `12` have the conductors `12, 3, 4`, in the order of the LMFDB::

        sage: from modsym_gl2.newform import _character_orbits
        sage: orbits = _character_orbits(15)
        sage: [key[0] for key, _ in orbits]
        [1, 2, 2, 2, 4, 4]
        sage: [chi.conductor() for _, chi in orbits if chi.order() == 2]
        [5, 3, 15]
        sage: [chi.conductor() for _, chi in _character_orbits(12) if chi.order() == 2]
        [12, 3, 4]

    TESTS::

        sage: [key for key, _ in _character_orbits(1)]
        [(1, (1,))]
        sage: len(_character_orbits(625)), _character_orbits(625)[3][1].order()
        (12, 5)
    """
    return sorted(((_character_key(chi), chi) for chi in DirichletGroup(N).galois_orbits(reps_only=True)),
                  key=lambda x: x[0])


@cached_function
def _newform_orbits(N, k, c):
    r"""
    Return the trace forms of the Galois orbits of newforms of level `N`, weight `k` and
    with a character in the Galois orbit number `c`, in the order of the LMFDB.

    OUTPUT: a pair `(B, T)`, where `T` is the list of trace forms up to `q^B`; these
    are all different, also after division by the first coefficients

    EXAMPLES::

        sage: from modsym_gl2.newform import _newform_orbits
        sage: B, T = _newform_orbits(23, 2, 1)
        sage: B, T[0][:6]
        (30, (2, -1, 0, -1, -2, -5))
    """
    chi = _character_orbits(N)[c - 1][1].minimize_base_ring()
    S = CuspForms(Gamma0(N) if chi.is_trivial() else chi, k)
    forms = S.newforms('a')
    B = max(30, S.sturm_bound())
    while True:
        T = sorted(tuple(_absolute_trace(a) for a in g.coefficients(range(1, B + 1))) for g in forms)
        if len(set(T)) == len(T) and len({tuple(a / t[0] for a in t) for t in T}) == len(T):
            return B, T
        B *= 2


def _absolute_trace(a):
    r"""
    Return the trace of an element of a number field to the rational numbers.

    EXAMPLES::

        sage: from modsym_gl2.newform import _absolute_trace
        sage: K.<a> = CyclotomicField(3).extension(x^2 - 2)
        sage: _absolute_trace(a^2), _absolute_trace(QQ(3))
        (8, 3)
    """
    return a if a.parent() is QQ else a.trace()


def cyclotomic_character(E):
    r"""
    Return the Dirichlet character of a system of Hecke eigenvalues, with
    values in a cyclotomic field.

    INPUT:

    - ``E`` -- :class:`~modsym_gl2.eigensystem.HeckeEigensystem`; all units
      must be in `\det(G)`

    OUTPUT:

    - a Dirichlet character modulo the level, with values in a cyclotomic field
      `F`, or in the rational numbers if its order is at most two

    - the element of the field of eigenvalues that belongs to the generator of
      `F`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.newform import cyclotomic_character
        sage: S = ModularSymbols(GammaG(Gamma1(13)), 2).cuspidal_submodule()
        sage: cyclotomic_character(S.eigensystem())
        (Dirichlet character modulo 13 of conductor 13 mapping 2 |--> zeta6, alpha)
        sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
        sage: cyclotomic_character(S.eigensystem())
        (Dirichlet character modulo 11 of conductor 1 mapping 2 |--> 1, 1)
        sage: S = ModularSymbols(GammaG(Gamma1(7)), 3).cuspidal_submodule()
        sage: cyclotomic_character(S.eigensystem())
        (Dirichlet character modulo 7 of conductor 7 mapping 3 |--> -1, 1)
    """
    N = E.ambient().level()
    units = DirichletGroup(N, QQ).unit_gens()
    values = [E.diamond_eigenvalue(u) for u in units]
    one = E.field().one()
    # the cyclic group that is generated by the values
    group = [one]
    for v in values:
        cosets = []
        x = one
        while not cosets or x not in group:
            cosets += [x * y for y in group]
            x *= v
        group = cosets
    m = len(group)
    if m <= 2:
        return DirichletGroup(N, QQ)([QQ(v) for v in values]), one
    for z in group:
        powers = [one]
        while len(powers) < m and (x := powers[-1] * z) != one:
            powers.append(x)
        if len(powers) == m:
            break
    F = CyclotomicField(m)
    return DirichletGroup(N, F)([F.gen()**powers.index(v) for v in values]), z


def relative_polynomial(E, F, z):
    r"""
    Return the minimal polynomial of the generator of the field of eigenvalues
    over a subfield.

    INPUT:

    - ``E`` -- :class:`~modsym_gl2.eigensystem.HeckeEigensystem`

    - ``F`` -- number field, or the rational numbers

    - ``z`` -- element of the field of eigenvalues; the image of the generator
      of ``F`` under an embedding of ``F`` into the field of eigenvalues

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.newform import cyclotomic_character, relative_polynomial
        sage: S = ModularSymbols(GammaG(Gamma1(13)), 2).cuspidal_submodule()
        sage: E = S.eigensystem(); E.polynomial()
        x^2 - x + 1
        sage: eps, z = cyclotomic_character(E)
        sage: relative_polynomial(E, eps.base_ring(), z)
        x - zeta6
        sage: relative_polynomial(E, QQ, 1)
        x^2 - x + 1

    TESTS::

        sage: S = ModularSymbols(GammaG(Gamma1(22)), 2).cuspidal_submodule()
        sage: for A in S.decomposition():
        ....:     E = A.eigensystem()
        ....:     eps, z = cyclotomic_character(E)
        ....:     F = eps.base_ring()
        ....:     g = relative_polynomial(E, F, z)
        ....:     f = F['x'](E.polynomial())
        ....:     assert f % g == 0 and g.degree() * F.degree() == f.degree()
    """
    f = E.polynomial()
    if F is QQ:
        return f
    K = E.field()
    # write alpha^e as a linear combination of z^i*alpha^j, where j < e
    e = f.degree() // F.degree()
    alpha = K.gen()
    basis = [z**i * alpha**j for j in range(e) for i in range(F.degree())]
    c = matrix(QQ, [x.list() for x in basis]).solve_left(matrix(QQ, [(alpha**e).list()])).list()
    d = F.degree()
    zeta = F.gen()
    R = PolynomialRing(F, f.variable_name())
    return R([-sum(c[j*d + i] * zeta**i for i in range(d)) for j in range(e)] + [1])


def newform_of_eigensystem(E, names='a', proof=True):
    r"""
    Return the newform that has the same Hecke eigenvalues as ``E``.

    See :meth:`modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`.

    INPUT:

    - ``E`` -- :class:`~modsym_gl2.eigensystem.HeckeEigensystem` in the
      cuspidal modular symbols over the rational numbers; all units must be in
      `\det(G)`

    - ``names`` -- string; the name of the generator of the field of
      coefficients

    - ``proof`` -- boolean (default: ``True``); if it is ``False``, then only a
      few eigenvalues are compared

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.newform import newform_of_eigensystem
        sage: S = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule()
        sage: f = newform_of_eigensystem(S.eigensystem()); f
        q + a*q^2 + (-a^2 - 2*a)*q^3 + (a^2 - 2)*q^4 + (a^2 + 2*a - 2)*q^5 + O(q^6)

    TESTS:

    The spaces of modular symbols at each level are computed only once for all parts::

        sage: from modsym_gl2.newform import _LEVEL_DATA
        sage: M = ModularSymbols(Gamma_ns_plus(13), 4, sign=1)
        sage: [(A.dimension(), A.newform().level()) for A in M.cuspidal_submodule().decomposition()]
        [(1, 169), (1, 169), (1, 169), (2, 169), (2, 169), (2, 169), (9, 169)]
        sage: sorted(H.level() for H in _LEVEL_DATA[M])
        [13, 169]
    """
    M = E.ambient()
    G, k = M.group(), M.weight()
    eps, z = cyclotomic_character(E)
    primitive = eps.primitive_character()
    g = relative_polynomial(E, eps.base_ring(), z)
    # The prime numbers up to the Hecke bound are sufficient for a proof, but we
    # use at least ten prime numbers.
    primes = [p for p in prime_range(M.hecke_bound() + 1) if G.level() % p]
    if len(primes) < 10 or not proof:
        primes = [p for p in prime_range(60) if G.level() % p][:10]
    for L in G.newform_level_bound().divisors():
        if L % primitive.conductor():
            continue
        group = Gamma0(L) if primitive.is_trivial() else primitive.extend(L)
        if dimension_new_cusp_forms(group, k) < g.degree():
            continue
        tm = verbose(f"looking for newforms of level {L}", level=2)
        A = _component(E, g, group, primes)
        if A is not None:
            verbose(f"found a newform of level {L}", tm, level=2)
            return Newform_gammaG(CuspForms(group, k), A, names, check=False)
        verbose(f"there is no newform of level {L} with these eigenvalues", tm, level=2)
    raise RuntimeError("the newform could not be found")


@quiet
def _component(E, g, group, primes):
    r"""
    Return the space of modular symbols with given Hecke eigenvalues.

    INPUT:

    - ``E`` -- :class:`~modsym_gl2.eigensystem.HeckeEigensystem`

    - ``g`` -- polynomial over the field of values of the character; the output
      of :func:`relative_polynomial`

    - ``group`` -- a group `\Gamma_0(L)` or a Dirichlet character modulo `L`

    - ``primes`` -- list of prime numbers that do not divide `L` nor the level
      of the ambient space of ``E``

    OUTPUT: a simple subspace of Sage's space of modular symbols of sign `1`
    for the group or the character, where the operators `T_p` have the same
    eigenvalues as in ``E`` for all ``p`` in the list; ``None`` if there is no
    such space

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.newform import _component
        sage: S = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule()
        sage: E = S.eigensystem()
        sage: _component(E, E.polynomial(), Gamma0(169), [2, 3, 5, 7])
        Modular Symbols subspace of dimension 3 of Modular Symbols space of dimension 15 for Gamma_0(169) of weight 2 with sign 1 over Rational Field
        sage: _component(E, E.polynomial(), Gamma0(121), [2, 3, 5, 7]) is None
        True
    """
    data = _level_data(E.ambient(), group)
    X = data.space
    F = X.base_ring()
    R = PolynomialRing(F, 'x')
    g = R(g)
    # the operator theta on X
    theta = data.theta(E._theta)
    V = data.cuspidal
    if F is QQ and g.degree() > 2:
        # the summand of the decomposition under T_p where the minimal polynomial of a_p is zero
        p0 = primes[0]
        V = data.primary_part(p0, E.eigenvalue(p0).minpoly())
        # g(theta) is zero on V if theta is T_p, or if g is the characteristic polynomial of theta on V
        if V.rank() and E._theta != ((1, ('T', p0)),):
            if V.rank() != g.degree() or theta.restrict(V, check=False).charpoly() != g:
                V = _kernel_on(theta, V, g)
    elif E._theta:
        V = _kernel_on(theta, V, g)

    def polynomial(p):
        # the polynomial P_p such that a_p = P_p(theta)
        a = E.eigenvalue(p)
        return R(a.list() if E.degree() > 1 else a)

    def coefficients(p):
        # the coefficients of P_p
        c = polynomial(p).list()
        return c + [0] * (E.degree() - len(c))

    # use a few primes to find a candidate
    for i, p in enumerate(primes):
        if V.rank() == 0:
            return None
        if i > 3 and V.rank() == g.degree():
            break
        A = X.hecke_matrix(p).restrict(V, check=False)
        B = polynomial(p)(theta.restrict(V, check=False))
        W = (A - B).kernel()
        if W.rank() < V.rank():
            V = (W.basis_matrix() * V.basis_matrix()).row_module()
    if V.rank() != g.degree():
        return None
    C = X.submodule(V, check=False)
    C._is_simple = True
    # Test all primes. The linear forms in D are zero on the complement of V.
    # The functionals x -> P(theta)(x) for x = X.gen(i) generate the dual of V.
    D = C.dual_free_module().basis_matrix().transpose()
    i = next(i for i in range(D.nrows()) if D.row(i))
    action = D.solve_right(theta * D)
    rows = [D.row(i)]
    while len(rows) < E.degree():
        rows.append(rows[-1] * action)
    left = X.hecke_images(i, primes) * D
    right = matrix(F, [coefficients(p) for p in primes]) * matrix(F, rows)
    if left != right:
        return None
    return C


class _LevelData:
    r"""
    Sage's space of modular symbols of sign `1` for a group `\Gamma_0(L)` or a Dirichlet
    character modulo `L`, with data that are needed to find newforms in this space.

    The newforms of all parts of a space are found in the same spaces, so these data are
    computed only once, see :func:`_level_data`.

    INPUT:

    - ``group`` -- a group `\Gamma_0(L)` or a Dirichlet character modulo `L`

    - ``k`` -- integer; the weight

    EXAMPLES::

        sage: from modsym_gl2.newform import _LevelData
        sage: data = _LevelData(Gamma0(37), 2)
        sage: data.space
        Modular Symbols space of dimension 3 for Gamma_0(37) of weight 2 with sign 1 over Rational Field
        sage: data.cuspidal.dimension()
        2
    """
    def __init__(self, group, k):
        r"""
        TESTS::

            sage: from modsym_gl2.newform import _LevelData
            sage: chi = DirichletGroup(13).gen()^2
            sage: _LevelData(chi, 2).space.base_ring()
            Cyclotomic Field of order 6 and degree 2
        """
        self.space = SageModularSymbols(group, k, sign=1)
        self.cuspidal = self.space.cuspidal_submodule().free_module()
        self._thetas = {}
        self._primary_parts = {}

    def theta(self, theta):
        r"""
        Return the matrix of a linear combination of Hecke operators and diamond operators.

        INPUT:

        - ``theta`` -- tuple of pairs `(c, (\mathit{name}, n))`, where `c` is a rational
          number, and `\mathit{name}` is ``'T'`` for the Hecke operator `T_n` and ``'<>'``
          for the diamond operator `\langle n \rangle`, as in the systems of Hecke
          eigenvalues of :mod:`modsym_gl2.eigensystem`

        EXAMPLES::

            sage: from modsym_gl2.newform import _LevelData
            sage: data = _LevelData(Gamma0(37), 2); X = data.space
            sage: data.theta(((1, ('T', 2)), (2, ('T', 3)))) == X.hecke_matrix(2) + 2*X.hecke_matrix(3)
            True
            sage: data.theta(()) == 0
            True
        """
        if theta not in self._thetas:
            X = self.space
            A = matrix(X.base_ring(), X.rank())
            for c, (name, n) in theta:
                A += c * (X.hecke_matrix(n) if name == 'T' else X.character()(n))
            self._thetas[theta] = A
        return self._thetas[theta]

    def primary_part(self, p, f):
        r"""
        Return the subspace of the cuspidal modular symbols where `f(T_p)` is zero.

        The decomposition of the cuspidal modular symbols under `T_p` is computed only
        once.

        INPUT:

        - ``p`` -- prime number that does not divide the level; the base ring of the space
          must be the rational numbers

        - ``f`` -- irreducible polynomial over the rational numbers

        EXAMPLES:

        The two newforms of level 37 have the eigenvalues `-2` and `0` of `T_2`::

            sage: from modsym_gl2.newform import _LevelData
            sage: data = _LevelData(Gamma0(37), 2)
            sage: x = polygen(QQ)
            sage: [data.primary_part(2, x - a).dimension() for a in (-2, 0, 1)]
            [1, 1, 0]
        """
        from .space import _primary_parts
        if p not in self._primary_parts:
            T = self.space.hecke_matrix(p)
            self._primary_parts[p] = _primary_parts(T, self.cuspidal, algorithm='multimodular')
        return next((W for W, g in self._primary_parts[p] if list(g) == list(f)), self.cuspidal.zero_submodule())


def _level_data(M, group):
    r"""
    Return the data at a level that are needed to find the newforms of the parts of a space.

    INPUT:

    - ``M`` -- ambient space of modular symbols for a group `\Gamma_G`

    - ``group`` -- a group `\Gamma_0(L)` or a Dirichlet character modulo `L`

    OUTPUT: a :class:`_LevelData` for the weight of ``M``; it is the same object for all
    parts of ``M``, as long as ``M`` exists

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.newform import _level_data
        sage: M = ModularSymbols(Gamma_ns_plus(13), 2, sign=1)
        sage: data = _level_data(M, Gamma0(169)); data.space
        Modular Symbols space of dimension 15 for Gamma_0(169) of weight 2 with sign 1 over Rational Field
        sage: _level_data(M, Gamma0(169)) is data
        True
    """
    data = _LEVEL_DATA.setdefault(M, {})
    if group not in data:
        data[group] = _LevelData(group, M.weight())
    return data[group]


@quiet
def _kernel_on(A, V, g):
    r"""
    Return the kernel of `g(A)` on a vector space.

    INPUT:

    - ``A`` -- square matrix

    - ``V`` -- vector space that is stable under ``A``

    - ``g`` -- irreducible polynomial

    EXAMPLES::

        sage: from modsym_gl2.newform import _kernel_on
        sage: x = polygen(QQ)
        sage: A = block_diagonal_matrix(companion_matrix(x^3 - x - 1), matrix([[2]]), subdivide=False)
        sage: _kernel_on(A.change_ring(QQ), QQ^4, x - 2)
        Vector space of degree 4 and dimension 1 over Rational Field
        Basis matrix:
        [0 0 0 1]
        sage: _kernel_on(A.change_ring(QQ), QQ^4, x^3 - x - 1).dimension()
        3
        sage: _kernel_on(A.change_ring(QQ), QQ^4, x^3 - x - 2).dimension()
        0
    """
    from .space import _primary_parts
    if g.base_ring() is QQ and g.degree() > 2:
        # this is faster than evaluating the polynomial
        for W, f in _primary_parts(A, V, algorithm='multimodular'):
            if f == g:
                return W
        return V.zero_submodule()
    return A.kernel_on(V, poly=g, check=False)


@quiet
def _newform_level(A, cache=None, number_of_primes=10, max_dimension=100):
    r"""
    Return the level of the newform of a simple part of the cuspidal modular symbols.

    The level is found from characteristic polynomials of Hecke operators. This is faster
    than finding the newform with :func:`newform_of_eigensystem` if the spaces of cusp forms
    for the possible levels are not much larger than the cusp forms on `G`, see
    ``max_dimension``.

    INPUT:

    - ``A`` -- simple part of the cuspidal modular symbols over the rational numbers for a
      group `\Gamma_G`, as in the output of the method ``decomposition``; all units must
      be in `\det(G)`

    - ``cache`` -- dictionary (default: ``None``); it keeps the characteristic polynomials
      of the Hecke operators on Sage's spaces of modular symbols, so that they are
      computed only once for all parts of a space

    - ``number_of_primes`` -- integer (default: `10`); the largest number of prime numbers
      that are used

    - ``max_dimension`` -- integer (default: `100`); the method is not used if there is a
      possible level whose space of cusp forms has a dimension larger than ``max_dimension``
      and than four times the dimension of the cusp forms on `G`

    OUTPUT: the level of the newform of ``A``; ``None`` if the first ``number_of_primes``
    prime numbers that do not divide the level of `G` do not determine it, or if the method is
    not used because of ``max_dimension``

    ALGORITHM:

    Let `f` be the newform of ``A`` and `\varepsilon` its character, let `p` be a prime
    number that does not divide the level of `G`, and let `h` be the minimal polynomial of
    `T_p` on ``A``. For each divisor `L` of the number `C` returned by
    :meth:`~modsym_gl2.group.GammaG_class.newform_level_bound`, let `e_L` be the
    multiplicity of `h` in the characteristic polynomial over `\QQ` of `T_p` on the
    cuspidal modular symbols of sign `1` for `\varepsilon` modulo `L`. A newform `g` of
    level `M` occurs `\sigma_0(L/M)` times at level `L`, as `g(dz)` for the divisors `d`
    of `L/M`. So

    .. MATH::

        e_L = \sum_{M \mid L} \sigma_0(L/M) \, n_M,

    where `n_M` is the number of newforms of level `M`, with the character `\varepsilon`
    or one of its conjugates, whose eigenvalue `a_p` is a given root of `h`. We compute
    the numbers `n_M` from these equations. The level of `f` is one of the levels `M`
    with `n_M > 0`. We keep the levels that pass this test for all prime numbers; if only
    one is left, then it is the level of `f`.

    We compute the numbers `n_M` for the levels in increasing order. The levels that have not
    been reached are still possible, so we stop as soon as the levels with `n_M > 0` and the
    levels that have not been reached are at most one. For example, if all levels except the
    largest one are excluded, then the largest level is the level of `f`, and we do not need
    the characteristic polynomial for it. This is the usual case for the groups
    `\Gamma_{\mathrm{ns}}^+(p)`.

    The levels can be much larger than the levels of the newforms, for example if the level
    of `G` is composite. Then the spaces of cusp forms for the largest levels are much
    larger than the cusp forms on `\Gamma_G`, and :func:`newform_of_eigensystem` is faster,
    since it stops at the level of the newform; see ``max_dimension``.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.newform import _newform_level
        sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
        sage: S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
        sage: [_newform_level(A) for A in S.decomposition()]
        [121, 121, 121, 121, 11]
        sage: [A.newform().level() for A in S.decomposition()]
        [121, 121, 121, 121, 11]

    One of the two newforms for the group `\pm\Gamma(7)` has a character of conductor 7::

        sage: S = ModularSymbols(GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]), 2, sign=1).cuspidal_submodule()
        sage: [_newform_level(A) for A in S.decomposition()]
        [49, 49]

    The newforms of levels 32 and 64 have complex multiplication by `\QQ(i)`, so `a_3 = 0`
    for both, and we also need `T_5`::

        sage: S = ModularSymbols(GammaG(Gamma0(64)), 2, sign=1).cuspidal_submodule()
        sage: [(A.dimension(), _newform_level(A)) for A in S.decomposition()]
        [(1, 64), (2, 32)]
        sage: [_newform_level(A, number_of_primes=1) for A in S.decomposition()]
        [None, None]

    The newforms for `X_{\mathrm{ns}}^+(11)` in weight four have level 121. We only need the
    characteristic polynomials for the level 11, since this is the only other level with
    newforms, and it is excluded::

        sage: S = ModularSymbols(Gamma_ns_plus(11), 4, sign=1).cuspidal_submodule()
        sage: cache = {}
        sage: [_newform_level(A, cache) for A in S.decomposition()]
        [121, 121, 121, 121]
        sage: sorted({key[0].level() for key in cache})
        [11]

    The cusp forms for the level 196 are much larger than the cusp forms on the intersection
    of `X_{\mathrm{ns}}^+(7)` with `\Gamma_0(2)` if ``max_dimension`` is small. Then we do
    not use the method::

        sage: G = Gamma_ns_plus(7).intersection(Gamma0(2))
        sage: S = ModularSymbols(G, 4, sign=1).cuspidal_submodule()
        sage: [_newform_level(A) for A in S.decomposition()]
        [98, 98, 98, 49, 49]
        sage: [_newform_level(A, max_dimension=0) for A in S.decomposition()]
        [None, None, None, None, None]
    """
    G, k = A.group(), A.weight()
    N, C = ZZ(G.level()), G.newform_level_bound()
    if cache is None:
        cache = {}
    primitive = cyclotomic_character(A.eigensystem())[0].primitive_character()

    def group(L):
        return Gamma0(L) if primitive.is_trivial() else primitive.extend(L)

    def factors(L, p):
        # the irreducible factors of the characteristic polynomial of T_p at level L
        key = (group(L), k, p)
        if key not in cache:
            X = SageModularSymbols(group(L), k, sign=1).cuspidal_submodule()
            cache[key] = dict(_absolute_charpoly(X.hecke_matrix(p)).factor())
        return cache[key]

    levels = [L for L in C.divisors() if L % primitive.conductor() == 0]
    new = {L: dimension_new_cusp_forms(group(L), k) > 0 for L in levels}
    candidates = [L for L in levels if new[L]]
    if len(candidates) > 1 and (max(dimension_cusp_forms(group(L), k) for L in candidates)
                                > max(max_dimension, 4 * G.dimension_cusp_forms(k))):
        return None
    primes = [p for p in primes_first_n(number_of_primes + len(N.prime_factors())) if N % p]
    for p in primes[:number_of_primes]:
        if len(candidates) <= 1:
            break
        h = A.hecke_polynomial(p).factor()[0][0]
        n = {}
        keep, pending = [], list(candidates)
        for L in levels:
            # the levels that divide no candidate are not needed
            if not any(M % L == 0 for M in candidates):
                continue
            n[L] = (factors(L, p).get(h, 0) - sum(number_of_divisors(L // M) * n[M] for M in n if L % M == 0)
                    if new[L] else 0)
            if L in candidates:
                pending.remove(L)
                if n[L] > 0:
                    keep.append(L)
            if len(keep) + len(pending) <= 1:
                # the level of f is in keep or pending, so the other levels are excluded
                break
        candidates = keep + pending
    return candidates[0] if len(candidates) == 1 else None


def _absolute_charpoly(T):
    r"""
    Return the characteristic polynomial over the rational numbers of a matrix over a
    number field.

    This is the characteristic polynomial of the matrix as a map of vector spaces over
    `\QQ`, that is, the product of the conjugates of its characteristic polynomial.

    EXAMPLES::

        sage: from modsym_gl2.newform import _absolute_charpoly
        sage: K.<i> = QuadraticField(-1)
        sage: _absolute_charpoly(matrix(K, [[i, 1], [0, 2]]))
        x^4 - 4*x^3 + 5*x^2 - 4*x + 4
        sage: _absolute_charpoly(matrix(QQ, [[1, 2], [3, 4]]))
        x^2 - 5*x - 2
        sage: _absolute_charpoly(matrix(K, 0))
        1
    """
    if T.base_ring() is QQ or not T.nrows():
        return T.charpoly().change_ring(QQ)
    return block_matrix(QQ, [[a.matrix() for a in row] for row in T.rows()], subdivide=False).charpoly()
