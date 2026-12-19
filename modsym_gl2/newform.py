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

If only the level of `f` is needed, it can be found faster from characteristic
polynomials of Hecke operators, see
:meth:`~modsym_gl2.group.GammaG_class.dimension_cusp_forms_by_level`.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.arith.misc import number_of_divisors, primes_first_n
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.matrix.special import block_matrix
from sage.misc.cachefunc import cached_method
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


class Newform_gammaG(Newform):
    r"""
    A newform that has the same Hecke eigenvalues as a cusp form on `\Gamma_G`.

    This class should not be used directly, use
    :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`. It has all methods
    of the newforms of Sage, and in addition the method :meth:`analytic_rank`.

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
    X = SageModularSymbols(group, E.ambient().weight(), sign=1)
    F = X.base_ring()
    R = PolynomialRing(F, 'x')
    g = R(g)
    # the operator theta on X
    theta = matrix(F, X.rank())
    for c, (name, n) in E._theta:
        theta += c * (X.hecke_matrix(n) if name == 'T' else X.character()(n))
    V = X.cuspidal_submodule().free_module()
    if E._theta:
        V = _kernel_on(theta, V, g)

    def polynomial(p):
        # the polynomial P_p such that a_p = P_p(theta)
        a = E.eigenvalue(p)
        return R(a.list() if E.degree() > 1 else a)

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
    right = matrix(F, [[polynomial(p)[j] for j in range(E.degree())] for p in primes]) * matrix(F, rows)
    if left != right:
        return None
    return C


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
