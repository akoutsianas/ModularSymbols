r"""
Spaces of modular forms for subgroups of `\GL_2(\ZZ/N\ZZ)`

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)`, and let `\Gamma_G` be the inverse
image of `G` in `\SL_2(\ZZ)`, see :mod:`modsym_gl2.group`. This file computes the
Fourier expansions of the modular forms and of the cusp forms of weight `k \ge
2` on `\Gamma_G`.

Let `h` be the width of the cusp infinity. Then a modular form on `\Gamma_G` is a
power series in `q_h = e^{2 \pi i \tau/h}`, and there is a basis of the space of
modular forms whose coefficients are in the field `\QQ(\zeta_N)`. More
precisely, we compute a basis of a vector space `M_{k, G}` over a subfield `K_G`
of `\QQ(\zeta_N)`. If the determinants of the elements of `G` are all units, then
`K_G = \QQ`, and `M_{k, G}` consists of the modular forms that are defined over
the rational numbers on the modular curve `X_G`. See
:mod:`modsym_gl2.eisenstein` for the definition and for the algorithm. It is not
based on modular symbols.

EXAMPLES:

The modular curve `X_{\mathrm{ns}}^+(11)` is an elliptic curve. Its invariant
differential is a cusp form whose coefficients are in the field
`\QQ(\zeta_{11})`::

    sage: from modsym_gl2.all import *
    sage: S = CuspForms(Gamma_ns_plus(11), 2); S
    Cuspidal subspace of dimension 1 of Modular Forms space of dimension 5 for Congruence Subgroup Gamma_ns+(11) of weight 2 over Rational Field
    sage: f = S.q_expansion_basis(4)[0]; f
    (2*zeta11^9 - 2*zeta11^8 - zeta11^7 + 5*zeta11^6 + 5*zeta11^5 - zeta11^4 - 2*zeta11^3 + 2*zeta11^2 + 3)*q + (zeta11^9 - zeta11^8 - 6*zeta11^7 - 3*zeta11^6 - 3*zeta11^5 - 6*zeta11^4 - zeta11^3 + zeta11^2 - 4)*q^3 + O(q^4)

The eigenvalues of the Hecke operators on cusp forms are the same as on modular
symbols::

    sage: S = CuspForms(Gamma_ns_plus(13), 2)
    sage: S.hecke_polynomial(2)
    x^3 + 2*x^2 - x - 1
    sage: ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule().hecke_polynomial(2)
    x^3 + 2*x^2 - x - 1

For the groups that Sage knows we can compare the Fourier expansions::

    sage: CuspForms(GammaG(Gamma1(13)), 2).q_expansion_basis(8)
    [q - 2*q^2 + q^4 - q^5 + 2*q^6 + O(q^8),
    q^2 - 2*q^3 - q^4 + 2*q^5 + 2*q^6 + O(q^8)]
    sage: CuspForms(Gamma1(13), 2).q_expansion_basis(8)
    [q - 4*q^3 - q^4 + 3*q^5 + 6*q^6 + O(q^8),
    q^2 - 2*q^3 - q^4 + 2*q^5 + 2*q^6 + O(q^8)]
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from math import gcd
from random import Random
from weakref import WeakValueDictionary

from sage.matrix.constructor import matrix
from sage.matrix.special import block_matrix
from sage.misc.cachefunc import cached_method
from sage.misc.functional import cyclotomic_polynomial
from sage.misc.verbose import verbose
from sage.modular.modform import constructor as sage_modform
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import CyclotomicField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.power_series_ring import PowerSeriesRing
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .eisenstein import MAX_PRIME, EisensteinTraces, _EisensteinTable
from .gl2zn import entries_2x2, gl2_inv
from .group import GammaG_class
from .verbose import quiet

_cache = WeakValueDictionary()


def ModularForms(group=1, weight=2, *args, **kwds):
    r"""
    Return a space of modular forms.

    This function extends the function with the same name in Sage. It also
    accepts the groups of this package.

    INPUT:

    - ``group`` -- a group `\Gamma_G`, see :func:`~modsym_gl2.group.GammaG`, or
      any group accepted by Sage's function

    - ``weight`` -- integer greater than one (default: `2`)

    - other arguments -- passed to Sage's function; not allowed for the groups
      `\Gamma_G`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: ModularForms(Gamma_ns_plus(7), 4)
        Modular Forms space of dimension 8 for Congruence Subgroup Gamma_ns+(7) of weight 4 over Rational Field
        sage: ModularForms(11, 2)
        Modular Forms space of dimension 2 for Congruence Subgroup Gamma0(11) of weight 2 over Rational Field

    TESTS::

        sage: ModularForms(Gamma_ns_plus(7), 4) is ModularForms(Gamma_ns_plus(7), 4)
        True
        sage: ModularForms(Gamma_ns_plus(7), 1)
        Traceback (most recent call last):
        ...
        NotImplementedError: the weight must be at least 2
        sage: ModularForms(Gamma_ns_plus(7), 4, GF(5))
        Traceback (most recent call last):
        ...
        TypeError: only the group and the weight can be given for the groups Gamma_G
    """
    if not isinstance(group, GammaG_class):
        return sage_modform.ModularForms(group, weight, *args, **kwds)
    if args or kwds:
        raise TypeError("only the group and the weight can be given for the groups Gamma_G")
    return _space(group, weight, False)


def CuspForms(group=1, weight=2, *args, **kwds):
    r"""
    Return a space of cusp forms.

    This function extends the function with the same name in Sage. It also
    accepts the groups of this package.

    INPUT:

    - ``group`` -- a group `\Gamma_G`, see :func:`~modsym_gl2.group.GammaG`, or
      any group accepted by Sage's function

    - ``weight`` -- integer greater than one (default: `2`)

    - other arguments -- passed to Sage's function; not allowed for the groups
      `\Gamma_G`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: CuspForms(Gamma_ns_plus(13), 2)
        Cuspidal subspace of dimension 3 of Modular Forms space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 over Rational Field
        sage: CuspForms(11, 2)
        Cuspidal subspace of dimension 1 of Modular Forms space of dimension 2 for Congruence Subgroup Gamma0(11) of weight 2 over Rational Field
    """
    if not isinstance(group, GammaG_class):
        return sage_modform.CuspForms(group, weight, *args, **kwds)
    if args or kwds:
        raise TypeError("only the group and the weight can be given for the groups Gamma_G")
    return _space(group, weight, True)


def _space(group, weight, cuspidal):
    r"""
    Return a space of modular forms or cusp forms.

    TESTS::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.modular_forms import _space
        sage: _space(Gamma_ns_plus(13), 2, True) is CuspForms(Gamma_ns_plus(13), 2)
        True
    """
    key = (group, ZZ(weight), cuspidal)
    try:
        return _cache[key]
    except KeyError:
        M = _cache[key] = ModularFormsSpace_gammaG(*key)
        return M


class ModularFormsSpace_gammaG(SageObject):
    r"""
    The space of modular forms, or of cusp forms, of a given weight on a group
    `\Gamma_G`.

    This class should not be used directly, use :func:`ModularForms` or
    :func:`CuspForms`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: M = ModularForms(Gamma_ns_plus(7), 2); M
        Modular Forms space of dimension 2 for Congruence Subgroup Gamma_ns+(7) of weight 2 over Rational Field
        sage: M.q_expansion_basis(3)
        [zeta7^5 - zeta7^4 - zeta7^3 + zeta7^2 + (zeta7^5 - 2*zeta7^4 - 2*zeta7^3 + zeta7^2 + 2)*q + (-6*zeta7^5 - 9*zeta7^4 - 9*zeta7^3 - 6*zeta7^2 - 12)*q^2 + O(q^3),
        2*zeta7^5 + zeta7^4 + zeta7^3 + 2*zeta7^2 + 1 + (-zeta7^5 + 2*zeta7^4 + 2*zeta7^3 - zeta7^2 - 2)*q + O(q^3)]

    TESTS::

        sage: loads(dumps(M)) == M
        True
        sage: TestSuite(M).run()
    """
    def __init__(self, group, weight, cuspidal):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: TestSuite(CuspForms(Gamma_ns_plus(11), 2)).run()
        """
        if weight < 2:
            raise NotImplementedError("the weight must be at least 2")
        self._group = group
        self._weight = weight
        self._cuspidal = cuspidal

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: CuspForms(GammaG(Gamma0(5)), 4)  # indirect doctest
            Cuspidal subspace of dimension 1 of Modular Forms space of dimension 3 for Congruence Subgroup Gamma0(5) of weight 4 over Rational Field
        """
        s = (f"Modular Forms space of dimension {self.ambient().dimension()} for {self._group} "
             f"of weight {self._weight} over {self.base_ring()}")
        if self._cuspidal:
            s = f"Cuspidal subspace of dimension {self.dimension()} of {s}"
        return s

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: S = CuspForms(GammaG(Gamma0(5)), 4)
            sage: loads(dumps(S)) is S
            True
        """
        return _space, (self._group, self._weight, self._cuspidal)

    def __eq__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: M = ModularForms(Gamma_ns_plus(7), 4)
            sage: M == ModularForms(Gamma_ns_plus(7), 4), M == ModularForms(Gamma_ns_plus(7), 6)
            (True, False)
            sage: M == CuspForms(Gamma_ns_plus(7), 4)
            False
        """
        return (isinstance(other, ModularFormsSpace_gammaG)
                and self.__reduce__()[1] == other.__reduce__()[1])

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: ModularForms(Gamma_ns_plus(7), 4) != ModularForms(Gamma_ns_plus(7), 4)
            False
        """
        return not self == other

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: hash(ModularForms(Gamma_ns_plus(7), 4)) == hash(ModularForms(Gamma_ns_plus(7), 4))
            True
        """
        return hash(self.__reduce__()[1])

    def _name(self):
        r"""
        Return the name of this space, as used in messages.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: CuspForms(G, 2)._name(), ModularForms(G, 4)._name()
            ('space of cusp forms of weight 2', 'space of modular forms of weight 4')
        """
        return f"space of {'cusp' if self._cuspidal else 'modular'} forms of weight {self._weight}"

    def group(self):
        r"""
        Return the group.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).group()
            Congruence Subgroup Gamma_ns+(13)
        """
        return self._group

    def level(self):
        r"""
        Return the level of the group `G`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).level()
            13
        """
        return self._group.level()

    def weight(self):
        r"""
        Return the weight.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).weight()
            2
        """
        return self._weight

    def is_cuspidal(self):
        r"""
        Return whether this is a space of cusp forms.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(7), 2).is_cuspidal()
            True
            sage: ModularForms(Gamma_ns_plus(7), 2).is_cuspidal()
            False
        """
        return self._cuspidal

    def ambient(self):
        r"""
        Return the space of all modular forms of this weight.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).ambient()
            Modular Forms space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 over Rational Field
        """
        return _space(self._group, self._weight, False) if self._cuspidal else self

    def cuspidal_submodule(self):
        r"""
        Return the space of cusp forms.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularForms(Gamma_ns_plus(13), 2).cuspidal_submodule()
            Cuspidal subspace of dimension 3 of Modular Forms space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 over Rational Field
        """
        return self if self._cuspidal else _space(self._group, self._weight, True)

    cuspidal_subspace = cuspidal_submodule

    @cached_method
    def dimension(self):
        r"""
        Return the dimension.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 4).dimension()
            18
            sage: ModularForms(Gamma_ns_plus(13), 4).dimension()
            24
        """
        if self._cuspidal:
            return ZZ(self._group.dimension_cusp_forms(self._weight))
        return ZZ(self._group.dimension_modular_forms(self._weight))

    def dimension_by_level(self, method='charpoly', proof=True):
        r"""
        Return the dimensions of the parts of this space of cusp forms that belong to the
        newforms of each level.

        This is the method
        :meth:`~modsym_gl2.group.GammaG_class.dimension_cusp_forms_by_level` of the group;
        see there for the options ``method`` and ``proof``. The determinants of the
        elements of `G` must be all units.

        OUTPUT: a dictionary; its keys are the levels of the newforms, in increasing order,
        and its values add up to :meth:`dimension`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: S = CuspForms(G, 4); S.dimension()
            27
            sage: S.dimension_by_level()
            {11: 4, 121: 23}
            sage: S.dimension_by_level(method='newform')
            {11: 4, 121: 23}

        A group `\Gamma_H(N)` of Sage gives a group `\Gamma_G` with the same cusp forms. The
        newform of level 11 occurs twice, as `f(z)` and `f(3z)`::

            sage: S = CuspForms(GammaG(GammaH(33, [4])), 2)
            sage: S.dimension(), CuspForms(GammaH(33, [4]), 2).dimension()
            (5, 5)
            sage: S.dimension_by_level()
            {11: 2, 33: 3}

        TESTS::

            sage: ModularForms(G, 4).dimension_by_level()
            Traceback (most recent call last):
            ...
            ValueError: only spaces of cusp forms have dimensions by level; use the method cuspidal_submodule
        """
        if not self._cuspidal:
            raise ValueError("only spaces of cusp forms have dimensions by level; use the method cuspidal_submodule")
        return self._group.dimension_cusp_forms_by_level(self._weight, method=method, proof=proof)

    @cached_method
    def base_ring(self):
        r"""
        Return the field `K_G` over which this space is defined.

        It is the field of elements of `\QQ(\zeta_N)` that are fixed by the
        automorphisms `\zeta_N \mapsto \zeta_N^d` for all `d` in `\det(G)`. So it
        is the field of rational numbers if `\det(G)` contains all units.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).base_ring()
            Rational Field
            sage: ModularForms(GammaG(7, [[1, 1, 0, 2]]), 2).base_ring()
            Number Field in a with defining polynomial x^2 + x + 2 with a = -0.50000000000000000? + 1.322875655532296?*I
        """
        basis = self._base_ring_basis()
        n = len(basis)
        if n == 1:
            return QQ
        K = CyclotomicField(self._eisenstein().level())
        basis = [K(x.list()) for x in basis]
        if n == K.degree():
            return K
        c = 0
        while True:
            # a linear combination that generates the field
            x = sum(c**i * y for i, y in enumerate(basis)) if c else basis[-1]
            if x.minpoly().degree() == n:
                return K.subfield(x, 'a')[0]
            c += 1

    @cached_method
    def coefficient_field(self):
        r"""
        Return a field that contains the Fourier coefficients of the basis of
        this space.

        This is the cyclotomic field `\QQ(\zeta_N)`, or the field of rational
        numbers if `G` contains all matrices `\begin{pmatrix} 1 & 0 \\ 0 & d
        \end{pmatrix}`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).coefficient_field()
            Cyclotomic Field of order 13 and degree 12
            sage: CuspForms(GammaG(Gamma1(13)), 2).coefficient_field()
            Rational Field
        """
        E = self._eisenstein()
        if E.fixing_units() == E._units:
            return QQ
        return CyclotomicField(E.level())

    def period(self, gamma=None):
        r"""
        Return the positive integer `h` such that the Fourier expansions are
        power series in `q_h = e^{2 \pi i \tau/h}`.

        It is the width of the cusp infinity, or twice the width if the weight
        is odd and the cusp is irregular.

        INPUT:

        - ``gamma`` -- an element of `\SL_2(\ZZ)`; if it is given, then the cusp
          `\gamma(\infty)` is used

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).period()
            13
            sage: M = CuspForms(GammaG(Gamma0(13)), 2)
            sage: M.period(), M.period([0, -1, 1, 0])
            (1, 13)
        """
        if gamma is None:
            return self._eisenstein().period()
        return self._eisenstein().period(_sl2z_tuple(gamma))

    def sturm_bound(self):
        r"""
        Return an integer `B` such that a modular form in this space is zero if
        the coefficients of `q_h^0, \ldots, q_h^B` in its Fourier expansion are
        zero.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2).sturm_bound()
            13
        """
        G = self._group
        width = G.cusp_width((1, 0))
        return self._weight * G.projective_index() * (self.period() // width) // 12

    ###########################################################################
    # the basis
    ###########################################################################

    @cached_method
    def _eisenstein(self):
        r"""
        Return the object that computes traces of products of Eisenstein series.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2)._eisenstein()
            Traces of products of 2 Eisenstein series of level 13 for Congruence Subgroup Gamma_ns+(13)
        """
        return EisensteinTraces(self._group, self._weight)

    @cached_method
    def _base_ring_basis(self):
        r"""
        Return a basis of the field `K_G` over the rational numbers.

        OUTPUT: list of polynomials; the elements of the basis are the values of
        these polynomials at `\zeta_N`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 2)._base_ring_basis()
            [1]
            sage: ModularForms(GammaG(7, [[1, 1, 0, 2]]), 2)._base_ring_basis()
            [1, z^4 + z^2 + z]
        """
        E = self._eisenstein()
        N, phi = E.level(), len(E._units)
        R = PolynomialRing(ZZ, 'z')
        modulus = R(cyclotomic_polynomial(N))
        n = phi // len(E._dets)
        # the traces of the powers of zeta_N
        basis, rank = [R.one()], 1
        A = matrix(QQ, 1, phi, [1] + [0]*(phi - 1))
        for j in range(1, phi):
            if rank == n:
                break
            x = R.sum(R.monomial(j*d % N) for d in E._dets) % modulus
            B = A.stack(matrix(QQ, 1, phi, x.padded_list(phi)))
            if B.rank() > rank:
                A, rank = B, rank + 1
                basis.append(x)
        return basis

    @cached_method
    def _traces(self):
        r"""
        Return a list of traces of products of Eisenstein series that is a basis
        of the space of all modular forms over the field `K_G`.

        OUTPUT: a list of pairs `((v_1, \ldots, v_k), j)`, see
        :meth:`modsym_gl2.eisenstein.EisensteinTraces.matrix`

        ALGORITHM:

        We try random products until we have found a basis. To find out whether
        traces are linearly independent, we compute their Fourier expansions
        modulo a prime number.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularForms(Gamma_ns_plus(7), 2)._traces()
            [(((3, 4), (3, 6)), 1), (((3, 4), (3, 6)), 2)]
        """
        if self._cuspidal:
            return self.ambient()._traces()
        dim = self.dimension()
        if dim == 0:
            return []
        E = self._eisenstein()
        N = int(E.level())
        prec = self.sturm_bound() + 1
        table = _EisensteinTable(N, self._weight, self.period(), prec, MAX_PRIME)
        F = GF(table.ell)
        basis = matrix(F, 0, prec)
        traces = []
        rng = Random(0)
        exponents = list(range(len(E._units)))
        failures = 0
        while len(traces) < dim:
            vectors = tuple(divmod(rng.randrange(1, N*N), N) for _ in range(self._weight))
            rows = E._coefficients(table, vectors, exponents, [1], (1, 0, 0, 1))[0]
            A = basis.stack(matrix(F, rows.tolist()))
            pivots = A.pivot_rows()
            new = [i - len(traces) for i in pivots if i >= len(traces)]
            if new:
                traces += [(vectors, j) for j in new]
                basis = A.matrix_from_rows(pivots)
                failures = 0
            else:
                failures += 1
                if failures > 1000:
                    raise RuntimeError("the products of Eisenstein series do not generate the space")
        return traces

    def _times_base_ring(self, A):
        r"""
        Multiply some vectors by the elements of the basis of `K_G`.

        INPUT:

        - ``A`` -- integral matrix; its rows are vectors of elements of
          `\ZZ[\zeta_N]`

        OUTPUT: a matrix whose rows are the products of the rows of ``A`` and
        the elements of :meth:`_base_ring_basis`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularForms(GammaG(7, [[1, 1, 0, 2]]), 2)
            sage: M._times_base_ring(matrix(ZZ, [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]]))
            [ 1  0  0  0  0  0  0  0  0  0  1  0]
            [ 0  1  1  0  1  0 -1  0 -1 -1 -1  0]
        """
        basis = self._base_ring_basis()
        if len(basis) == 1:
            return A
        E = self._eisenstein()
        phi = len(E._units)
        R = basis[0].parent()
        modulus = R(cyclotomic_polynomial(E.level()))
        B = matrix(ZZ, A.nrows() * A.ncols() // phi, phi, A.list())
        products = []
        for x in basis:
            C = matrix(ZZ, [(x * R.monomial(i) % modulus).padded_list(phi) for i in range(phi)])
            products.append(matrix(ZZ, A.nrows(), A.ncols(), (B * C).list()))
        return block_matrix(ZZ, len(products), 1, products, subdivide=False)

    def _trace_matrix(self, prec, gamma=(1, 0, 0, 1), scalar=1):
        r"""
        Return the Fourier coefficients of a basis of the space of all modular
        forms over the rational numbers.

        INPUT:

        - ``prec`` -- positive integer

        - ``gamma`` -- 4-tuple of integers; a matrix of determinant `1`

        - ``scalar`` -- integer that is prime to the level

        OUTPUT: an integral matrix; its rows contain the Fourier coefficients
        of the forms `f|\gamma`, where `f` is the product of an element of the
        basis of `K_G` and one of the traces of :meth:`_traces`; the traces are
        transformed by the scalar matrix

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularForms(Gamma_ns_plus(7), 2)
            sage: M._trace_matrix(1)
            [112   0 196 140 140 196]
            [ 56   0 168   0   0 168]
        """
        N = self._eisenstein().level()
        s = ZZ(scalar)
        traces = [(tuple((x*s % N, y*s % N) for x, y in vectors), j*s**2 % N)
                  for vectors, j in self._traces()]
        return self._times_base_ring(self._eisenstein().matrix(traces, int(prec), gamma))

    def _cusps_up_to_conjugation(self):
        r"""
        Return representatives of the orbits of the Galois group of
        `\QQ(\zeta_N)` over `K_G` on the cusps.

        OUTPUT: a list of pairs `(r, s)` which represent the cusps `r/s`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_ns_plus(13)
            sage: G.ncusps()
            6
            sage: CuspForms(G, 2)._cusps_up_to_conjugation()
            [(1, 0)]
        """
        G = self._group
        N = G.level()
        reps = G._cusp_classes()[1]
        inverses = [gl2_inv(x, N) for x in G._gens]
        result = []
        seen = set()
        for i, (r, s) in enumerate(reps):
            if i in seen:
                continue
            result.append((r, s))
            seen.add(i)
            todo = [(r, s)]
            while todo:
                r, s = todo.pop()
                for a, b, c, d in inverses:
                    j = G._cusp_class(a*r + b*s, c*r + d*s)
                    if j not in seen:
                        seen.add(j)
                        todo.append(reps[j])
        return result

    @cached_method
    def _basis(self):
        r"""
        Return the basis of this space.

        OUTPUT:

        - an integral matrix; its rows contain the Fourier coefficients of the
          elements of the basis of this space, up to the Sturm bound

        - a rational matrix ``U``; if ``A`` is the output of
          :meth:`_trace_matrix` for any precision, then the rows of ``U*A``
          contain the Fourier coefficients of the elements of the basis

        ALGORITHM:

        The rows of the first matrix are an LLL-reduced basis of the lattice of
        modular forms with coefficients in `\ZZ[\zeta_N]`. If `K_G` is not the
        field of rational numbers, then we choose a basis over `K_G` among the
        rows.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: B, U = ModularForms(Gamma_ns_plus(7), 2)._basis()
            sage: B
            [  0   0   1  -1  -1   1   2   0   1  -2  -2   1 -12   0  -6  -9  -9  -6   1   0  -3  -1  -1  -3]
            [  1   0   2   1   1   2  -2   0  -1   2   2  -1   0   0   0   0   0   0   5   0 -15  -5  -5 -15]
            sage: U
            [-1/140   1/70]
            [ 1/140  1/280]
            sage: U * ModularForms(Gamma_ns_plus(7), 2)._trace_matrix(4) == B
            True
        """
        dim = self.dimension()
        prec = self.sturm_bound() + 1
        tm = verbose(f"computing a basis of the {self._name()}, of dimension {dim}", level=2)
        E = self._eisenstein()
        phi = len(E._units)
        A = self._trace_matrix(prec)
        if dim == 0:
            return matrix(ZZ, 0, prec*phi), matrix(QQ, 0, A.nrows())
        B = A
        if self._cuspidal:
            # the modular forms whose constant coefficients at all cusps are zero
            constants = []
            for r, s in self._cusps_up_to_conjugation():
                _, x, y = ZZ(r).xgcd(s)
                constants.append(self._trace_matrix(1, (r, -y, s, x)))
            C = block_matrix(ZZ, 1, len(constants), constants, subdivide=False)
            B = quiet(C.left_kernel_matrix)() * A
        B = _reduced_lattice_basis(B)
        n = len(self._base_ring_basis())
        if B.nrows() != n * dim:
            raise RuntimeError("the dimension is wrong, this is a bug")
        if n > 1:
            # choose a basis over K_G
            table = _EisensteinTable(E.level(), 1, 1, 1, MAX_PRIME)
            F = GF(table.ell)
            z = matrix(F, phi, 1, [F(table.z)**i for i in range(phi)])
            reduction = matrix(F, B.nrows(), prec, (matrix(F, B.nrows()*prec, phi, B.list()) * z).list())
            B = B.matrix_from_rows(reduction.pivot_rows())
        # solve the linear equation U*A = B
        columns = _independent_columns(A)
        U = A.matrix_from_columns(columns).change_ring(QQ).solve_left(B.matrix_from_columns(columns))
        verbose(f"computed a basis of the {self._name()}", tm, level=2)
        return B, U

    def _coefficient_matrix(self, prec, gamma=None):
        r"""
        Return the Fourier coefficients of the elements of the basis of this
        space.

        INPUT:

        - ``prec`` -- positive integer

        - ``gamma`` -- 4-tuple of integers, a matrix of determinant `1`
          (default: the identity)

        OUTPUT: a rational matrix; its rows contain the coefficients of `q_h^0,
        \ldots, q_h^{\mathrm{prec} - 1}` in the Fourier expansions of `f|\gamma`,
        where `f` is in the basis, and each coefficient is given by `\phi(N)`
        rational numbers, with respect to the basis `1, \zeta_N, \zeta_N^2,
        \ldots` of `\QQ(\zeta_N)`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = CuspForms(Gamma_ns_plus(7), 4)
            sage: S._coefficient_matrix(3)
            [ 0  0  0  0  0  0  0  0  0  0  0  0  0  0  1  0  0  1]
            [ 0  0  0  0  0  0  0  0  0  0  0  0  1  0  0 -1 -1  0]
            [ 0  0  0  0  0  0  1  0  1  1  1  1  0  0 -2  0  0 -2]
            [ 0  0  0  0  0  0  1  0  0  0  0  0  3  0  0 -1 -1  0]
            [ 0  0  0  0  0  0  1  0  0  1  1  0  1  0 -2 -3 -3 -2]
            sage: S._coefficient_matrix(2, (0, -1, 1, 0))
            [ 0  0  0  0  0  0  0  0  0  0  0  0]
            [ 0  0  0  0  0  0  0  0  0  0  0  0]
            [ 0  0  0  0  0  0  0  0 -1  0  0 -1]
            [ 0  0  0  0  0  0  1  0  0  0  0  0]
            [ 0  0  0  0  0  0  0  0 -1 -1 -1 -1]
        """
        B, U = self._basis()
        if gamma is not None:
            return U * self._trace_matrix(prec, gamma)
        n = prec * len(self._eisenstein()._units)
        if n <= B.ncols():
            return B.matrix_from_columns(range(n)).change_ring(QQ)
        try:
            A = self._long_basis
        except AttributeError:
            A = None
        if A is None or A.ncols() < n:
            A = self._long_basis = U * self._trace_matrix(prec)
        return A.matrix_from_columns(range(n)) if A.ncols() > n else A

    def q_expansion_basis(self, prec=6, gamma=None):
        r"""
        Return the Fourier expansions of the elements of a basis of this space.

        INPUT:

        - ``prec`` -- positive integer (default: `6`)

        - ``gamma`` -- an element of `\SL_2(\ZZ)` (default: the identity)

        OUTPUT: a list of power series in `q = q_h = e^{2 \pi i \tau/h}`, where
        `h` is the integer returned by :meth:`period`; their coefficients are
        in the field returned by :meth:`coefficient_field`

        The power series are a basis of the vector space `M_{k, G}` over the
        field `K_G` (see :meth:`base_ring`), or of its subspace of cusp forms.
        They are also a basis of the space of modular forms over the complex
        numbers.

        If ``gamma`` is given, then the Fourier expansions are those of the
        modular forms `f|\gamma`, where `f` is in the basis. These are the
        Fourier expansions of `f` at the cusp `\gamma(\infty)`, and `h` is the
        width of this cusp.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(11), 2).q_expansion_basis(3)
            [(2*zeta11^9 - 2*zeta11^8 - zeta11^7 + 5*zeta11^6 + 5*zeta11^5 - zeta11^4 - 2*zeta11^3 + 2*zeta11^2 + 3)*q + O(q^3)]

        A group with rational Fourier coefficients::

            sage: M = ModularForms(GammaG(Gamma0(6)), 2)
            sage: M.q_expansion_basis(8)
            [q^2 - 2*q^3 + 3*q^4 - q^6 + O(q^8),
            q + 5*q^3 - 2*q^4 + 6*q^5 + 4*q^6 + 8*q^7 + O(q^8),
            1 + 24*q^3 + 24*q^6 + O(q^8)]

        The Fourier expansions at the cusp `0`, which has width `6`::

            sage: M.q_expansion_basis(5, gamma=[0, -1, 1, 0])
            [-1/432 + 1/36*q - 5/36*q^2 + 13/36*q^3 - 17/36*q^4 + O(q^5),
            -7/432 + 1/36*q + 7/36*q^2 - 23/36*q^3 + 19/36*q^4 + O(q^5),
            -1/18 - 4/3*q - 4/3*q^2 - 16/3*q^3 - 4/3*q^4 + O(q^5)]
            sage: M.period([0, -1, 1, 0])
            6

        An example where the cusp infinity is irregular::

            sage: M = ModularForms(GammaG(4, [[-1, 1, 0, -1], [1, 0, 0, -1]]), 3)
            sage: M.period(), M.group().cusp_width(oo)
            (2, 1)
            sage: M.q_expansion_basis(10)
            [q^3 + 6*q^7 + O(q^10), q + 26*q^5 + 73*q^9 + O(q^10)]

        TESTS::

            sage: CuspForms(GammaG(Gamma0(5)), 2).q_expansion_basis(10)
            []
            sage: ModularForms(GammaG(1, []), 12).q_expansion_basis(4)
            [q - 24*q^2 + 252*q^3 + O(q^4), 1 + 196560*q^2 + 16773120*q^3 + O(q^4)]
            sage: ModularForms(GammaG(1, []), 12).q_expansion_basis(4, gamma=[2, 1, 1, 1])
            [q - 24*q^2 + 252*q^3 + O(q^4), 1 + 196560*q^2 + 16773120*q^3 + O(q^4)]
            sage: ModularForms(GammaG(1, []), 12).q_expansion_basis(0)
            Traceback (most recent call last):
            ...
            ValueError: the precision must be positive
        """
        prec = ZZ(prec)
        if prec <= 0:
            raise ValueError("the precision must be positive")
        if gamma is None:
            K = self.coefficient_field()
        else:
            gamma = _sl2z_tuple(gamma)
            K = CyclotomicField(self._eisenstein().level())
        R = PowerSeriesRing(K, 'q')
        phi = len(self._eisenstein()._units)
        result = []
        for row in self._coefficient_matrix(prec, gamma).rows():
            row = row.list()
            if K is QQ:
                c = row[::phi]
            else:
                c = [K(row[i:i + phi]) for i in range(0, prec*phi, phi)]
            result.append(R(c, prec))
        return result

    ###########################################################################
    # Hecke operators
    ###########################################################################

    @cached_method
    def hecke_matrix(self, p):
        r"""
        Return the matrix of the Hecke operator `T_p` with respect to the basis
        of :meth:`q_expansion_basis`.

        INPUT:

        - ``p`` -- prime number that does not divide the level

        OUTPUT: a rational matrix; the row number `i` contains the coefficients
        of `T_p f_i`, where `f_i` is the element number `i` of the basis

        .. NOTE::

            This is only implemented if the determinants of the elements of `G`
            are all units. To compute the eigenvalues it is faster to use
            modular symbols.

        ALGORITHM:

        Let `\sigma_p` be the automorphism `\zeta_N \mapsto \zeta_N^p`, and let `f
        = \sum a_n q_h^n` be a modular form that is fixed by the action of `G`.
        Then

        .. MATH::

            T_p f = \sum_n \left( \sigma_p^{-1}(a_{pn}) + p^{k-1}
            \sigma_p(b_{n/p}) \right) q_h^n,

        where `\sum b_n q_h^n` is the image of `f` under the action of the
        inverse of the scalar matrix `p`. If it is in `G`, then `a_n = b_n`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = CuspForms(Gamma_ns_plus(13), 2)
            sage: S.hecke_matrix(2)
            [ 0  1  0]
            [ 1 -1 -1]
            [ 0 -1 -1]
            sage: S.hecke_matrix(2).charpoly().factor()
            x^3 + 2*x^2 - x - 1
            sage: S.hecke_matrix(2) * S.hecke_matrix(3) == S.hecke_matrix(3) * S.hecke_matrix(2)
            True

        TESTS:

        A group that does not contain the scalars::

            sage: G = GammaG(8, [[1, 2, 4, 3], [3, 1, 0, 1], [1, 0, 0, 5]])
            sage: M = ModularForms(G, 3)
            sage: for p in (3, 5):
            ....:     f = M.hecke_matrix(p).charpoly()
            ....:     X = ModularSymbols(G, 3, sign=1)
            ....:     g = X.cuspidal_submodule().hecke_polynomial(p)
            ....:     assert f % g == 0 and f.degree() > 1

            sage: S.hecke_matrix(13)
            Traceback (most recent call last):
            ...
            ValueError: the Hecke operator T_13 is not defined, because 13 divides the level 13
            sage: S.hecke_matrix(4)
            Traceback (most recent call last):
            ...
            NotImplementedError: 4 is not a prime number
            sage: CuspForms(GammaG(Gamma(7)), 2).hecke_matrix(2).charpoly()
            x^3 - 1
            sage: [CuspForms(GammaG(1, []), 12).hecke_matrix(p) for p in (2, 3)]
            [[-24], [252]]
        """
        p = ZZ(p)
        G, N, k = self._group, self._group.level(), self._weight
        if not p.is_prime():
            raise NotImplementedError(f"{p} is not a prime number")
        if p.divides(N):
            raise ValueError(f"the Hecke operator T_{p} is not defined, because {p} divides the level {N}")
        if not G.has_surjective_determinant():
            raise NotImplementedError("Hecke operators are only implemented if det(G) contains all units")
        tm = verbose(f"computing the Hecke operator T_{p} on the {self._name()}", level=2)
        E = self._eisenstein()
        N, phi = E.level(), len(E._units)
        bound = self.sturm_bound() + 1
        A = self._coefficient_matrix(p * (bound - 1) + 1)
        if G.gl2_contains([p, 0, 0, p]):
            B = A
        else:
            B = self._basis()[1] * self._trace_matrix(bound, scalar=p.inverse_mod(N))
        # the matrix of sigma_p on the coefficients
        sigma = matrix.identity(QQ, phi)
        if self.coefficient_field() is not QQ:
            R = PolynomialRing(ZZ, 'z')
            modulus = R(cyclotomic_polynomial(N))
            sigma = matrix(QQ, [(R.monomial(p*i % N) % modulus).padded_list(phi) for i in range(phi)])
        inverse = sigma.inverse()
        blocks = []
        for n in range(bound):
            C = A.matrix_from_columns(range(p*n*phi, (p*n + 1)*phi)) * inverse
            if n % p == 0:
                m = n // p
                C += p**(k - 1) * B.matrix_from_columns(range(m*phi, (m + 1)*phi)) * sigma
            blocks.append(C)
        T = block_matrix(QQ, 1, bound, blocks, subdivide=False)
        columns = _independent_columns(self._basis()[0])
        result = A.matrix_from_columns(columns).solve_left(T.matrix_from_columns(columns))
        verbose(f"computed the Hecke operator T_{p} on the {self._name()}", tm, level=2)
        return result

    def hecke_polynomial(self, p, var='x'):
        r"""
        Return the characteristic polynomial of the Hecke operator `T_p`.

        See :meth:`hecke_matrix`.

        INPUT:

        - ``p`` -- prime number that does not divide the level

        - ``var`` -- string (default: ``'x'``)

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: CuspForms(Gamma_ns_plus(13), 4).hecke_polynomial(2).factor()
            (x - 5) * (x - 4) * (x + 4) * (x^2 - 5*x + 2) * (x^2 + x - 4) * (x^2 + 5*x + 2) * (x^9 - 5*x^8 - 42*x^7 + 205*x^6 + 486*x^5 - 2310*x^4 - 1257*x^3 + 5898*x^2 + 1464*x - 344)
            sage: S = ModularSymbols(Gamma_ns_plus(13), 4, sign=1).cuspidal_submodule()
            sage: S.hecke_polynomial(2).factor()
            (x - 5) * (x - 4) * (x + 4) * (x^2 - 5*x + 2) * (x^2 + x - 4) * (x^2 + 5*x + 2) * (x^9 - 5*x^8 - 42*x^7 + 205*x^6 + 486*x^5 - 2310*x^4 - 1257*x^3 + 5898*x^2 + 1464*x - 344)
        """
        return self.hecke_matrix(p).charpoly(var)


def _sl2z_tuple(gamma):
    r"""
    Return the entries of a matrix in `\SL_2(\ZZ)`.

    EXAMPLES::

        sage: from modsym_gl2.modular_forms import _sl2z_tuple
        sage: _sl2z_tuple([[1, 2], [0, 1]]), _sl2z_tuple(SL2Z([2, 1, 1, 1]))
        ((1, 2, 0, 1), (2, 1, 1, 1))
        sage: _sl2z_tuple([1, 2, 0, 2])
        Traceback (most recent call last):
        ...
        ValueError: the determinant of [1, 2, 0, 2] is not 1
    """
    entries = entries_2x2(gamma)
    a, b, c, d = (ZZ(x) for x in entries)
    if a*d - b*c != 1:
        raise ValueError(f"the determinant of {entries} is not 1")
    return (a, b, c, d)


@quiet
def _independent_columns(A):
    r"""
    Return a maximal set of linearly independent columns of a matrix.

    INPUT:

    - ``A`` -- integral matrix whose rows are linearly independent

    OUTPUT: tuple of integers; the numbers of the columns

    EXAMPLES::

        sage: from modsym_gl2.modular_forms import _independent_columns
        sage: _independent_columns(matrix(ZZ, [[1, 2, 3, 4], [2, 4, 7, 9]]))
        (0, 2)
        sage: _independent_columns(matrix(ZZ, [[1, 0], [0, previous_prime(2^23)]]))
        (0, 1)
        sage: _independent_columns(matrix(ZZ, 0, 3))
        ()
    """
    # up to this bound Sage uses the fastest linear algebra
    p = ZZ(2**23)
    while True:
        p = p.previous_prime()
        columns = A.change_ring(GF(p)).pivots()
        if len(columns) == A.nrows():
            return columns


@quiet
def _reduced_lattice_basis(B):
    r"""
    Return an LLL-reduced basis of the lattice of integral vectors in the row
    space of a matrix.

    INPUT:

    - ``B`` -- integral matrix whose rows are linearly independent

    EXAMPLES::

        sage: from modsym_gl2.modular_forms import _reduced_lattice_basis
        sage: _reduced_lattice_basis(matrix(ZZ, [[2, 4, 6], [3, 6, 10]]))
        [0 0 1]
        [1 2 0]
        sage: _reduced_lattice_basis(matrix(ZZ, 0, 3))
        []
    """
    rows = []
    for row in B.rows():
        c = row.list()
        rows.append(row / gcd(*(int(x) for x in c)))
    if not rows:
        return B
    L = matrix(ZZ, rows).saturation().LLL()
    # the first nonzero entry of each row should be positive
    rows = []
    for row in L.rows():
        rows.append(row if next(x for x in row if x) > 0 else -row)
    return matrix(ZZ, rows)
