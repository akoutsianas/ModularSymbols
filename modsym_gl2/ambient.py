r"""
Spaces of modular symbols for subgroups of `\GL_2(\ZZ/N\ZZ)`

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)`, and let `\Gamma_G` be the inverse
image of `G` in `\SL_2(\ZZ)`, see :mod:`modsym_gl2.group`. This file implements
the space of modular symbols of weight `k` for `\Gamma_G`, with its Hecke
operators.

EXAMPLES:

The modular curve `X_{\mathrm{ns}}^+(13)`, which belongs to the normaliser of a
non-split Cartan subgroup, has genus three::

    sage: from modsym_gl2.all import *
    sage: G = Gamma_ns_plus(13)
    sage: M = ModularSymbols(G, 2); M
    Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field
    sage: S = M.cuspidal_submodule(); S
    Modular Symbols subspace of dimension 6 of Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field
    sage: S.T(2).charpoly().factor()
    (x^3 + 2*x^2 - x - 1)^2

The space of weight four and sign one::

    sage: M = ModularSymbols(G, 4, sign=1); M
    Modular Symbols space of dimension 24 for Congruence Subgroup Gamma_ns+(13) of weight 4 with sign 1 over Rational Field
    sage: M.cuspidal_submodule().dimension() == G.dimension_cusp_forms(4)
    True

For the groups that Sage knows, the two implementations agree::

    sage: M = ModularSymbols(GammaG(Gamma1(13)), 2, sign=1).cuspidal_submodule()
    sage: N = ModularSymbols(Gamma1(13), 2, sign=1).cuspidal_submodule()
    sage: all(M.hecke_polynomial(p) == N.hecke_polynomial(p) for p in (2, 3, 5, 7))
    True

.. RUBRIC:: The Hecke operators

Let `n` be a positive integer that is prime to `N`, and whose class modulo `N`
is in `\det(G)`. The Hecke operator `T_n` is the sum

.. MATH::

    T_n x = \sum_\alpha \alpha x,

where `\alpha` runs through representatives of the right cosets `\Gamma_G
\alpha` of the integral matrices of determinant `n` whose reduction modulo `N`
is in `G`. Let `\delta_n` be an element of `G` of determinant `n`. By a theorem
of Merel, the operator `T_n` acts on the Manin symbols (see
:mod:`modsym_gl2.manin_symbols`) by

.. MATH::

    T_n [P(X, Y), g] = \sum_M [P(aX + bY, cX + dY), n^{-1} \delta_n g M],

where `M = \begin{pmatrix} a & b \\ c & d \end{pmatrix}` runs through the
Heilbronn matrices of determinant `n`. The same formula with the single matrix
`M = \begin{pmatrix} -1 & 0 \\ 0 & 1 \end{pmatrix}` gives the star involution,
which is defined if `-1` is in `\det(G)`. With `M = \begin{pmatrix} d & 0 \\ 0
& d \end{pmatrix}` and the additional factor `d^{2-k}` it gives the diamond
operator `\langle d \rangle`, which is defined if `d^2` is in `\det(G)`.

REFERENCES:

- E. Assaf, *Computing classical modular forms for arbitrary congruence
  subgroups*, in: Arithmetic Geometry, Number Theory, and Computation, Simons
  Symposia, Springer (2021).

- L. Merel, *Universal Fourier expansions of modular forms*, in: On Artin's
  conjecture for odd 2-dimensional representations, Lecture Notes in
  Mathematics 1585, Springer (1994).
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from weakref import WeakValueDictionary

import numpy as np

from sage.matrix.constructor import matrix
from sage.misc.cachefunc import cached_method
from sage.misc.latex import latex
from sage.misc.verbose import verbose
from sage.modular.arithgroup.arithgroup_generic import ArithmeticSubgroup
from sage.modular.hecke.degenmap import DegeneracyMap
from sage.modular.modsym import modsym as sage_modsym
from sage.modular.modsym.ambient import ModularSymbolsAmbient
from sage.modular.modsym.apply import apply_to_monomial
from sage.modular.modsym.heilbronn import HeilbronnCremona, HeilbronnMerel
from sage.modular.modsym.modular_symbols import ModularSymbol
from sage.modules.free_module import FreeModule_generic
from sage.rings.integer_ring import ZZ
from sage.structure.element import Matrix

from .boundary import BoundarySpace_gammaG
from .double_coset import double_coset_matrix, double_coset_representatives
from .gl2zn import entries_2x2
from .group import GammaG, GammaG_class
from .manin_symbols import ManinSymbolList_gammaG
from .space import ModularSymbolsSpace_gammaG
from .subspace import ModularSymbolsSubspace_gammaG
from .verbose import quiet

_cache = WeakValueDictionary()


def ModularSymbols(group=1, weight=2, sign=0, base_ring=None, use_cache=True,
                   custom_init=None):
    r"""
    Return a space of modular symbols.

    This function extends the function with the same name in Sage. It also
    accepts the groups of this package.

    INPUT:

    - ``group`` -- a group `\Gamma_G`, see :func:`~modsym_gl2.group.GammaG`, or
      any group accepted by Sage's function

    - ``weight`` -- integer greater than one (default: `2`)

    - ``sign`` -- `0`, `1` or `-1` (default: `0`); if the sign is not `0`, then
      the quotient on which the star involution acts as the sign is computed

    - ``base_ring`` -- field (default: the rational numbers)

    - ``use_cache`` -- boolean (default: ``True``); whether to return the same
      object if the function is called again with the same arguments

    - ``custom_init`` -- ignored for the groups `\Gamma_G`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: ModularSymbols(Gamma_ns_plus(11))
        Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(11) of weight 2 with sign 0 over Rational Field
        sage: ModularSymbols(Gamma_ns_plus(11), 4, -1, GF(7))
        Modular Symbols space of dimension 13 for Congruence Subgroup Gamma_ns+(11) of weight 4 with sign -1 over Finite Field of size 7
        sage: ModularSymbols(11, 2)
        Modular Symbols space of dimension 3 for Gamma_0(11) of weight 2 with sign 0 over Rational Field

    If `G` has no element of determinant `-1`, then only sign `0` is possible::

        sage: G = GammaG(7, [[1, 1, 0, 1], [2, 0, 0, 1]])
        sage: ModularSymbols(G, 3)
        Modular Symbols space of dimension 8 for Congruence Subgroup Gamma_G(7) with G generated by [[1, 1, 0, 1], [2, 0, 0, 1]] of weight 3 with sign 0 over Rational Field
        sage: ModularSymbols(G, 3, sign=1)
        Traceback (most recent call last):
        ...
        ValueError: the sign must be 0, because G has no element of determinant -1

    TESTS::

        sage: ModularSymbols(Gamma_ns_plus(11)) is ModularSymbols(Gamma_ns_plus(11))
        True
        sage: ModularSymbols(Gamma_ns_plus(11)) is ModularSymbols(Gamma_ns_plus(11), use_cache=False)
        False
        sage: ModularSymbols(Gamma_ns_plus(11), 1)
        Traceback (most recent call last):
        ...
        ValueError: the weight must be at least 2
        sage: ModularSymbols(Gamma_ns_plus(11), sign=2)
        Traceback (most recent call last):
        ...
        ValueError: sign must be -1, 0, or 1

    The cache distinguishes groups `G` with the same group `\Gamma_G`::

        sage: M = ModularSymbols(GammaG(Gamma0(5)))
        sage: N = ModularSymbols(GammaG(5, [[1, 1, 0, 1], [2, 0, 0, 3]]))
        sage: M is N, M == N
        (False, False)
    """
    if not isinstance(group, GammaG_class):
        return sage_modsym.ModularSymbols(group, weight, sign, base_ring,
                                          use_cache, custom_init)
    key = sage_modsym.canonical_parameters(group, weight, sign, base_ring)
    if use_cache and key in _cache:
        return _cache[key]
    M = ModularSymbolsAmbient_gammaG(*key)
    if use_cache:
        _cache[key] = M
    return M


class ModularSymbolsAmbient_gammaG(ModularSymbolsSpace_gammaG, ModularSymbolsAmbient):
    r"""
    The space of all modular symbols of a given weight for a group `\Gamma_G`.

    This class should not be used directly, use :func:`ModularSymbols`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: M = ModularSymbols(Gamma_ns_plus(3), 4); M
        Modular Symbols space of dimension 3 for Congruence Subgroup Gamma_ns+(3) of weight 4 with sign 0 over Rational Field
        sage: M.basis()
        ([X^2,(1,0;0,1)], [X^2,(1,1;0,1)], [X^2,(1,-1;0,1)])

    Elements can be created from a pair of cusps, from a monomial and a pair
    of cusps, and from a Manin symbol::

        sage: M([2/5, 3])
        -23*[X^2,(1,0;0,1)] - 13*[X^2,(1,1;0,1)] + 12*[X^2,(1,-1;0,1)]
        sage: M([1, 2/5, 3])
        -11/2*[X^2,(1,0;0,1)] - 13/2*[X^2,(1,1;0,1)] + 5*[X^2,(1,-1;0,1)]
        sage: M((1, [2, 1, 1, 1]))
        -1/2*[X^2,(1,1;0,1)] + 1/2*[X^2,(1,-1;0,1)]

    TESTS::

        sage: loads(dumps(M)) == M
        True
        sage: TestSuite(M).run(skip='_test_elements')
    """

    def __init__(self, group, weight, sign, base_ring):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(5), 4, sign=1, base_ring=QQ)
            sage: M.category()
            Category of Hecke modules over Rational Field
        """
        if sign and not group.has_determinant(-1):
            raise ValueError("the sign must be 0, because G has no element of determinant -1")
        ModularSymbolsAmbient.__init__(self, group=group, weight=weight,
                                       sign=sign, base_ring=base_ring)

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(5), 4)
            sage: loads(dumps(M)) is M
            True
        """
        return ModularSymbols, (self.group(), self.weight(), self.sign(), self.base_ring())

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4)  # indirect doctest
            Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(5) of weight 4 with sign 0 over Rational Field
        """
        return (f"Modular Symbols space of dimension {self.dimension()} for "
                f"{self.group()} of weight {self.weight()} with sign {self.sign()} "
                f"over {self.base_ring()}")

    def _latex_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: latex(ModularSymbols(GammaG(5, [[1, 1, 0, 1]]), 4))
            \mathrm{ModSym}_{4}(\Gamma_{G}(5);\Bold{Q})
        """
        return (f"\\mathrm{{ModSym}}_{{{self.weight()}}}({latex(self.group())};"
                f"{latex(self.base_ring())})")

    ###########################################################################
    # dimensions and related spaces
    ###########################################################################

    def _dimension_formula(self):
        r"""
        Return the dimension of this space from the dimension formulas, if they
        can be used.

        This is compared with the dimension of the space that is computed.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2)
            sage: M._dimension_formula(), M.dimension()
            (11, 11)
            sage: ModularSymbols(Gamma_ns_plus(13), 2, sign=1)._dimension_formula() is None
            True
        """
        if self.sign() or self.base_ring().characteristic():
            return None
        G, k = self.group(), self.weight()
        return 2 * G.dimension_cusp_forms(k) + G.dimension_eis(k)

    def _cuspidal_submodule_dimension_formula(self):
        r"""
        Return the dimension of the cuspidal subspace from the dimension
        formulas, if they can be used.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2, sign=1)
            sage: M._cuspidal_submodule_dimension_formula()
            3
        """
        if self.base_ring().characteristic():
            return None
        d = self.group().dimension_cusp_forms(self.weight())
        return d if self.sign() else 2 * d

    def change_ring(self, R):
        r"""
        Return the space of modular symbols over the field ``R``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4).change_ring(GF(5))
            Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(5) of weight 4 with sign 0 over Finite Field of size 5
        """
        return ModularSymbols(self.group(), self.weight(), self.sign(), R)

    def modular_symbols_of_sign(self, sign):
        r"""
        Return the space of modular symbols of the given sign.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4).modular_symbols_of_sign(1)
            Modular Symbols space of dimension 4 for Congruence Subgroup Gamma_ns+(5) of weight 4 with sign 1 over Rational Field
        """
        return ModularSymbols(self.group(), self.weight(), sign, self.base_ring())

    def modular_symbols_of_weight(self, k):
        r"""
        Return the space of modular symbols of weight ``k``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4).modular_symbols_of_weight(6)
            Modular Symbols space of dimension 8 for Congruence Subgroup Gamma_ns+(5) of weight 6 with sign 0 over Rational Field
        """
        return ModularSymbols(self.group(), k, self.sign(), self.base_ring())

    def modular_symbols_of_level(self, G):
        r"""
        Return the space of modular symbols for the group ``G``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4).modular_symbols_of_level(Gamma_ns(5))
            Modular Symbols space of dimension 10 for Congruence Subgroup Gamma_ns(5) of weight 4 with sign 0 over Rational Field

        TESTS::

            sage: ModularSymbols(Gamma_ns_plus(5), 4).modular_symbols_of_level(10)
            Traceback (most recent call last):
            ...
            TypeError: a group is needed, because the level 10 does not determine one
        """
        if not isinstance(G, ArithmeticSubgroup):
            raise TypeError(f"a group is needed, because the level {G} does not determine one")
        return ModularSymbols(G, self.weight(), self.sign(), self.base_ring())

    def manin_symbols(self):
        r"""
        Return the list of Manin symbols.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4).manin_symbols()
            Manin Symbol List of weight 4 for Congruence Subgroup Gamma_ns+(5)
        """
        try:
            return self._manin_symbols
        except AttributeError:
            self._manin_symbols = ManinSymbolList_gammaG(self.group(), self.weight())
        return self._manin_symbols

    def boundary_space(self):
        r"""
        Return the space of boundary symbols.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(5), 4).boundary_space()
            Space of Boundary Modular Symbols of weight 4 for Congruence Subgroup Gamma_ns+(5) with sign 0 over Rational Field
        """
        try:
            return self._boundary_space
        except AttributeError:
            self._boundary_space = BoundarySpace_gammaG(
                self.group(), self.weight(), self.sign(), self.base_ring())
        return self._boundary_space

    ###########################################################################
    # elements
    ###########################################################################

    def _element_constructor_(self, x, computed_with_hecke=False):
        r"""
        Return the element of this space defined by ``x``.

        INPUT: one of

        - a list ``[alpha, beta]`` of two cusps

        - a list ``[i, alpha, beta]`` of an integer and two cusps, for the
          modular symbol `X^i Y^{k-2-i} \{\alpha, \beta\}`

        - a list ``[P, alpha, beta]`` of a homogeneous polynomial and two cusps

        - a pair ``(i, g)`` of an integer and a matrix in `\SL_2(\ZZ)`, for the
          Manin symbol `[X^i Y^{k-2-i}, g]`

        - a matrix ``g`` in `\SL_2(\ZZ)`, for the Manin symbol `[Y^{k-2}, g]`

        - a Manin symbol, a modular symbol or a vector

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M([0, oo])
            -(3,-1;1,0) - (-1,-1;3,2) - (-1,2;3,-7) + (-1,0;3,-1)
            sage: M([1/2, 2/3])
            -(-10,7;-3,2) + (-10,-3;-3,-1)
            sage: M([1, 2/3]) - M([1, 1/2]) == M([1/2, 2/3])
            True

        The symbol only depends on the cusps up to equivalence::

            sage: g = Gamma_ns_plus(11).gen(1)
            sage: alpha, beta = (Cusp(c).apply(g.matrix().list()) for c in (1/2, 2/3))
            sage: M([alpha, beta]) == M([1/2, 2/3])
            True

        TESTS::

            sage: M = ModularSymbols(Gamma_ns_plus(3), 4)
            sage: R.<X,Y> = QQ[]
            sage: M([X^2 + 3*X*Y, 1/2, 1/3]) == M([2, 1/2, 1/3]) + 3*M([1, 1/2, 1/3])
            True
            sage: x = M([1, 1/2, 1/3])
            sage: M(x.modular_symbol_rep()) == x and M(x.manin_symbol_rep()) == x
            True
            sage: all(M(y.modular_symbol_rep()) == M(y) for y in M.manin_symbols().list())
            True
            sage: M(0)
            0
            sage: M(M.free_module().gen(1)) == M.1
            True
            sage: M(SL2Z([1, 1, 0, 1]))
            -[X^2,(1,1;0,1)]
        """
        if isinstance(x, ModularSymbol):
            return self.modular_symbol([x.i(), x.alpha(), x.beta()], check=False)
        if isinstance(x, Matrix) or hasattr(x, 'matrix'):
            return self(self.manin_symbols()(x))
        return ModularSymbolsAmbient._element_constructor_(self, x)

    def manin_symbol(self, x, check=True):
        r"""
        Return the element of this space defined by a Manin symbol.

        INPUT:

        - ``x`` -- a pair ``(i, g)`` of an integer and a matrix in
          `\SL_2(\ZZ)`, or a matrix ``g`` in `\SL_2(\ZZ)`

        - ``check`` -- ignored

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(3), 4)
            sage: M.manin_symbol((2, [1, 1, 0, 1]))
            [X^2,(1,1;0,1)]
            sage: M.manin_symbol([1, 1, 0, 1])
            -[X^2,(1,1;0,1)]
        """
        return self(self.manin_symbols()(x))

    def _modular_symbol_0_to_alpha(self, alpha, i=0):
        r"""
        Return the modular symbol `X^i Y^{k-2-i} \{0, \alpha\}`.

        INPUT:

        - ``alpha`` -- cusp

        - ``i`` -- integer (default: `0`)

        ALGORITHM:

        Let `p_j/q_j` be the convergents of the continued fraction of `\alpha`.
        Then `\{p_{j-1}/q_{j-1}, p_j/q_j\} = g_j \{0, \infty\}`, where `g_j` is
        the matrix with columns `\pm(p_j, q_j)` and `(p_{j-1}, q_{j-1})`, and
        the sign is such that the determinant is `1`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(3), 4)
            sage: M._modular_symbol_0_to_alpha(Cusp(3/5), 2)
            3*[X^2,(1,0;0,1)] + 9*[X^2,(1,1;0,1)] - 3*[X^2,(1,-1;0,1)]
            sage: M._modular_symbol_0_to_alpha(Cusp(oo), 2)
            [X^2,(1,0;0,1)]
        """
        convergents = [(ZZ(0), ZZ(1)), (ZZ(1), ZZ(0))]
        if not alpha.is_infinity():
            cf = alpha._rational_().continued_fraction()
            convergents.extend((cf.p(j), cf.q(j)) for j in range(len(cf)))
        k = self.weight()
        L = self.manin_symbols()
        G = self.group()
        R = self.manin_gens_to_basis()
        result = {}
        sign = 1
        for (p1, q1), (p, q) in zip(convergents, convergents[1:]):
            g = (sign*p, p1, sign*q, q1)
            j = G._table.index(*g)
            for l, c in enumerate(apply_to_monomial(i, k - 2, *g)):
                if c:
                    m = L.index((l, j, 0))
                    result[m] = result.get(m, 0) + c
            sign = -sign
        v = self.free_module()(0)
        for m, c in result.items():
            v += c * R.row(m)
        return self.element_class(self, v)

    ###########################################################################
    # Hecke operators
    ###########################################################################

    @cached_method
    def _two_term_relations(self):
        r"""
        Return the relations with two terms between the Manin symbols.

        OUTPUT: two numpy arrays with entries `t_m` and `s_m`, such that the
        Manin symbol number `m` is `s_m` times the symbol number `t_m`, where
        `s_m` is `0`, `1` or `-1`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(3), 4)._two_term_relations()
            (array([6, 7, 8, 3, 4, 5, 6, 7, 8]),
             array([-1, -1, -1,  1,  1,  1,  1,  1,  1]))
        """
        self.manin_gens_to_basis()
        K = self.base_ring()
        values = {K(-1): -1, K(0): 0, K(1): 1}
        return (np.array([t for t, _ in self._mod2term], dtype=np.int64),
                np.array([values[K(s)] for _, s in self._mod2term], dtype=np.int64))

    def _sum_of_images(self, matrices, rows=None):
        r"""
        Return the matrix of the sum of the operators `[P, g] \mapsto [PM,
        n^{-1} \delta_n g M]` for several matrices `M` of determinant `n`.

        INPUT:

        - ``matrices`` -- numpy array of integers with four rows; its columns
          are matrices with the same determinant

        - ``rows`` -- list of integers; the numbers of the rows that are
          computed (default: all)

        EXAMPLES:

        The star involution::

            sage: from modsym_gl2.all import *
            sage: import numpy as np
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M._sum_of_images(np.array([[-1], [0], [0], [1]]))
            [ 1  0  0  0  1  0]
            [ 0  1  0  0  0  0]
            [ 0  0  1  0  0  0]
            [ 0  0  0  1 -1  0]
            [ 0  0  0  0 -1  0]
            [ 0  0  0  0 -1  1]
            sage: M._sum_of_images(np.array([[-1], [0], [0], [1]]), rows=[0, 2])
            [1 0 0 0 1 0]
            [0 0 1 0 0 0]
        """
        basis = self.manin_basis()
        R = self.manin_gens_to_basis()
        if rows is None:
            rows = range(len(basis))
        k = self.weight()
        table = self.group()._table
        n = len(table)
        target, sign = self._two_term_relations()
        e, f, g, h = matrices
        translates = self.group()._hecke_translates(e[0]*h[0] - f[0]*g[0])
        entries = {}
        monomials = {}
        for r, row in enumerate(rows):
            i, j = divmod(basis[row], n)
            a, b, c, d = translates[:, j]
            cosets = table.index(a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h)
            if k == 2:
                w = np.bincount(target[cosets], weights=sign[cosets])
            else:
                if i not in monomials:
                    # the coefficients can be too large for 64 bits
                    monomials[i] = np.array(
                        [apply_to_monomial(i, k - 2, *m) for m in matrices.T.tolist()],
                        dtype=object).T
                w = np.zeros(len(target), dtype=object)
                for l, P in enumerate(monomials[i]):
                    m = l*n + cosets
                    np.add.at(w, target[m], sign[m] * P)
            for m in np.flatnonzero(w).tolist():
                entries[r, m] = int(w[m])
        W = R.new_matrix(nrows=len(rows), ncols=R.nrows(), entries=entries)
        if hasattr(W, '_matrix_times_matrix_dense'):
            return W._matrix_times_matrix_dense(R)
        return (W * R).dense_matrix()

    def _check_hecke_index(self, n):
        r"""
        Raise an error if the Hecke operator `T_n` is not defined.

        INPUT:

        - ``n`` -- positive integer

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(7, [[1, 1, 0, 1], [2, 0, 0, 1]]), 2)
            sage: M.T(2).charpoly()  # indirect doctest
            x^5 - 6*x^4 + 15*x^3 - 27*x^2 + 36*x - 27
            sage: M.T(3).charpoly()
            Traceback (most recent call last):
            ...
            ValueError: the Hecke operator T_3 is not defined, because G has no element of determinant 3 modulo 7
            sage: M.T(7).charpoly()
            Traceback (most recent call last):
            ...
            ValueError: the Hecke operator T_7 is not defined, because 7 is not prime to the level 7; see the method double_coset_operator
        """
        N = self.level()
        if N.gcd(n) != 1:
            raise ValueError(f"the Hecke operator T_{n} is not defined, "
                             f"because {n} is not prime to the level {N}; "
                             "see the method double_coset_operator")
        if not self.group().has_determinant(n):
            raise ValueError(f"the Hecke operator T_{n} is not defined, because "
                             f"G has no element of determinant {ZZ(n) % N} modulo {N}")

    def _hecke_rows(self, n, rows=None):
        r"""
        Return some rows of the matrix of the Hecke operator `T_n`.

        INPUT:

        - ``n`` -- positive integer

        - ``rows`` -- list of integers; the numbers of the rows that are
          computed (default: all)

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M._hecke_rows(3, [1])
            [ 3  0  0  0  2 -1]
            sage: M._hecke_rows(3) == M.hecke_matrix(3)
            True

        TESTS::

            sage: M._hecke_rows(1) == 1
            True
            sage: M._hecke_rows(6) == M._hecke_rows(2) * M._hecke_rows(3)
            True
        """
        n = ZZ(n)
        self._check_hecke_index(n)
        H = HeilbronnCremona(n) if n.is_prime() else HeilbronnMerel(n)
        return self._sum_of_images(np.array(H.to_list(), dtype=np.int64).T, rows)

    def _compute_hecke_matrix(self, n, **kwds):
        r"""
        Return the matrix of the Hecke operator `T_n`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma1(5)), 3)
            sage: M.hecke_matrix(2)  # indirect doctest
            [ 1 -4  0  0]
            [ 4  1  0  0]
            [ 0  0  4 -1]
            [ 0  0  1  4]

        TESTS:

        The operators `T_n` for composite integers `n`::

            sage: all(M.hecke_matrix(n) == M._hecke_rows(n) for n in (1, 4, 6, 8, 12))
            True
            sage: N = ModularSymbols(Gamma1(5), 3)
            sage: all(M.hecke_matrix(n).charpoly() == N.hecke_matrix(n).charpoly() for n in (4, 6, 8, 9))
            True
            sage: M = ModularSymbols(GammaG(7, [[1, 1, 0, 1], [2, 0, 0, 1]]), 2)
            sage: M.hecke_matrix(9) == M._hecke_rows(9)
            True
        """
        n = ZZ(n)
        self._check_hecke_index(n)
        tm = verbose(f"computing the Hecke operator T_{n}", level=2)
        G = self.group()
        F = list(n.factor())
        # use products if this is possible, which is faster
        if len(F) > 1 and all(G.has_determinant(p**e) for p, e in F):
            result = self.hecke_matrix(F[0][0]**F[0][1])
            for p, e in F[1:]:
                result = result * self.hecke_matrix(p**e)
        elif len(F) == 1 and F[0][1] > 1 and G.has_determinant(F[0][0]):
            p, e = F[0]
            result = (self.hecke_matrix(p) * self.hecke_matrix(p**(e - 1))
                      - p**(self.weight() - 1) * self.diamond_bracket_matrix(p)
                      * self.hecke_matrix(p**(e - 2)))
        else:
            result = self._hecke_rows(n)
        verbose(f"computed the Hecke operator T_{n}", tm, level=2)
        return result

    def _compute_hecke_matrix_prime(self, p, rows=None):
        r"""
        Return some rows of the matrix of the Hecke operator `T_p`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M._compute_hecke_matrix_prime(3, rows=[1])
            [ 3  0  0  0  2 -1]
        """
        return self._hecke_rows(p, rows)

    def _hecke_operator_rows(self, operator, rows):
        r"""
        Return some rows of the matrix of a Hecke operator.

        INPUT:

        - ``operator`` -- a pair ``('T', n)`` for the Hecke operator `T_n`, or
          ``('<>', d)`` for the diamond operator `\langle d \rangle`

        - ``rows`` -- list of integers; the numbers of the rows

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma1(5)), 3)
            sage: M._hecke_operator_rows(('T', 2), [0])
            [ 1 -4  0  0]
            sage: M._hecke_operator_rows(('<>', 2), [0])
            [ 0 -1  0  0]
        """
        name, n = operator
        known = self._hecke_matrices if name == 'T' else self._diamond_matrices
        if n in known:
            return known[n].matrix_from_rows(rows)
        return self._hecke_rows(n, rows) if name == 'T' else self._diamond_rows(n, rows)

    def _hecke_operator_matrix(self, operator):
        r"""
        Return the matrix of a Hecke operator.

        INPUT:

        - ``operator`` -- a pair ``('T', n)`` for the Hecke operator `T_n`, or
          ``('<>', d)`` for the diamond operator `\langle d \rangle`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma1(5)), 3)
            sage: M._hecke_operator_matrix(('<>', 2))
            [ 0 -1  0  0]
            [ 1  0  0  0]
            [ 0  0  0 -1]
            [ 0  0  1  0]
        """
        name, n = operator
        return self.hecke_matrix(n) if name == 'T' else self.diamond_bracket_matrix(n)

    @cached_method
    def _hecke_combination(self, theta):
        r"""
        Return the matrix of a linear combination of Hecke operators.

        INPUT:

        - ``theta`` -- tuple of pairs ``(c, operator)`` of a coefficient and an
          operator as in :meth:`_hecke_operator_matrix`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: A = M._hecke_combination(((1, ('T', 2)), (-3, ('T', 5))))
            sage: A == M.hecke_matrix(2) - 3*M.hecke_matrix(5)
            True
        """
        A = matrix(self.base_ring(), self.rank())
        for c, operator in theta:
            A += c * self._hecke_operator_matrix(operator)
        return A

    @cached_method
    def _hecke_cofactor(self, theta, g, part):
        r"""
        Return a polynomial `h` such that `h(\theta)` is zero on the complement
        of the kernel of `g(\theta)`, and invertible on this kernel.

        INPUT:

        - ``theta`` -- a linear combination of Hecke operators as in
          :meth:`_hecke_combination`

        - ``g`` -- polynomial; a factor of the characteristic polynomial of
          ``theta``

        - ``part`` -- ``'cuspidal'``, ``'eisenstein'`` or ``'all'``; only this
          part of the space is considered

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(17), 2)
            sage: M.cuspidal_submodule().hecke_polynomial(2).factor()
            (x + 1)^2 * (x^2 + x - 3)^2 * (x^3 - 3*x + 1)^2
            sage: x = polygen(QQ)
            sage: M._hecke_cofactor(((1, ('T', 2)),), x + 1, 'cuspidal').factor()
            (x^2 + x - 3) * (x^3 - 3*x + 1)
        """
        A = self._hecke_combination(theta)
        if part == 'cuspidal':
            A = A.restrict(self.cuspidal_submodule().free_module(), check=False)
        elif part == 'eisenstein':
            A = A.restrict(self.eisenstein_submodule().free_module(), check=False)
        f = A.charpoly()
        if self.base_ring().characteristic():
            h = f
            while h % g == 0:
                h //= g
            return h
        # the Hecke operators are diagonalizable
        return f // f.gcd(f.derivative()) // g

    def _hecke_images(self, i, v):
        r"""
        Return the images of the basis element number ``i`` under the Hecke
        operators `T_n` for ``n`` in the list ``v``.

        OUTPUT: a matrix, whose rows are the images

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M.hecke_images(1, [1, 2, 3])  # indirect doctest
            [ 0  1  0  0  0  0]
            [-2 -1  1 -1 -1  1]
            [ 3  0  0  0  2 -1]
        """
        return matrix(self.base_ring(), len(v), self.rank(),
                      [self._hecke_rows(n, [i]).row(0) for n in v])

    def _hecke_image_of_ith_basis_vector(self, n, i):
        r"""
        Return the image of the basis element number ``i`` under the Hecke
        operator `T_n`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M._hecke_image_of_ith_basis_vector(3, 1) == M.T(3)(M.1)
            True
        """
        return self(self._hecke_rows(n, [i]).row(0))

    def _check_diamond_index(self, d):
        r"""
        Raise an error if the diamond operator `\langle d \rangle` is not
        defined.

        INPUT:

        - ``d`` -- integer

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(16, [[1, 1, 0, 1], [7, 0, 0, 1]]), 3)
            sage: M._check_diamond_index(3)
            Traceback (most recent call last):
            ...
            ValueError: the diamond operator <3> is not defined, because G has no element of determinant 9 modulo 16
            sage: M._check_diamond_index(2)
            Traceback (most recent call last):
            ...
            ValueError: the diamond operator <2> is not defined, because 2 is not prime to the level 16
        """
        N, d = self.level(), ZZ(d)
        if N.gcd(d) != 1:
            raise ValueError(f"the diamond operator <{d}> is not defined, "
                             f"because {d} is not prime to the level {N}")
        if not self.group().has_determinant(d**2):
            raise ValueError(f"the diamond operator <{d}> is not defined, because "
                             f"G has no element of determinant {d**2 % N} modulo {N}")

    def _diamond_rows(self, d, rows=None):
        r"""
        Return some rows of the matrix of the diamond operator `\langle d
        \rangle`.

        INPUT:

        - ``d`` -- integer

        - ``rows`` -- list of integers; the numbers of the rows that are
          computed (default: all)

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma1(5)), 3)
            sage: M._diamond_rows(2, [0])
            [ 0 -1  0  0]

        TESTS::

            sage: ModularSymbols(GammaG(Gamma1(5)), 3, base_ring=GF(2))._diamond_rows(2, [0])
            [0 1 0 0]
        """
        N, K, d = self.level(), self.base_ring(), ZZ(d)
        self._check_diamond_index(d)
        while K(d) == 0:
            d += N
        A = self._sum_of_images(np.array([[d], [0], [0], [d]], dtype=np.int64), rows)
        return A * K(d)**(2 - self.weight())

    def _compute_diamond_matrix(self, d):
        r"""
        Return the matrix of the diamond operator `\langle d \rangle`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma1(13)), 2)
            sage: N = ModularSymbols(Gamma1(13), 2)
            sage: all(M.diamond_bracket_matrix(d).charpoly() == N.diamond_bracket_matrix(d).charpoly() for d in [1..12])
            True

        The scalar matrices are in `G`, so that the diamond operators are
        trivial::

            sage: ModularSymbols(Gamma_ns_plus(11), 2).diamond_bracket_matrix(3) == 1
            True
        """
        return self._diamond_rows(d)

    def star_involution(self):
        r"""
        Return the star involution of this space.

        It is defined if `G` has an element of determinant `-1`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: s = M.star_involution(); s
            Hecke module morphism Star involution on Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(11) of weight 2 with sign 0 over Rational Field defined by the matrix
            [ 1  0  0  0  1  0]
            [ 0  1  0  0  0  0]
            [ 0  0  1  0  0  0]
            [ 0  0  0  1 -1  0]
            [ 0  0  0  0 -1  0]
            [ 0  0  0  0 -1  1]
            Domain: Modular Symbols space of dimension 6 for Congruence Subgroup ...
            Codomain: Modular Symbols space of dimension 6 for Congruence Subgroup ...
            sage: M.plus_submodule().dimension(), M.minus_submodule().dimension()
            (5, 1)

        TESTS::

            sage: M = ModularSymbols(GammaG(7, [[1, 1, 0, 1], [2, 0, 0, 1]]), 2)
            sage: M.star_involution()
            Traceback (most recent call last):
            ...
            ValueError: the star involution is not defined, because G has no element of determinant -1
        """
        try:
            return self._star_involution
        except AttributeError:
            pass
        if not self.group().has_determinant(-1):
            raise ValueError("the star involution is not defined, because "
                             "G has no element of determinant -1")
        A = self._sum_of_images(np.array([[-1], [0], [0], [1]], dtype=np.int64))
        self._star_involution = self.Hom(self)(A, f"Star involution on {self}")
        return self._star_involution

    ###########################################################################
    # double cosets
    ###########################################################################

    def _space_for(self, codomain):
        r"""
        Return the space of modular symbols for another group, with the same
        weight, sign and base field.

        INPUT:

        - ``codomain`` -- a space of modular symbols, or a group

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns(5), 4, sign=1)
            sage: M._space_for(Gamma0(3))
            Modular Symbols space of dimension 2 for Congruence Subgroup Gamma0(3) of weight 4 with sign 1 over Rational Field
            sage: M._space_for(M) is M
            True
            sage: M._space_for(ModularSymbols(Gamma_ns_plus(5), 2))
            Traceback (most recent call last):
            ...
            ValueError: the two spaces must have the same weight, sign and base field
        """
        if isinstance(codomain, ArithmeticSubgroup):
            return ModularSymbols(GammaG(codomain), self.weight(), self.sign(), self.base_ring())
        if not isinstance(codomain, ModularSymbolsAmbient_gammaG):
            raise TypeError(f"{codomain} is not a space of modular symbols for a group Gamma_G")
        if any(getattr(codomain, x)() != getattr(self, x)() for x in ('weight', 'sign', 'base_ring')):
            raise ValueError("the two spaces must have the same weight, sign and base field")
        return codomain

    def double_coset_operator(self, alpha, support=None, codomain=None):
        r"""
        Return the map of modular symbols that is defined by a double coset.

        See :mod:`modsym_gl2.double_coset` for the definition. This gives
        operators for the prime numbers that divide the level, where `T_p` is
        not defined.

        INPUT:

        - ``alpha`` -- integral matrix

        - ``support`` -- positive integer (default: the determinant of
          ``alpha``); the double coset is the one of ``alpha`` at the prime
          numbers that divide this integer, and the trivial one at all others

        - ``codomain`` -- a space of modular symbols, or a group (default: this
          space)

        OUTPUT: a morphism of Hecke modules from this space to ``codomain``

        EXAMPLES:

        The operator for the prime number `5` on a non-split Cartan subgroup::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns(5), 4)
            sage: U = M.double_coset_operator([1, 0, 0, 5]).matrix()
            sage: U.charpoly().factor()
            (x - 630) * (x - 126) * (x + 30)^2 * x^4 * (x^2 + 252*x + 77380)
            sage: U * M.hecke_matrix(2) == M.hecke_matrix(2) * U
            True

        For `\Gamma_0(N)` and `\Gamma_1(N)` this is the usual operator::

            sage: M = ModularSymbols(GammaG(Gamma1(8)), 3)
            sage: U = M.double_coset_operator([1, 0, 0, 2])
            sage: U.matrix().charpoly() == ModularSymbols(Gamma1(8), 3).hecke_polynomial(2)
            True

        The Atkin-Lehner operator for `\Gamma_0(20)` and `d = 4`::

            sage: M = ModularSymbols(GammaG(Gamma0(20)), 2)
            sage: W = M.double_coset_operator([0, -1, 4, 0]).matrix()
            sage: W^2 == 1
            True
            sage: W.charpoly() == ModularSymbols(20).atkin_lehner_operator(4).matrix().charpoly()
            True

        For a prime number that does not divide the level this is `T_p`::

            sage: M.double_coset_operator([1, 0, 0, 3]).matrix() == M.hecke_matrix(3)
            True

        The involution of `X_{\mathrm{ns}}(11)`, which comes from the
        normaliser of the Cartan subgroup::

            sage: M = ModularSymbols(Gamma_ns(11), 2)
            sage: w = Gamma_ns_plus(11).gl2_gens()[-1]
            sage: W = M.cuspidal_submodule().double_coset_operator(w, support=11)
            sage: W.matrix().charpoly().factor()
            (x - 1)^2 * (x + 1)^6

        TESTS::

            sage: M = ModularSymbols(GammaG(15, [[1, 1, 0, 1], [1, 0, 3, 1]]), 2)
            sage: M.double_coset_operator([1, 0, 0, 5])
            Traceback (most recent call last):
            ...
            ValueError: there are no rational matrices in the double coset, because of the determinants of G
        """
        codomain = self if codomain is None else self._space_for(codomain)
        R = double_coset_representatives(codomain.group(), self.group(), alpha, support)
        if not R:
            raise ValueError("there are no rational matrices in the double coset, "
                             "because of the determinants of G")
        A = double_coset_matrix(self, codomain, R)
        return self.Hom(codomain)(A, f"of the double coset of {entries_2x2(alpha)}")

    def degeneracy_map(self, codomain, t=1):
        r"""
        Return a degeneracy map.

        Let `H` be the group of this space, let `G` be the group of
        ``codomain``, and let `x` be the diagonal matrix with entries `t` and
        `1`. There are two cases:

        - `x \Gamma_H x^{-1}` is contained in `\Gamma_G`, and the same is true
          for the groups `U_H` and `U_G` of :mod:`modsym_gl2.double_coset`. Then
          the degeneracy map sends `\{a, b\}` to `\{ta, tb\}`.

        - This is true with the roles of `G` and `H` interchanged. Then the
          degeneracy map is the one in the other direction, which sends a
          modular symbol to the sum of its preimages.

        If none of this is true, then we use the matrix that is equal to `x` at
        the prime numbers that divide `t`, and equal to `1` at all others. For
        example, let `G` be a group of level `N`, let `H` be its intersection
        with the upper triangular matrices modulo `t`, and suppose that `t` is
        prime to `N`. Then the degeneracy map sends `\{a, b\}` to `\{\rho a,
        \rho b\}`, where `\rho` is the product of an element of `\SL_2(\ZZ)` and
        `x`, such that `\rho` modulo `N` is in `G`.

        INPUT:

        - ``codomain`` -- a space of modular symbols, or a group

        - ``t`` -- positive integer (default: `1`)

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns(11), 2)
            sage: N = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: f = M.degeneracy_map(N); f
            Hecke module morphism degeneracy map corresponding to f(q) |--> f(q) defined by the matrix
            ...
            sage: f(M([1/2, 1/3])) == N([1/2, 1/3])
            True

        The composition with the map in the other direction is multiplication
        by the index::

            sage: g = N.degeneracy_map(M)
            sage: g.matrix() * f.matrix() == 2
            True

        The two degeneracy maps from `\Gamma_0(22)` to `\Gamma_0(11)`::

            sage: M = ModularSymbols(GammaG(Gamma0(22)), 2)
            sage: N = ModularSymbols(GammaG(Gamma0(11)), 2)
            sage: f = M.degeneracy_map(N, 2)
            sage: f(M([1/2, 1/3])) == N([1, 2/3])
            True
            sage: f.matrix().rank(), M.degeneracy_map(N, 1).matrix().rank()
            (3, 3)

        The codomain can be given by a group::

            sage: M.degeneracy_map(Gamma0(2)).codomain()
            Modular Symbols space of dimension 1 for Congruence Subgroup Gamma0(2) of weight 2 with sign 0 over Rational Field

        The Hecke operator `T_3` is the composition of two degeneracy maps::

            sage: G = Gamma_ns_plus(11)
            sage: H = G.intersection(GammaG(Gamma0(3)))
            sage: M, N = ModularSymbols(G, 2), ModularSymbols(H, 2)
            sage: M.degeneracy_map(N, 1).matrix() * N.degeneracy_map(M, 3).matrix() == M.hecke_matrix(3)
            True

        TESTS::

            sage: M = ModularSymbols(GammaG(Gamma0(22)), 2)

            sage: M.degeneracy_map(Gamma_ns_plus(11))
            Traceback (most recent call last):
            ...
            ValueError: there is no degeneracy map, because none of the two groups is contained in the other one
        """
        codomain = self._space_for(codomain)
        t = ZZ(t)
        if t <= 0:
            raise ValueError("t must be positive")
        H, G = self.group(), codomain.group()

        def is_single_coset(R):
            return sum(len(x) for x in R.values()) == 1

        for support in (t * H.level() * G.level(), t):
            R = double_coset_representatives(G, H, (t, 0, 0, 1), support)
            if is_single_coset(R):
                break
            if is_single_coset(double_coset_representatives(H, G, (t, 0, 0, 1), support)):
                R = double_coset_representatives(G, H, (1, 0, 0, t), support)
                break
        else:
            raise ValueError("there is no degeneracy map, because none of the "
                             "two groups is contained in the other one")
        return DegeneracyMap(double_coset_matrix(self, codomain, R), self, codomain, t)

    ###########################################################################
    # subspaces
    ###########################################################################

    def _is_hecke_equivariant_free_module(self, submodule):
        r"""
        Return whether the subspace ``submodule`` is stable under the first
        few Hecke operators.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M._is_hecke_equivariant_free_module(M.cuspidal_submodule().free_module())
            True
            sage: V = M.free_module()
            sage: M._is_hecke_equivariant_free_module(V.submodule([V.0]))
            False
        """
        for operator in self._hecke_operators()[:8]:
            try:
                self._hecke_operator_matrix(operator).restrict(submodule, check=True)
            except ArithmeticError:
                return False
        return True

    def submodule(self, M, dual_free_module=None, check=True):
        r"""
        Return the subspace defined by ``M``.

        INPUT:

        - ``M`` -- subspace of the vector space :meth:`free_module`, or a list
          of elements of this space that generate it

        - ``dual_free_module`` -- subspace of the dual vector space, or
          ``None`` (default)

        - ``check`` -- boolean (default: ``True``); whether to check that the
          subspace is stable under the Hecke operators

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: S = M.cuspidal_submodule()
            sage: M.submodule(S.basis()) == S
            True
            sage: M.submodule([M.0])
            Traceback (most recent call last):
            ...
            ValueError: The submodule must be invariant under all Hecke operators.
        """
        if not isinstance(M, FreeModule_generic):
            V = self.free_module()
            if not isinstance(M, (list, tuple)):
                M = M.gens()
            M = V.span([V(x.element()) for x in M])
        return ModularSymbolsSubspace_gammaG(self, M, dual_free_module=dual_free_module,
                                             check=check)

    def eisenstein_submodule(self):
        r"""
        Return the Eisenstein subspace.

        This is the complement of the cuspidal subspace that is stable under
        the Hecke operators.

        ALGORITHM:

        Let `p` be a prime number that is congruent to `1` modulo the level.
        Then `T_p` acts as multiplication by `1 + p^{k-1}` on the Eisenstein
        subspace. On the cuspidal subspace, the absolute values of its
        eigenvalues are at most `2 p^{(k-1)/2}`, which is smaller.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2)
            sage: E = M.eisenstein_submodule(); E
            Modular Symbols subspace of dimension 5 of Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field
            sage: E.T(2).charpoly().factor()
            (x + 3) * (x^2 - 3*x + 3) * (x^2 + 3*x + 3)

        TESTS::

            sage: M.cuspidal_submodule().complement() == E
            True
            sage: E.complement() == M.cuspidal_submodule()
            True
            sage: ModularSymbols(Gamma_ns_plus(3), 2).eisenstein_submodule().dimension()
            0
        """
        try:
            return self._eisenstein_submodule
        except AttributeError:
            pass
        rank = self.rank() - self.cuspidal_submodule().rank()
        if rank == 0:
            E = self.free_module().zero_submodule()
        else:
            E = quiet(self._eisenstein_operator().kernel)()
            if E.rank() != rank:
                # this can happen in positive characteristic
                raise NotImplementedError("the Eisenstein subspace could not be computed")
        self._eisenstein_submodule = self.submodule(E, check=False)
        return self._eisenstein_submodule

    def _eisenstein_operator(self):
        r"""
        Return the matrix of a Hecke operator that is zero on the Eisenstein
        subspace and invertible on the cuspidal subspace.

        See :meth:`eisenstein_submodule`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(3), 4)._eisenstein_operator()
            [-216  108  108]
            [ 108 -216  108]
            [ 108  108 -216]
        """
        N = self.level()
        p = next(p for p in range(N + 1, 2**31, N) if ZZ(p).is_prime())
        return self.hecke_matrix(p) - (1 + self.base_ring()(p)**(self.weight() - 1))
