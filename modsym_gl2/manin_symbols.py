r"""
Manin symbols for subgroups of `\GL_2(\ZZ/N\ZZ)`

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)`, and `\Gamma_G` the congruence
subgroup of :mod:`modsym_gl2.group`. A Manin symbol of weight `k` is a symbol

.. MATH::

    [X^i Y^{k-2-i}, g], \qquad 0 \le i \le k-2,

where `g` is a right coset in `\Gamma_G \backslash \SL_2(\ZZ)`. It stands for
the modular symbol

.. MATH::

    g (X^i Y^{k-2-i} \{0, \infty\}).

The elements of `\SL_2(\ZZ)` act on the Manin symbols from the right by
`[P(X, Y), g] M = [P(aX + bY, cX + dY), gM]`, where `M = \begin{pmatrix} a & b
\\ c & d \end{pmatrix}`.

In Sage, a Manin symbol is stored as a triple `(i, u, v)`, where `(u, v)` is
the bottom row of the matrix `g`. This determines the coset for the groups that
Sage knows, but not in general. Here `u` is the number of the coset (see
:meth:`~modsym_gl2.group.GammaG_class.coset_index`) and `v` is `0`.

EXAMPLES::

    sage: from modsym_gl2.all import *
    sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
    sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(5), 4); L
    Manin Symbol List of weight 4 for Congruence Subgroup Gamma_ns+(5)
    sage: len(L)
    30
    sage: x = L((2, [3, 1, 2, 1])); x
    [X^2,(1,-1;0,1)]
    sage: x.tuple()
    (2, 4, 0)
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.modular.cusps import Cusp
from sage.modular.modsym.apply import apply_to_monomial
from sage.modular.modsym.manin_symbol import ManinSymbol, _print_polypart
from sage.modular.modsym.manin_symbol_list import ManinSymbolList
from sage.rings.integer_ring import ZZ

from .gl2zn import entries_2x2


class ManinSymbol_gammaG(ManinSymbol):
    r"""
    A Manin symbol `[X^i Y^{k-2-i}, g]`, where `g` is a right coset of
    `\Gamma_G` in `\SL_2(\ZZ)`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
        sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(5), 2)
        sage: L.manin_symbol(7)
        (0,-1;1,2)

    TESTS::

        sage: x = L.manin_symbol(7)
        sage: loads(dumps(x)) == x
        True
    """

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: x = ModularSymbols(Gamma_ns_plus(5), 4).manin_symbols_basis()[0]
            sage: x.__reduce__()
            (Manin Symbol List of weight 4 for Congruence Subgroup Gamma_ns+(5),
             ((2, 3, 0),))
        """
        return self.parent(), (self.tuple(),)

    def coset(self):
        r"""
        Return the number of the coset `g`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(5), 2)
            sage: L([3, 1, 2, 1]).coset()
            4
        """
        return int(self.u)

    def lift_to_sl2z(self, N=None):
        r"""
        Return a representative of the coset `g` in `\SL_2(\ZZ)`.

        INPUT:

        - ``N`` -- ignored, for compatibility with the Manin symbols of Sage

        OUTPUT: a list of four integers

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(5), 2)
            sage: L([3, 1, 2, 1]).lift_to_sl2z()
            [1, -1, 0, 1]
        """
        g = self.parent().group()._coset_lifts()[self.coset()]
        return [ZZ(x) for x in g]

    def endpoints(self, N=None):
        r"""
        Return the cusps `\alpha` and `\beta` such that this is the Manin symbol
        of a modular symbol of the form `P\{\alpha, \beta\}`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(5), 2)
            sage: L([3, 1, 2, 1]).endpoints()
            (-1, Infinity)
        """
        a, b, c, d = self.lift_to_sl2z()
        return Cusp(b, d), Cusp(a, c)

    def __mul__(self, matrix):
        r"""
        Return the product with an element of `\SL_2(\ZZ)`, in weight two.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(5), 2)
            sage: x = L([3, 1, 2, 1])
            sage: x * [1, 1, 0, 1] == L([3, 4, 2, 3])
            True
        """
        if self.weight() > 2:
            raise NotImplementedError("ModSym * Matrix only implemented in weight 2")
        a, b, c, d = self.lift_to_sl2z()
        e, f, g, h = entries_2x2(matrix)
        return self.parent()((0, [a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h]))

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 2).list()  # indirect doctest
            [(1,0;0,1), (1,1;0,1), (1,-1;0,1)]
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 4).manin_symbol(8)
            [X^2,(1,-1;0,1)]
        """
        g = "({},{};{},{})".format(*self.lift_to_sl2z())
        if self.weight() == 2:
            return g
        return f"[{_print_polypart(self.i, self.weight() - 2 - self.i)},{g}]"

    def _latex_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: latex(ManinSymbolList_gammaG(Gamma_ns_plus(3), 4).manin_symbol(8))
            \left[X^2,\left(\begin{array}{rr} 1 & -1 \\ 0 & 1 \end{array}\right)\right]
        """
        g = r"\left(\begin{{array}}{{rr}} {} & {} \\ {} & {} \end{{array}}\right)".format(*self.lift_to_sl2z())
        if self.weight() == 2:
            return g
        P = _print_polypart(self.i, self.weight() - 2 - self.i)
        return rf"\left[{P},{g}\right]"


class ManinSymbolList_gammaG(ManinSymbolList):
    r"""
    The list of the Manin symbols for the group `\Gamma_G`.

    The symbol `[X^i Y^{k-2-i}, g]`, where `g` is the coset number `j`, has the
    number `i n + j` in this list, where `n` is the number of cosets.

    INPUT:

    - ``group`` -- a group `\Gamma_G`, see :func:`~modsym_gl2.group.GammaG`

    - ``weight`` -- integer greater than one

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
        sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(7), 4); L
        Manin Symbol List of weight 4 for Congruence Subgroup Gamma_ns+(7)
        sage: len(L)
        63

    TESTS::

        sage: loads(dumps(L)) == L
        True

    The actions of `S`, `R` and `R^2` on the list agree with the general
    formula::

        sage: for j in range(len(L)):
        ....:     m, s = L.apply_S(j)
        ....:     assert L.apply(j, [0, -1, 1, 0]) == [(m, s)]
        ....:     assert L.apply(j, [0, -1, 1, -1]) == L.apply_T(j)
        ....:     assert L.apply(j, [-1, 1, -1, 0]) == L.apply_TT(j)
        ....:     m, s = L.apply_I(j)
        ....:     assert L.apply(j, [-1, 0, 0, 1]) == [(m, s)]
    """
    Element = ManinSymbol_gammaG

    def __init__(self, group, weight):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 3)
            sage: L.symbol_list()
            [(0, 0, 0), (0, 1, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0)]
        """
        self._group = group
        self._n = n = int(group.index())
        weight = int(weight)
        symbols = [(i, j, 0) for i in range(weight - 1) for j in range(n)]
        ManinSymbolList.__init__(self, weight, symbols)
        # the elements S, R and R^2 of SL2(Z)
        self._S = group._right_action((0, -1, 1, 0)).tolist()
        self._R = group._right_action((0, -1, 1, -1)).tolist()
        self._RR = group._right_action((-1, 1, -1, 0)).tolist()
        # ... and the images of the monomials
        self._monomials_R = [apply_to_monomial(i, weight - 2, 0, -1, 1, -1)
                             for i in range(weight - 1)]
        self._monomials_RR = [apply_to_monomial(i, weight - 2, -1, 1, -1, 0)
                              for i in range(weight - 1)]

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 3)
            sage: L.__reduce__()
            (<class 'modsym_gl2.manin_symbols.ManinSymbolList_gammaG'>,
             (Congruence Subgroup Gamma_ns+(3), 3))
        """
        return ManinSymbolList_gammaG, (self._group, self._weight)

    def __eq__(self, other):
        r"""
        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L == ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            True
            sage: L == ManinSymbolList_gammaG(Gamma_ns_plus(3), 2)
            False
        """
        return (isinstance(other, ManinSymbolList_gammaG)
                and self._weight == other._weight
                and self._group == other._group)

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L != ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            False
        """
        return not self == other

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: hash(L) == hash(ManinSymbolList_gammaG(Gamma_ns_plus(3), 4))
            True
        """
        return hash((self._weight, self._group))

    def __repr__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)  # indirect doctest
            Manin Symbol List of weight 4 for Congruence Subgroup Gamma_ns+(3)
        """
        return f"Manin Symbol List of weight {self._weight} for {self._group}"

    def _element_constructor_(self, x):
        r"""
        Return a Manin symbol.

        INPUT: one of

        - a pair ``(i, g)`` of an integer and a matrix in `\SL_2(\ZZ)`, for the
          symbol `[X^i Y^{k-2-i}, g]`

        - a matrix ``g`` in `\SL_2(\ZZ)`, for the symbol `[Y^{k-2}, g]`

        - a triple ``(i, j, 0)``, where ``j`` is the number of a coset

        - a Manin symbol

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L((1, [1, 2, 0, 1]))
            [X*Y,(1,-1;0,1)]
            sage: L(SL2Z([1, 2, 0, 1]))
            [Y^2,(1,-1;0,1)]
            sage: L((1, 2, 0))
            [X*Y,(1,-1;0,1)]
            sage: L(L((1, 2, 0)))
            [X*Y,(1,-1;0,1)]

        TESTS::

            sage: L((3, [1, 2, 0, 1]))
            Traceback (most recent call last):
            ...
            ValueError: the exponent 3 is not between 0 and 2
            sage: L((1, [1, 2, 0, 2]))
            Traceback (most recent call last):
            ...
            ValueError: the determinant of [1, 2, 0, 2] is not 1
        """
        if isinstance(x, ManinSymbol_gammaG):
            x = x.tuple()
        elif not (isinstance(x, tuple) and len(x) == 3):
            if isinstance(x, (tuple, list)) and len(x) == 2 and x[0] in ZZ:
                i, g = x
            else:
                i, g = 0, x
            x = (i, self._group.coset_index(g), 0)
        if not 0 <= x[0] <= self._weight - 2:
            raise ValueError(f"the exponent {x[0]} is not between 0 and {self._weight - 2}")
        return self.element_class(self, x)

    def group(self):
        r"""
        Return the group `\Gamma_G`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 4).group()
            Congruence Subgroup Gamma_ns+(3)
        """
        return self._group

    def level(self):
        r"""
        Return the level of `G`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 4).level()
            3
        """
        return self._group.level()

    def index(self, x):
        r"""
        Return the number of the Manin symbol ``x`` in this list.

        INPUT:

        - ``x`` -- a triple `(i, j, 0)`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: [L.index(x.tuple()) for x in L] == list(range(len(L)))
            True
        """
        return int(x[0]) * self._n + int(x[1])

    def normalize(self, x):
        r"""
        Return ``x``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 4).normalize((1, 2, 0))
            (1, 2, 0)
        """
        return x

    def _apply_S_only_0pm1(self):
        r"""
        Return that the method :meth:`apply_S` only returns the coefficients
        `1` and `-1`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)._apply_S_only_0pm1()
            True
        """
        return True

    def apply_S(self, j):
        r"""
        Apply the matrix `S = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}`
        to the Manin symbol number ``j``.

        OUTPUT: a pair ``(m, s)``; the image is `s` times the symbol number `m`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L.apply_S(3)
            (3, -1)
        """
        i, c = divmod(j, self._n)
        return (self._weight - 2 - i)*self._n + self._S[c], -1 if i % 2 else 1

    def apply_I(self, j):
        r"""
        Apply the star involution to the Manin symbol number ``j``.

        It is given by the matrix `\begin{pmatrix} -1 & 0 \\ 0 & 1
        \end{pmatrix}`, see :mod:`modsym_gl2.ambient`.

        OUTPUT: a pair ``(m, s)``; the image is `s` times the symbol number `m`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L.apply_I(4)
            (5, -1)
            sage: L = ManinSymbolList_gammaG(GammaG(3, [[1, 1, 0, 1]]), 4)
            sage: L.apply_I(4)
            Traceback (most recent call last):
            ...
            ValueError: G has no element of determinant 2 modulo 3
        """
        try:
            I = self._I
        except AttributeError:
            I = self._I = self._group._hecke_action((-1, 0, 0, 1)).tolist()
        i, c = divmod(j, self._n)
        return i*self._n + I[c], -1 if i % 2 else 1

    def apply_T(self, j):
        r"""
        Apply the matrix `R = \begin{pmatrix} 0 & -1 \\ 1 & -1 \end{pmatrix}`
        to the Manin symbol number ``j``.

        OUTPUT: a list of pairs ``(m, s)``; the image is the sum of `s` times
        the symbol number `m`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L.apply_T(3)
            [(2, 1), (5, -1)]
        """
        i, c = divmod(j, self._n)
        c = self._R[c]
        return [(l*self._n + c, x) for l, x in enumerate(self._monomials_R[i]) if x]

    def apply_TT(self, j):
        r"""
        Apply the matrix `R^2 = \begin{pmatrix} -1 & 1 \\ -1 & 0
        \end{pmatrix}` to the Manin symbol number ``j``.

        OUTPUT: a list of pairs ``(m, s)``; the image is the sum of `s` times
        the symbol number `m`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L.apply_TT(3)
            [(4, -1), (7, 1)]
        """
        i, c = divmod(j, self._n)
        c = self._RR[c]
        return [(l*self._n + c, x) for l, x in enumerate(self._monomials_RR[i]) if x]

    def apply(self, j, m):
        r"""
        Apply the integral matrix ``m`` to the Manin symbol number ``j``.

        Let `n` be the determinant of `m`. It must be prime to the level, and
        `G` must contain an element `\delta_n` of determinant `n`. The image of
        the symbol `[P, g]` is `[Pm, n^{-1} \delta_n g m]`.

        INPUT:

        - ``j`` -- integer

        - ``m`` -- list of four integers

        OUTPUT: a list of pairs ``(m, s)``; the image is the sum of `s` times
        the symbol number `m`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.manin_symbols import ManinSymbolList_gammaG
            sage: L = ManinSymbolList_gammaG(Gamma_ns_plus(3), 4)
            sage: L.apply(3, [2, 1, 0, 1])
            [(2, 1), (5, 2)]
            sage: L.apply(3, [3, 1, 0, 1])
            Traceback (most recent call last):
            ...
            ValueError: 3 is not prime to the level 3
        """
        i, c = divmod(j, self._n)
        e, f, g, h = (int(x) for x in m)
        A, B, C, D = (int(x) for x in self._group._hecke_translates(e*h - f*g)[:, c])
        c = self._group._table.index(A*e + B*g, A*f + B*h, C*e + D*g, C*f + D*h)
        P = apply_to_monomial(i, self._weight - 2, e, f, g, h)
        return [(l*self._n + c, x) for l, x in enumerate(P) if x]
