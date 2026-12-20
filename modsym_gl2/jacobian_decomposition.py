r"""
Decomposition of the Jacobian of a modular curve up to isogeny

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` whose determinants are all units modulo `N`.
The Jacobian `J_G` of the modular curve `X_G` is isogenous over `\QQ` to a product

.. MATH::

    J_G \sim \prod_f A_f^{m_f},

where `f` runs over representatives of Galois orbits of newforms of weight `2`, `A_f` is
the abelian variety of `f`, and `m_f \geq 1` is the multiplicity. The dimension of `A_f`
is the degree `[K_f : \QQ]` of the field `K_f` of Fourier coefficients of `f`. The
newforms belong to the simple parts of the space of cuspidal modular symbols of weight
`2` and sign `1` for `\Gamma_G`, and the dimension of the part of `f` is
`m_f [K_f : \QQ]`, see :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`.

The analytic rank `r_f` of `f` is the order of vanishing of `L(f, s)` at `s = 1`. If
all conjugates of each newform `f` have the same analytic rank, then the analytic rank
of `J_G` is `\sum_f m_f [K_f : \QQ] r_f`. This is known if all `r_f` are at most one.
If, in addition, the newforms with `r_f = 1` have the trivial character, then this is
the rank of `J_G(\QQ)`, see
:meth:`~modsym_gl2.group.GammaG_class.mordell_weil_rank`.

EXAMPLES:

The modular curve 11.132.6.b.1 in the LMFDB has genus six. Its Jacobian is isogenous
to `E^2 \times E_1 \times E_2 \times E_3 \times E_4`, where `E` is the elliptic curve
of conductor `11`, and the curves `E_i` have conductor `121`. One of them has rank one::

    sage: from modsym_gl2.all import *
    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: J = G.jacobian_decomposition(); J
    Decomposition of the Jacobian up to isogeny:
      newform    level  character  dimension  multiplicity  analytic rank
      11.2.a.a      11  trivial            1             2              0
      121.2.a.a    121  trivial            1             1              0
      121.2.a.b    121  trivial            1             1              1
      121.2.a.c    121  trivial            1             1              0
      121.2.a.d    121  trivial            1             1              0
    sage: J.dimension(), J.analytic_rank()
    (6, 1)

The factors give the newforms and the parts of the modular symbols::

    sage: A = J[2]; A
    Factor for the newform 121.2.a.b: dimension 1, multiplicity 1, analytic rank 1
    sage: A.newform()
    q - q^3 - 2*q^4 - 3*q^5 + O(q^6)
    sage: S = A.modular_symbols(); S.dimension(), S.is_cuspidal(), S.sign()
    (1, True, 1)

The Jacobian of the modular curve 18.54.2.d.1 of genus two is the abelian surface of a
newform with a character of order three::

    sage: G = GammaG(18, [[5, 10, 14, 11], [17, 7, 2, 17]])
    sage: G.jacobian_decomposition()
    Decomposition of the Jacobian up to isogeny:
      newform    level  character              dimension  multiplicity  analytic rank
      162.2.c.a    162  order 3, conductor 9           2             1              0

The labels of the LMFDB need all newforms of the same level and character, which takes
time for large levels. They can be left out::

    sage: G.jacobian_decomposition(labels=False)
    Decomposition of the Jacobian up to isogeny:
      level  character              dimension  multiplicity  analytic rank
        162  order 3, conductor 9           2             1              0
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.rings.integer_ring import ZZ
from sage.structure.sage_object import SageObject


class JacobianDecomposition(SageObject):
    r"""
    The decomposition of the Jacobian of a modular curve `X_G` up to isogeny.

    This class should not be used directly, use
    :meth:`~modsym_gl2.group.GammaG_class.jacobian_decomposition`. It is a sequence of
    :class:`JacobianFactor`, one for each Galois orbit of newforms, in the order of
    their labels in the LMFDB.

    INPUT:

    - ``group`` -- group `\Gamma_G`, where the determinants of `G` are all units

    - ``labels`` -- boolean (default: ``True``); whether to compute the labels of the
      newforms in the LMFDB

    - ``proof`` -- boolean (default: ``True``); see
      :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: J = Gamma_ns_plus(13).jacobian_decomposition(); J
        Decomposition of the Jacobian up to isogeny:
          newform    level  character  dimension  multiplicity  analytic rank
          169.2.a.b    169  trivial            3             1              1
        sage: len(J), list(J)
        (1, [Factor for the newform 169.2.a.b: dimension 3, multiplicity 1, analytic rank 1])

    TESTS::

        sage: from modsym_gl2.jacobian_decomposition import JacobianDecomposition
        sage: JacobianDecomposition(GammaG(Gamma0(10)))
        Decomposition of the Jacobian up to isogeny: the Jacobian is zero
    """
    def __init__(self, group, labels=True, proof=True):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: J = GammaG(Gamma0(23)).jacobian_decomposition(labels=False)
            sage: J.group()
            Congruence Subgroup Gamma0(23)
        """
        self._group = group
        self._labels = labels
        factors = [JacobianFactor(A, labels, proof) for A in group._cuspidal_symbols().decomposition()]
        self._factors = sorted(factors, key=JacobianFactor._sort_key)

    def __iter__(self):
        r"""
        Return an iterator over the factors.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: [A.level() for A in GammaG(Gamma0(33)).jacobian_decomposition()]
            [11, 33]
        """
        return iter(self._factors)

    def __len__(self):
        r"""
        Return the number of factors.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: len(GammaG(Gamma0(33)).jacobian_decomposition())
            2
        """
        return len(self._factors)

    def __getitem__(self, i):
        r"""
        Return the factor number ``i``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(33)).jacobian_decomposition()[0]
            Factor for the newform 11.2.a.a: dimension 1, multiplicity 2, analytic rank 0
        """
        return self._factors[i]

    def group(self):
        r"""
        Return the group `\Gamma_G`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition().group()
            Congruence Subgroup Gamma_ns+(13)
        """
        return self._group

    def dimension(self):
        r"""
        Return the dimension of the Jacobian, that is, the genus of the modular curve.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition().dimension()
            3
        """
        return ZZ(sum(A.dimension() * A.multiplicity() for A in self))

    def analytic_rank(self):
        r"""
        Return the analytic rank of the Jacobian.

        This is the sum of `m_f [K_f : \QQ] r_f` over the factors `A_f^{m_f}`, where
        `r_f` is the analytic rank of the newform `f`. It is the analytic rank of the
        Jacobian if all conjugates of each newform have the same analytic rank, which
        is known if all `r_f` are at most one.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition().analytic_rank()
            3
        """
        return ZZ(sum(A.dimension() * A.multiplicity() * A.analytic_rank() for A in self))

    def _repr_(self):
        r"""
        Return a table of the factors.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(33)).jacobian_decomposition()
            Decomposition of the Jacobian up to isogeny:
              newform   level  character  dimension  multiplicity  analytic rank
              11.2.a.a     11  trivial            1             2              0
              33.2.a.a     33  trivial            1             1              0
        """
        title = "Decomposition of the Jacobian up to isogeny:"
        if not self._factors:
            return title + " the Jacobian is zero"
        header = ['level', 'character', 'dimension', 'multiplicity', 'analytic rank']
        rows = [[str(A.level()), A._character_name(), str(A.dimension()), str(A.multiplicity()),
                 str(A.analytic_rank())] for A in self]
        # the columns with text are aligned on the left, and the numbers on the right
        left = [False, True, False, False, False]
        if self._labels:
            header = ['newform'] + header
            rows = [[A.lmfdb_label()] + row for A, row in zip(self, rows)]
            left = [True] + left
        widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]

        def line(row):
            cells = [s.ljust(w) if is_left else s.rjust(w) for s, w, is_left in zip(row, widths, left)]
            return ("  " + "  ".join(cells)).rstrip()

        return "\n".join([title, line(header)] + [line(row) for row in rows])


class JacobianFactor(SageObject):
    r"""
    A factor `A_f^m` of the decomposition of the Jacobian of a modular curve up to
    isogeny.

    Here `f` is a newform of weight `2`, `A_f` is its abelian variety, and `m` is the
    multiplicity. This class should not be used directly, see
    :meth:`~modsym_gl2.group.GammaG_class.jacobian_decomposition`.

    INPUT:

    - ``part`` -- simple part of the cuspidal modular symbols of weight `2` and sign
      `1` for a group `\Gamma_G`

    - ``labels`` -- boolean (default: ``True``); whether to show the label of the
      newform in the LMFDB

    - ``proof`` -- boolean (default: ``True``); see
      :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.jacobian_decomposition import JacobianFactor
        sage: A = Gamma_ns_plus(13)._cuspidal_symbols()
        sage: JacobianFactor(A)
        Factor for the newform 169.2.a.b: dimension 3, multiplicity 1, analytic rank 1
        sage: JacobianFactor(A, labels=False)
        Factor for a newform of level 169 with trivial character: dimension 3, multiplicity 1, analytic rank 1
    """
    def __init__(self, part, labels=True, proof=True):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobian_decomposition import JacobianFactor
            sage: A = JacobianFactor(Gamma_ns_plus(13)._cuspidal_symbols())
            sage: loads(dumps(A)).newform() == A.newform()
            True
        """
        self._part = part
        self._labels = labels
        self._newform = part.newform(proof=proof)

    def modular_symbols(self):
        r"""
        Return the part of the cuspidal modular symbols of sign `1` that belongs to this
        factor.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: A = GammaG(Gamma0(33)).jacobian_decomposition()[0]
            sage: A.modular_symbols().dimension()
            2
        """
        return self._part

    def newform(self):
        r"""
        Return the newform `f` of this factor `A_f^m`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(33)).jacobian_decomposition()[0].newform()
            q - 2*q^2 - q^3 + 2*q^4 + q^5 + O(q^6)
        """
        return self._newform

    def level(self):
        r"""
        Return the level of the newform.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition()[0].level()
            169
        """
        return self._newform.level()

    def character(self):
        r"""
        Return the character of the newform.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(18, [[5, 10, 14, 11], [17, 7, 2, 17]])
            sage: chi = G.jacobian_decomposition()[0].character()
            sage: chi.order(), chi.conductor()
            (3, 9)
        """
        return self._newform.character()

    def dimension(self):
        r"""
        Return the dimension of the abelian variety `A_f`.

        This is the degree of the field of Fourier coefficients of the newform `f`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition()[0].dimension()
            3
        """
        return self._part.eigensystem().degree()

    def multiplicity(self):
        r"""
        Return the multiplicity `m` of this factor `A_f^m`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(33)).jacobian_decomposition()[0].multiplicity()
            2
        """
        return self._part.eigensystem().multiplicity()

    def analytic_rank(self):
        r"""
        Return the analytic rank of the newform.

        This is the order of vanishing of `L(f, s)` at `s = 1`, for the first
        embedding of the field of coefficients, see
        :meth:`~modsym_gl2.newform.Newform_gammaG.analytic_rank`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition()[0].analytic_rank()
            1
        """
        return self._newform.analytic_rank()

    def lmfdb_label(self):
        r"""
        Return the label of the Galois orbit of the newform in the LMFDB.

        See :func:`~modsym_gl2.newform.lmfdb_label`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).jacobian_decomposition()[0].lmfdb_label()
            '169.2.a.b'
        """
        return self._newform.lmfdb_label()

    def _character_name(self):
        r"""
        Return a short description of the character.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(18, [[5, 10, 14, 11], [17, 7, 2, 17]])
            sage: G.jacobian_decomposition()[0]._character_name()
            'order 3, conductor 9'
        """
        chi = self.character()
        if chi.is_trivial():
            return 'trivial'
        return f"order {chi.order()}, conductor {chi.conductor()}"

    def _sort_key(self):
        r"""
        Return the key for the order of the factors.

        This is the order of the labels in the LMFDB, if they are shown, and otherwise
        the order of the levels, the characters and the dimensions.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: A = GammaG(Gamma0(33)).jacobian_decomposition()[1]
            sage: A._sort_key()
            (33, 2, 1, 1)
        """
        if self._labels:
            N, k, c, x = self.lmfdb_label().split('.')
            return int(N), int(k), _position(c), _position(x)
        chi = self.character()
        return self.level(), chi.order(), chi.conductor(), self.dimension()

    def _repr_(self):
        r"""
        Return a description of this factor.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(18, [[5, 10, 14, 11], [17, 7, 2, 17]])
            sage: G.jacobian_decomposition(labels=False)[0]
            Factor for a newform of level 162 with a character of order 3 and conductor 9:
            dimension 2, multiplicity 1, analytic rank 0
        """
        if self._labels:
            name = f"the newform {self.lmfdb_label()}"
        else:
            chi = self.character()
            character = ("trivial character" if chi.is_trivial()
                         else f"a character of order {chi.order()} and conductor {chi.conductor()}")
            name = f"a newform of level {self.level()} with {character}"
        return (f"Factor for {name}: dimension {self.dimension()}, multiplicity {self.multiplicity()}, "
                f"analytic rank {self.analytic_rank()}")


def _position(letters):
    r"""
    Return the position that is given by letters in the labels of the LMFDB.

    This is the inverse of :func:`~modsym_gl2.newform._letters`.

    EXAMPLES::

        sage: from modsym_gl2.jacobian_decomposition import _position
        sage: [_position(s) for s in ('a', 'z', 'ba', 'baa')]
        [1, 26, 27, 677]
    """
    n = 0
    for letter in letters:
        n = 26 * n + ord(letter) - ord('a')
    return n + 1
