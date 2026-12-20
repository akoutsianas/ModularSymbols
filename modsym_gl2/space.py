r"""
Methods common to all spaces of modular symbols for `\Gamma_G`

This file contains the methods that are common to the ambient spaces in
:mod:`modsym_gl2.ambient` and to their subspaces in :mod:`modsym_gl2.subspace`.
Most of them replace methods of Sage that use Hecke operators `T_p` for all
prime numbers `p`. For a general group `G`, only the operators `T_n` with `n`
prime to the level and in `\det(G)` commute with each other and can be
diagonalized. The algebra that they generate is called the *Hecke algebra* in
this file.

EXAMPLES::

    sage: from modsym_gl2.all import *
    sage: M = ModularSymbols(Gamma_ns_plus(17), 2, sign=1)
    sage: D = M.cuspidal_submodule().decomposition(); D
    [Modular Symbols subspace of dimension 1 of Modular Symbols space of dimension 13 for Congruence Subgroup Gamma_ns+(17) of weight 2 with sign 1 over Rational Field,
     Modular Symbols subspace of dimension 2 of Modular Symbols space of dimension 13 for Congruence Subgroup Gamma_ns+(17) of weight 2 with sign 1 over Rational Field,
     Modular Symbols subspace of dimension 3 of Modular Symbols space of dimension 13 for Congruence Subgroup Gamma_ns+(17) of weight 2 with sign 1 over Rational Field]
    sage: D[0].system_of_eigenvalues(12)
    [1, -1, 0, -1, 2, 0, -4, 3, -3, -2, 0, 0]
    sage: D[1].eigenvalue(3)
    -alpha - 1
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from itertools import islice

from sage.categories.objects import Objects
from sage.misc.cachefunc import cached_method
from sage.misc.verbose import verbose
from sage.modular.hecke.hecke_operator import HeckeOperator
from sage.modular.modsym.space import ModularSymbolsSpace
from sage.modules.free_module import EchelonMatrixKey
from sage.modules.free_module_element import vector
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.structure.factorization import Factorization
from sage.structure.richcmp import op_EQ, op_NE, rich_to_bool, richcmp, richcmp_method, richcmp_not_equal
from sage.structure.sequence import Sequence

from .eigensystem import HeckeEigensystem
from .verbose import plural, quiet

# the names of the parts of a space, which are used in messages
_PART_NAMES = {'cuspidal': 'cuspidal ', 'eisenstein': 'Eisenstein ', 'all': ''}


def _operator_name(operator):
    r"""
    Return the name of a Hecke operator or a diamond operator, as used in messages.

    EXAMPLES::

        sage: from modsym_gl2.space import _operator_name
        sage: _operator_name(('T', 3)), _operator_name(('<>', 2))
        ('T_3', '<2>')
    """
    name, n = operator
    return f"T_{n}" if name == 'T' else f"<{n}>"


@quiet
def _primary_parts(A, V, **kwds):
    r"""
    Decompose a vector space under the action of a matrix.

    INPUT:

    - ``A`` -- square matrix over a field

    - ``V`` -- vector space that is stable under ``A``

    - ``kwds`` -- options for the method ``decomposition`` of matrices

    OUTPUT: a list of pairs `(W, f)`, such that `V` is the direct sum of the
    subspaces `W`, and the characteristic polynomial of `A` on `W` is a power
    of the irreducible polynomial `f`. The polynomials `f` are distinct.

    EXAMPLES::

        sage: from modsym_gl2.space import _primary_parts
        sage: A = diagonal_matrix(QQ, [1, 2, 2])
        sage: _primary_parts(A, QQ^3)
        [(Vector space of degree 3 and dimension 1 over Rational Field
          Basis matrix:
          [1 0 0],
          x - 1),
         (Vector space of degree 3 and dimension 2 over Rational Field
          Basis matrix:
          [0 1 0]
          [0 0 1],
          x - 2)]
    """
    result = []
    for W, irreducible in A.decomposition_of_subspace(V, check_restrict=False, **kwds):
        f = A.restrict(W, check=False).charpoly()
        if not irreducible:
            f = f.factor()[0][0]
        result.append((W, f))
    return result


class HeckeOperator_gammaG(HeckeOperator):
    r"""
    The Hecke operator `T_n` on a space of modular symbols for a group
    `\Gamma_G`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: T = ModularSymbols(Gamma_ns_plus(11), 2).T(2); T
        Hecke operator T_2 on Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(11) of weight 2 with sign 0 over Rational Field
    """

    def _mul_(self, other):
        r"""
        Return the product of two Hecke operators.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(SL2Z), 12)
            sage: M.T(2) * M.T(3)
            Hecke operator T_6 on Modular Symbols space of dimension 3 for Congruence Subgroup Gamma_G(1) with G generated by [] of weight 12 with sign 0 over Rational Field
            sage: (M.T(2) * M.T(2)).matrix() == M.hecke_matrix(2)^2
            True
        """
        if isinstance(other, HeckeOperator) and ZZ(self.index()).gcd(other.index()) == 1:
            return HeckeOperator_gammaG(self.parent(), self.index() * other.index())
        return self.matrix_form() * other


@richcmp_method
class ModularSymbolsSpace_gammaG(ModularSymbolsSpace):
    r"""
    A space of modular symbols for a group `\Gamma_G`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.space import ModularSymbolsSpace_gammaG
        sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
        sage: isinstance(M, ModularSymbolsSpace_gammaG)
        True
        sage: isinstance(M.cuspidal_submodule(), ModularSymbolsSpace_gammaG)
        True
    """

    def __richcmp__(self, other, op):
        r"""
        Compare two spaces of modular symbols.

        The subspaces of the same space are ordered by dimension, by the traces
        of Hecke operators, and by their bases.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: S = M.cuspidal_submodule()
            sage: E = M.eisenstein_submodule()
            sage: S < E < M
            True
            sage: S == E.complement(), S == E, S == M, S != E
            (True, False, False, True)

        The space also depends on the group `G`, not only on `\Gamma_G`::

            sage: M == ModularSymbols(Gamma_ns_plus(11), 4)
            False
            sage: M == ModularSymbols(Gamma_ns_plus(11), 2, sign=1)
            False
            sage: ModularSymbols(GammaG(Gamma0(11))) == ModularSymbols(Gamma0(11))
            False
            sage: ModularSymbols(Gamma0(11)) == ModularSymbols(GammaG(Gamma0(11)))
            False
        """
        if self is other:
            return rich_to_bool(op, 0)
        if not isinstance(other, ModularSymbolsSpace_gammaG):
            if op == op_EQ:
                return False
            if op == op_NE:
                return True
            return NotImplemented
        A, B = self.ambient(), other.ambient()
        if A is not B:
            lx = (A.weight(), A.sign(), A.group(), A.base_ring())
            rx = (B.weight(), B.sign(), B.group(), B.base_ring())
            if lx != rx:
                return richcmp_not_equal(lx, rx, op)
        lx, rx = self.dimension(), other.dimension()
        if lx != rx:
            return richcmp_not_equal(lx, rx, op)
        V, W = self.free_module(), other.free_module()
        if V == W:
            return rich_to_bool(op, 0)
        if op == op_EQ:
            return False
        if op == op_NE:
            return True
        for n in islice(A.group()._hecke_indices(self.hecke_bound()), 10):
            lx, rx = self.hecke_matrix(n).trace(), other.hecke_matrix(n).trace()
            if lx != rx:
                return richcmp_not_equal(lx, rx, op)
        return richcmp(EchelonMatrixKey(V), EchelonMatrixKey(W), op)

    ###########################################################################
    # the Hecke algebra
    ###########################################################################

    def hecke_bound(self):
        r"""
        Return an integer `B` such that the Hecke operators `T_n` with `n \le
        B` generate the Hecke algebra, together with the diamond operators.

        See :meth:`modsym_gl2.group.GammaG_class.hecke_bound`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(13), 2).hecke_bound()
            30
        """
        return self.group().hecke_bound(self.weight())

    def _hecke_operator_class(self):
        r"""
        Return the class of the Hecke operators on this space.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M.T(2).apply_sparse(M.1) == M.T(2)(M.1)
            True
        """
        return HeckeOperator_gammaG

    def _hecke_operators(self, part='all', bound=None):
        r"""
        Return Hecke operators that generate the Hecke algebra.

        INPUT:

        - ``part`` -- ``'all'``, ``'cuspidal'`` or ``'eisenstein'``; if it is
          ``'eisenstein'``, then the operators generate the Hecke algebra of
          the Eisenstein subspace

        - ``bound`` -- integer; only use the operators `T_n` with `n` up to
          this bound (default: :meth:`hecke_bound`)

        OUTPUT: a list of pairs, ``('T', n)`` for the Hecke operator `T_n`, or
        ``('<>', d)`` for the diamond operator `\langle d \rangle`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: ModularSymbols(Gamma_ns_plus(7), 2)._hecke_operators()
            [('T', 2), ('T', 3), ('T', 5)]
            sage: ModularSymbols(Gamma_ns_plus(7), 2)._hecke_operators('eisenstein')
            [('T', 3)]
            sage: ModularSymbols(GammaG(Gamma1(7)), 2)._hecke_operators(bound=4)
            [('<>', 2), ('T', 2), ('T', 3)]
        """
        G = self.group()
        if part == 'eisenstein' and bound is None and G.has_surjective_determinant():
            return [('T', p) for p in G._eisenstein_indices()]
        if bound is None:
            bound = self.hecke_bound()
        return ([('<>', d) for d in G._diamond_indices()]
                + [('T', n) for n in G._hecke_indices(bound)])

    ###########################################################################
    # decomposition
    ###########################################################################

    def decomposition(self, bound=None, anemic=True, height_guess=1,
                      sort_by_basis=False, proof=None):
        r"""
        Return the decomposition of this space into isotypic subspaces.

        Two eigenvectors of the Hecke algebra over an algebraic closure belong
        to the same subspace if and only if their systems of eigenvalues are
        conjugate over the base field.

        INPUT:

        - ``bound`` -- integer; only the Hecke operators `T_n` with `n` up to
          this bound are used. By default, a bound is used that is known to be
          sufficient in characteristic zero, see :meth:`hecke_bound`.

        - ``anemic`` -- must be ``True``; only the operators `T_n` with `n`
          prime to the level are used

        - ``height_guess`` -- integer; an option for the linear algebra over
          the rational numbers

        - ``sort_by_basis`` -- boolean (default: ``False``); whether to sort
          the subspaces only by their bases

        - ``proof`` -- boolean or ``None``; an option for the linear algebra
          over the rational numbers

        OUTPUT: a list of subspaces

        ALGORITHM:

        First the space is decomposed under the first few Hecke operators. A
        subspace is known to be isotypic if the characteristic polynomial of
        one of these operators is irreducible, or if it is a cuspidal subspace
        of a space of sign `0` and the polynomial is the square of an
        irreducible polynomial.

        If there are subspaces where this is not the case, let `\theta` be a
        Hecke operator whose minimal polynomial on the subspace is irreducible.
        All other Hecke operators up to the bound have to be polynomials in
        `\theta`. This can be tested with a few rows of their matrices, see
        :mod:`modsym_gl2.eigensystem`. If it is false for one of them, then
        `\theta` is replaced by a linear combination of the two operators.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(17), 2)
            sage: [A.dimension() for A in M.decomposition()]
            [1, 2, 2, 4, 4, 6]

        There are different groups `G` such that `\Gamma_G` is the group
        `\pm\Gamma(7)`. The decomposition depends on `G`::

            sage: G = GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])
            sage: H = GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]])
            sage: for X in (G, H):
            ....:     S = ModularSymbols(X).cuspidal_submodule()
            ....:     print([(A.dimension(), A.hecke_polynomial(2).factor()) for A in S.decomposition()])
            [(2, (x - 1)^2), (4, (x^2 + x + 1)^2)]
            [(6, (x - 1)^6)]

        TESTS::

            sage: M.decomposition(anemic=False)
            Traceback (most recent call last):
            ...
            NotImplementedError: only the Hecke operators T_n with n prime to the level can be used
            sage: ModularSymbols(Gamma_ns_plus(3), 2).decomposition()
            []
        """
        if not anemic:
            raise NotImplementedError("only the Hecke operators T_n with n prime to the level can be used")
        try:
            return self._decompositions[bound]
        except AttributeError:
            self._decompositions = {}
        except KeyError:
            pass
        options = {'height_guess': height_guess, 'proof': proof}
        D = []
        if self.rank() == 0:
            pass
        elif hasattr(self, '_eigensystem'):
            D = [self]
        elif self.base_ring().characteristic():
            D = self._isotypic_subspaces('all', bound, **options)
        elif self.is_cuspidal():
            if self.is_ambient():
                D = list(self.cuspidal_submodule().decomposition(bound, **options))
            else:
                D = self._isotypic_subspaces('cuspidal', bound, **options)
        elif self.cuspidal_submodule().rank() == 0:
            if self.is_ambient():
                D = list(self.eisenstein_submodule().decomposition(bound, **options))
            else:
                D = self._isotypic_subspaces('eisenstein', bound, **options)
        else:
            D = (list(self.cuspidal_submodule().decomposition(bound, **options))
                 + list(self.eisenstein_submodule().decomposition(bound, **options)))
        D = Sequence(D, universe=Objects(), check=False, cr=True)
        D.sort(key=(lambda A: EchelonMatrixKey(A.free_module())) if sort_by_basis else None)
        for i, A in enumerate(D):
            A._set_factor_number(i)
        D.set_immutable()
        self._decompositions[bound] = D
        return D

    def _isotypic_subspaces(self, part, bound=None, **options):
        r"""
        Return the isotypic subspaces of this space.

        See :meth:`decomposition`.

        INPUT:

        - ``part`` -- ``'cuspidal'`` or ``'eisenstein'``, if this space is
          contained in this part of the ambient space; ``'all'`` in positive
          characteristic

        - ``bound``, ``options`` -- see :meth:`decomposition`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(17), 2)
            sage: [A.dimension() for A in M.cuspidal_submodule()._isotypic_subspaces('cuspidal')]
            [2, 4, 6]

        Subspaces of isotypic subspaces::

            sage: S = M.plus_submodule().cuspidal_submodule()
            sage: [A.dimension() for A in S._isotypic_subspaces('cuspidal')]
            [1, 2, 3]
        """
        M = self.ambient()
        F = M.base_ring()
        if F is QQ:
            options['algorithm'] = 'multimodular'
        else:
            options = {'is_diagonalizable': F.characteristic() == 0}
        if part == 'cuspidal':
            ambient_part = M.cuspidal_submodule()
        elif part == 'eisenstein':
            ambient_part = M.eisenstein_submodule()
        else:
            ambient_part = M
        tm = verbose(f"decomposing a space of {_PART_NAMES[part]}modular symbols of dimension {self.rank()}")
        cuts = self._hecke_cuts(ambient_part)
        if cuts is None:
            # isotypic subspaces of the ambient space are not necessarily
            # contained in this space
            pieces = [(self.free_module().intersection(A.free_module()), A._eigensystem)
                      for A in ambient_part.decomposition(bound)]
        else:
            pieces = self._isotypic_pieces(part, cuts, bound, **options)
        result = []
        for W, E in pieces:
            if W.rank() == self.rank():
                A = self
            elif W.rank():
                A = M.submodule(W, check=False)
                if part != 'all':
                    A._set_is_cuspidal(part == 'cuspidal')
                A._set_sign(self.sign())
            else:
                continue
            A._eigensystem = E
            result.append(A)
        verbose(f"found {plural(len(result), 'isotypic subspace')}, of dimensions {[A.rank() for A in result]}", tm)
        return result

    def _hecke_cuts(self, other):
        r"""
        Describe this space as the kernel of a Hecke operator on ``other``, if
        possible.

        INPUT:

        - ``other`` -- space of modular symbols that contains this space

        OUTPUT: a list of pairs `(\theta, f)`, see
        :class:`~modsym_gl2.eigensystem.HeckeEigensystem`, such that this space
        is the subspace of ``other`` where all operators `f(\theta)` are zero;
        or ``None`` if there is no easy way to find them

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: S._hecke_cuts(S)
            []
            sage: (S.T(2) + 1).kernel()._hecke_cuts(S)
            [(((1, ('T', 2)),), x + 1)]
            sage: S.plus_submodule()._hecke_cuts(S) is None
            True
        """
        if self.rank() == other.rank():
            return []
        M = self.ambient()
        for operator in M._hecke_operators()[:5]:
            A = M._hecke_operator_matrix(operator)
            f = A.restrict(self.free_module(), check=False).charpoly()
            g = A.restrict(other.free_module(), check=False).charpoly() // f
            if f.gcd(g).degree() == 0:
                if not M.base_ring().characteristic():
                    f //= f.gcd(f.derivative())
                return [(((1, operator),), f)]
        return None

    def _isotypic_pieces(self, part, cuts, bound=None, **options):
        r"""
        Decompose the underlying vector space of this space.

        This implements the algorithm described in :meth:`decomposition`.

        INPUT:

        - ``part`` -- see :meth:`_isotypic_subspaces`

        - ``cuts`` -- the output of :meth:`_hecke_cuts`

        - ``bound`` -- see :meth:`decomposition`

        - ``options`` -- options for the decomposition of matrices

        OUTPUT: a list of pairs of vector spaces and systems of Hecke
        eigenvalues

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
            sage: S._isotypic_pieces('cuspidal', [])
            [(Vector space of degree 6 and dimension 2 over Rational Field
              Basis matrix:
              [ 0  1  0 -1  0  0]
              [ 0  0  0  0  1  0],
              System of Hecke eigenvalues of degree 1 in Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(11) of weight 2 with sign 0 over Rational Field)]

        TESTS:

        An example where the subspaces have to be decomposed with linear
        combinations of Hecke operators. There are Eisenstein series for pairs
        of cubic characters modulo `7` and `9`::

            sage: H = GammaH(63, [8, 55, 62])
            sage: E = ModularSymbols(GammaG(H), 2, sign=1).eisenstein_submodule()
            sage: D = E.decomposition()
            sage: [(A.dimension(), A.eigensystem().degree()) for A in D]
            [(2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (4, 2), (4, 2), (5, 1), (6, 2), (6, 2)]
            sage: sum(len(A.eigensystem().generator()) > 1 for A in D)
            4
            sage: for A in D:
            ....:     for p in (2, 5, 11, 13, 17):
            ....:         f = A.eigenvalue(p).minpoly()
            ....:         assert A.hecke_polynomial(p) == f^(A.dimension() // f.degree())
        """
        M = self.ambient()
        F = M.base_ring()
        operators = M._hecke_operators(part, bound)
        # cuspidal systems occur in the plus and in the minus subspace
        has_star = (part == 'cuspidal' and M.sign() == 0
                    and M.group().has_determinant(-1))

        def is_isotypic(W, f):
            d, e = W.rank(), f.degree()
            return d == e or (has_star and d == 2*e)

        # Find a decomposition of the vector space with the first operators.
        # For each subspace W we have
        # - cuts, such that W is the kernel of all operators f(theta) in cuts
        # - theta, f, such that f(theta) = 0 on W and f is irreducible.
        pieces = [(self.free_module(), tuple(cuts), (), PolynomialRing(F, 'x').gen())]
        for operator in operators[:10]:
            if all(is_isotypic(W, f) for W, _, _, f in pieces):
                break
            verbose(f"decomposing with {_operator_name(operator)}", level=2)
            theta1 = ((F.one(), operator),)
            A = M._hecke_operator_matrix(operator)
            new = []
            for W, cuts, theta, f in pieces:
                if is_isotypic(W, f):
                    new.append((W, cuts, theta, f))
                    continue
                parts = _primary_parts(A, W, **options)
                for W1, f1 in parts:
                    cuts1 = cuts if len(parts) == 1 else cuts + ((theta1, f1),)
                    if f1.degree() > f.degree():
                        new.append((W1, cuts1, theta1, f1))
                    else:
                        new.append((W1, cuts1, theta, f))
            pieces = new

        # For the other subspaces W, test whether all operators are in F[theta].
        done, todo = [], []
        for W, cuts, theta, f in pieces:
            E = HeckeEigensystem(M, part, cuts, theta, f, W.rank() // f.degree())
            if is_isotypic(W, f) or F.characteristic():
                done.append((W, E))
            else:
                todo.append((W, E))
        for operator in operators:
            if not todo:
                break
            verbose(f"testing subspaces of dimensions {[W.rank() for W, _ in todo]} with "
                    f"{_operator_name(operator)}", level=2)
            # compute the rows of the matrix that are needed for all subspaces
            rows = sorted({j for _, E in todo for j in E._all_eigenvectors[1]})
            A = M._hecke_operator_rows(operator, rows)
            stack, todo = todo, []
            while stack:
                W, E = stack.pop()
                if is_isotypic(W, E.polynomial()):
                    done.append((W, E))
                    continue
                needed = E._all_eigenvectors[1]
                if set(needed) <= set(rows):
                    B = A.matrix_from_rows([rows.index(j) for j in needed])
                else:
                    B = M._hecke_operator_rows(operator, needed)
                if E._is_scalar(B):
                    todo.append((W, E))
                else:
                    # The operator has to be tested again for the new systems,
                    # because the new theta could generate a smaller field.
                    stack.extend(E._refinement(W, operator, **options))
        return done + todo

    ###########################################################################
    # isotypic and simple spaces
    ###########################################################################

    def is_isotypic(self):
        r"""
        Return whether this space has only one system of Hecke eigenvalues, up
        to conjugation.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: S.is_isotypic()
            False
            sage: S.decomposition()[0].is_isotypic()
            True
            sage: S.zero_submodule().is_isotypic()
            False
        """
        return len(self.decomposition()) == 1

    def is_splittable_anemic(self):
        r"""
        Return whether this space has more than one system of Hecke
        eigenvalues, up to conjugation.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: S.is_splittable_anemic()
            True
        """
        return len(self.decomposition()) > 1

    def eigensystem(self):
        r"""
        Return the system of Hecke eigenvalues of this space.

        The space must be isotypic, for example one of the subspaces in the
        decomposition of a space.

        OUTPUT: a :class:`~modsym_gl2.eigensystem.HeckeEigensystem`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: S.decomposition()[2].eigensystem()
            System of Hecke eigenvalues of degree 3 in Modular Symbols space of dimension 19 for Congruence Subgroup Gamma_ns+(17) of weight 2 with sign 0 over Rational Field
            sage: S.eigensystem()
            Traceback (most recent call last):
            ...
            ArithmeticError: the space is not isotypic; use the subspaces in its decomposition
        """
        if not hasattr(self, '_eigensystem'):
            if not self.is_isotypic():
                raise ArithmeticError("the space is not isotypic; use the subspaces in its decomposition")
            self._eigensystem = self.decomposition()[0]._eigensystem
        if self.base_ring().characteristic() and self.rank() > self._eigensystem.degree():
            raise NotImplementedError("in positive characteristic, eigenvalues are only "
                                      "implemented for simple spaces")
        return self._eigensystem

    def isotypic_multiplicity(self):
        r"""
        Return the number of simple summands of this space, which must be
        isotypic.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: A = S.decomposition()[2]
            sage: A.dimension(), A.isotypic_multiplicity()
            (6, 2)
            sage: A.plus_submodule().isotypic_multiplicity()
            1
        """
        return self.rank() // self.eigensystem().degree()

    def is_simple(self):
        r"""
        Return whether this space is simple as a module over the Hecke algebra.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: S.is_simple()
            False
            sage: A = S.decomposition()[2]
            sage: A.is_simple(), A.plus_submodule().is_simple()
            (False, True)
        """
        try:
            return self._is_simple
        except AttributeError:
            pass
        if self.rank() == 0:
            self._is_simple = True
        elif not self.is_isotypic():
            self._is_simple = False
        else:
            self._is_simple = self.rank() == self.decomposition()[0]._eigensystem.degree()
        return self._is_simple

    def _simple_submodule(self):
        r"""
        Return a simple subspace of this space, which must be isotypic.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: A = S.decomposition()[2]._simple_submodule()
            sage: A.dimension(), A.is_simple()
            (3, True)
            sage: A.hecke_matrix(3).charpoly()
            x^3 + 3*x^2 - 3
        """
        E = self.eigensystem()
        if self.rank() == E.degree():
            return self
        M = self.ambient()
        theta = M._hecke_combination(E._theta)
        rows = [self.free_module().basis()[0]]
        while len(rows) < E.degree():
            rows.append(rows[-1] * theta)
        A = M.submodule(M.free_module().span(rows), check=False)
        A._eigensystem = E
        A._is_simple = True
        A._set_sign(self.sign())
        return A

    def factorization(self):
        r"""
        Return the simple summands of this space, with their multiplicities.

        OUTPUT: a factorization, consisting of pairs `(A, m)`, such that this
        space is isomorphic to the direct sum of the spaces `A^m` as a module
        over the Hecke algebra

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2)
            sage: for A, m in M.factorization():
            ....:     print((A.dimension(), m, A.is_cuspidal(), A.sign()))
            (1, 1, False, 0)
            (2, 1, False, 0)
            (2, 1, False, 0)
            (3, 1, True, -1)
            (3, 1, True, 1)

        TESTS::

            sage: M.factor() is M.factorization()
            True
        """
        try:
            return self._factorization
        except AttributeError:
            pass
        M = self.ambient()
        factors = []
        for A in self.decomposition():
            parts = [A]
            if (M.sign() == 0 and A.sign() == 0 and A.is_cuspidal()
                    and M.group().has_determinant(-1) and self.base_ring().characteristic() != 2):
                plus, minus = A.plus_submodule(compute_dual=False), A.minus_submodule(compute_dual=False)
                if plus.rank() + minus.rank() == A.rank():
                    parts = [minus, plus]
            for B in parts:
                if B.rank():
                    B._eigensystem = A._eigensystem
                    factors.append((B._simple_submodule(), B.isotypic_multiplicity()))
        self._factorization = Factorization(factors, cr=True, sort=False, simplify=False)
        return self._factorization

    factor = factorization

    def multiplicity(self, S, check_simple=True):
        r"""
        Return how often the simple space ``S`` occurs in this space.

        INPUT:

        - ``S`` -- simple subspace of the same ambient space

        - ``check_simple`` -- boolean (default: ``True``); whether to check
          that ``S`` is simple

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma(4)), 2)
            sage: A = M.eisenstein_submodule().factorization()[1][0]
            sage: M.multiplicity(A), M.cuspidal_submodule().multiplicity(A)
            (4, 0)
        """
        M = self.ambient()
        if S.ambient() != M:
            raise NotImplementedError("the spaces must have the same ambient space")
        if check_simple and not S.is_simple():
            raise ArithmeticError("S must be simple")
        for A in self.decomposition():
            if A._eigensystem is S.eigensystem():
                return A.rank() // S.rank()
        return ZZ.zero()

    ###########################################################################
    # eigenvalues
    ###########################################################################

    def hecke_eigenvalue_field(self, names='alpha'):
        r"""
        Return the field that is generated by the Hecke eigenvalues of this
        space, which must be isotypic.

        INPUT:

        - ``names`` -- string; the name of the generator of the field

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule()
            sage: S.hecke_eigenvalue_field('a')
            Number Field in a with defining polynomial x^3 + 2*x^2 - x - 1
        """
        return self.eigensystem().field(names)

    def eigenvalue(self, n, name='alpha'):
        r"""
        Return the eigenvalue of the Hecke operator `T_n` on this space, which
        must be isotypic.

        INPUT:

        - ``n`` -- positive integer that is prime to the level and in `\det(G)`

        - ``name`` -- string; the name of the generator of the field of
          eigenvalues

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule()
            sage: [S.eigenvalue(p, 'a') for p in (2, 3, 5, 7, 11)]
            [a, -a^2 - 2*a, a^2 + 2*a - 2, a^2 - 3, -a^2 - 2*a - 2]
            sage: S.eigenvalue(13)
            Traceback (most recent call last):
            ...
            ValueError: the Hecke operator T_13 is not defined, because 13 is not prime to the level 13; see the method double_coset_operator

        This does not need the matrix of `T_n`, so that `n` can be large::

            sage: S.eigenvalue(next_prime(10000))
            15*alpha^2 + 4*alpha - 146

        TESTS::

            sage: f = S.eigenvalue(101).minpoly()
            sage: S.hecke_polynomial(101) == f^2
            True
        """
        n = ZZ(n)
        if n <= 0:
            raise IndexError("n must be a positive integer")
        return self.eigensystem().eigenvalue(n, name)

    def system_of_eigenvalues(self, n, name='alpha'):
        r"""
        Return the eigenvalues of the Hecke operators `T_1, \dots, T_n` on
        this space, which must be isotypic.

        OUTPUT: a list; its entries are ``None`` for the Hecke operators that
        are not defined

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
            sage: S.system_of_eigenvalues(13)
            [1, 0, -1, -2, -3, 0, 0, 0, -2, 0, None, 2, 0]

        These are the coefficients of a newform of level `121`::

            sage: CuspForms(121).newforms('a')[1].q_expansion(14)
            q - q^3 - 2*q^4 - 3*q^5 - 2*q^9 + 2*q^12 + O(q^14)
        """
        M = self.ambient()
        N, G = M.level(), M.group()
        return [self.eigenvalue(m, name) if N.gcd(m) == 1 and G.has_determinant(m) else None
                for m in range(1, int(n) + 1)]

    def dual_eigenvector(self, names='alpha', lift=True, nz=None):
        r"""
        Return an eigenvector in the dual of the ambient space.

        This space must be isotypic. The vector `w` satisfies `w(T_n x) = a_n
        w(x)` for all elements `x` of the ambient space, where `a_n` are the
        eigenvalues of this space.

        INPUT:

        - ``names`` -- string; the name of the generator of the field of
          eigenvalues

        - ``lift`` -- boolean (default: ``True``); whether to return a vector
          in the dual of the ambient space, or the vector of its coordinates
          with respect to the basis of :meth:`dual_free_module`

        - ``nz`` -- integer; if it is given, then the eigenvector takes the
          value `1` on the basis element number ``nz`` of the ambient space

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2, sign=1)
            sage: S = M.cuspidal_submodule()
            sage: w = S.dual_eigenvector()
            sage: M.hecke_matrix(3) * w == S.eigenvalue(3) * w
            True
            sage: w * vector(M.1.list()) == w[1]
            True

        TESTS::

            sage: v = S.dual_eigenvector(lift=False)
            sage: v * S.dual_free_module().basis_matrix() == w
            True
            sage: A, v = S.compact_system_of_eigenvalues([2, 3, 5])
            sage: A * v == vector([S.eigenvalue(p) for p in (2, 3, 5)])
            True
        """
        E = self.eigensystem()
        Q, j, c = E._eigenvector
        if nz is not None:
            c = ~E._field_element(Q.row(nz))
        K = E.field(names)
        w = [E._field_element(x) * c for x in Q.rows()]
        if K is not E.field():
            w = [E._field_element(x.list(), names) for x in w]
        if not lift:
            w = [w[i] for i in self.dual_free_module().basis_matrix().pivots()]
        return vector(K, w)

    def _eigen_nonzero(self):
        r"""
        Return the number of an element of the basis of the ambient space
        where the eigenvector in :meth:`dual_eigenvector` is not zero.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.dual_eigenvector()[S._eigen_nonzero()]
            1
        """
        return self.eigensystem()._eigenvector[1]

    def q_eigenform_character(self, names='alpha'):
        r"""
        Return the Dirichlet character that gives the eigenvalues of the
        diamond operators on this space, which must be isotypic.

        All units must be in `\det(G)`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(GammaG(Gamma1(13)), 2).cuspidal_submodule()
            sage: S.q_eigenform_character('a')
            Dirichlet character modulo 13 of conductor 13 mapping 2 |--> a
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule()
            sage: S.q_eigenform_character()
            Dirichlet character modulo 13 of conductor 1 mapping 2 |--> 1
        """
        from sage.modular.dirichlet import DirichletGroup
        E = self.eigensystem()
        X = DirichletGroup(self.level(), E.field(names))
        return X([E.diamond_eigenvalue(d, names) for d in X.unit_gens()])

    @cached_method
    def newform(self, names='a', proof=True):
        r"""
        Return the newform that has the same Hecke eigenvalues as this space.

        This space must be cuspidal and isotypic, for example one of the
        subspaces in the decomposition of the cuspidal subspace, over the
        rational numbers. All units must be in `\det(G)`.

        INPUT:

        - ``names`` -- string; the name of the generator of the field of
          coefficients

        - ``proof`` -- boolean (default: ``True``); if it is ``False``, then
          only a few eigenvalues are compared

        OUTPUT: a newform, whose level is a divisor of `N^2`; its coefficients
        `a_n` for `n` prime to the level `N` of `G` are the eigenvalues of `T_n`
        on this space

        It has all methods of the newforms of Sage, and in addition the method
        :meth:`~modsym_gl2.newform.Newform_gammaG.analytic_rank`. See
        :mod:`modsym_gl2.newform` for the algorithm.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(17), 2).cuspidal_submodule()
            sage: for A in S.decomposition():
            ....:     f = A.newform()
            ....:     print(f.level(), f)
            289 q - q^2 - q^4 + 2*q^5 + O(q^6)
            289 q + a*q^2 + (-a - 1)*q^3 + (-a + 1)*q^4 + a*q^5 + O(q^6)
            289 q + a*q^2 + (-a^2 + 1)*q^3 + (a^2 - 2)*q^4 + (-a - 2)*q^5 + O(q^6)
            sage: [A.newform().analytic_rank() for A in S.decomposition()]
            [1, 1, 1]

        The newform can have a character::

            sage: G = GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])
            sage: S = ModularSymbols(G, 2).cuspidal_submodule()
            sage: [A.newform() for A in S.decomposition()]
            [q + q^2 - q^4 + O(q^6), q + zeta3*q^2 + (zeta3 + 1)*q^4 + O(q^6)]
            sage: [A.newform().character() for A in S.decomposition()]
            [Dirichlet character modulo 49 of conductor 1 mapping 3 |--> 1,
             Dirichlet character modulo 49 of conductor 7 mapping 3 |--> zeta3]

        TESTS::

            sage: ModularSymbols(Gamma_ns_plus(13), 2).eisenstein_submodule().decomposition()[0].newform()
            Traceback (most recent call last):
            ...
            ValueError: the space must be cuspidal
            sage: ModularSymbols(Gamma_ns_plus(11), 2, base_ring=GF(5)).cuspidal_submodule().newform()
            Traceback (most recent call last):
            ...
            NotImplementedError: newforms are only implemented over the rational numbers
            sage: G = GammaG(11, [[1, 1, 0, 1], [4, 0, 0, 1], [1, 0, 0, 4]])
            sage: ModularSymbols(G, 2).cuspidal_submodule().newform()
            Traceback (most recent call last):
            ...
            NotImplementedError: the newform is not unique, because det(G) does not contain all units
        """
        from .newform import newform_of_eigensystem
        if self.base_ring() is not QQ:
            raise NotImplementedError("newforms are only implemented over the rational numbers")
        if not self.is_cuspidal():
            raise ValueError("the space must be cuspidal")
        if not self.group().has_surjective_determinant():
            raise NotImplementedError("the newform is not unique, because det(G) does not contain all units")
        return newform_of_eigensystem(self.eigensystem(), names, proof)

    ###########################################################################
    # methods of Sage that are not correct for a general group
    ###########################################################################

    def _no_fourier_expansions(self, *args, **kwds):
        r"""
        Raise an error.

        The Fourier expansions of modular forms on `\Gamma_G` are not determined
        by the eigenvalues of the Hecke operators.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
            sage: S.q_eigenform(10)  # indirect doctest
            Traceback (most recent call last):
            ...
            NotImplementedError: modular symbols on Gamma_G do not determine Fourier expansions; use the method newform, or the function CuspForms
            sage: S.newform().q_expansion(10)
            q - q^3 - 2*q^4 - 3*q^5 - 2*q^9 + O(q^10)
        """
        raise NotImplementedError("modular symbols on Gamma_G do not determine Fourier expansions; "
                                  "use the method newform, or the function CuspForms")

    q_eigenform = _no_fourier_expansions
    q_expansion_basis = _no_fourier_expansions
    q_expansion_cuspforms = _no_fourier_expansions
    q_expansion_module = _no_fourier_expansions
    congruence_number = _no_fourier_expansions

    def _no_new_subspace(self, *args, **kwds):
        r"""
        Raise an error.

        There are no new and old subspaces, because a group `G` can be contained
        in many larger groups.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
            sage: S.new_submodule()  # indirect doctest
            Traceback (most recent call last):
            ...
            NotImplementedError: there are no new and old subspaces for Gamma_G; use the methods degeneracy_map or newform
        """
        raise NotImplementedError("there are no new and old subspaces for Gamma_G; "
                                  "use the methods degeneracy_map or newform")

    new_submodule = _no_new_subspace
    old_submodule = _no_new_subspace
    is_new = _no_new_subspace
    is_old = _no_new_subspace
    compact_newform_eigenvalues = _no_new_subspace

    def atkin_lehner_operator(self, *args, **kwds):
        r"""
        Raise an error.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: M.atkin_lehner_operator()
            Traceback (most recent call last):
            ...
            NotImplementedError: there are no Atkin-Lehner operators for Gamma_G; use the method double_coset_operator
        """
        raise NotImplementedError("there are no Atkin-Lehner operators for Gamma_G; "
                                  "use the method double_coset_operator")

    def _not_available(self, *args, **kwds):
        r"""
        Raise an error.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2).cuspidal_submodule()
            sage: S.abelian_variety()  # indirect doctest
            Traceback (most recent call last):
            ...
            NotImplementedError: this method is not available for modular symbols on Gamma_G
        """
        raise NotImplementedError("this method is not available for modular symbols on Gamma_G")

    # only the Hecke operators T_n with n prime to the level are implemented
    is_splittable = _not_available
    submodule_generated_by_images = _not_available
    # only for Gamma0 and similar groups
    abelian_variety = _not_available
    p1list = _not_available
