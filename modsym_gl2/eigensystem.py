r"""
Systems of Hecke eigenvalues

Let `M` be a space of modular symbols over a field `F`, for a group `\Gamma_G`
as in :mod:`modsym_gl2.group`. A *system of Hecke eigenvalues* in `M` is a
homomorphism from the Hecke algebra to a field extension `K` of `F` that comes
from an eigenvector. Systems that are conjugate over `F` are considered to be
equal.

To find the eigenvalues, we compute a linear form

.. MATH::

    \Phi: M \to K, \qquad \Phi(T_n x) = a_n \Phi(x).

If `x` is an element of the basis of `M` such that `\Phi(x)` is not zero, then
`a_n = \Phi(T_n x) / \Phi(x)`. So it suffices to know a single row of the
matrix of `T_n`, which is much faster than computing the whole matrix.

The systems of eigenvalues are used for the decomposition of `M`, see
:meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.decomposition`.

EXAMPLES::

    sage: from modsym_gl2.all import *
    sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
    sage: E = S.decomposition()[0].eigensystem(); E
    System of Hecke eigenvalues of degree 3 in Modular Symbols space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 1 over Rational Field
    sage: [E.eigenvalue(p) for p in (2, 3, 5, 7)]
    [alpha, -alpha^2 - 2*alpha, alpha^2 + 2*alpha - 2, alpha^2 - 3]
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.arith.misc import gcd
from sage.matrix.constructor import matrix
from sage.misc.lazy_attribute import lazy_attribute
from sage.modules.free_module_element import vector
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import NumberField
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject


class HeckeEigensystem(SageObject):
    r"""
    A system of Hecke eigenvalues in a space of modular symbols.

    INPUT:

    - ``ambient`` -- ambient space of modular symbols for a group `\Gamma_G`

    - ``part`` -- ``'cuspidal'``, ``'eisenstein'`` or ``'all'``; the part of
      the space that contains the eigenvectors

    - ``cuts`` -- list of pairs ``(theta, g)``, where ``theta`` is a linear
      combination of Hecke operators and ``g`` is a polynomial; the system is
      defined by the condition that `g(\theta)` is zero for all these pairs

    - ``theta`` -- a linear combination of Hecke operators that generates the
      Hecke algebra

    - ``polynomial`` -- the minimal polynomial of ``theta``; it must be
      irreducible

    - ``multiplicity`` -- positive integer; the dimension of the space of
      eigenvectors

    A linear combination of Hecke operators is given by a tuple of pairs
    ``(c, operator)``, where ``c`` is the coefficient. The operator is a pair
    ``('T', n)`` for the Hecke operator `T_n`, or ``('<>', d)`` for the
    diamond operator `\langle d \rangle`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.eigensystem import HeckeEigensystem
        sage: M = ModularSymbols(Gamma_ns_plus(13), 2, sign=1)
        sage: theta = ((1, ('T', 2)),)
        sage: f = M.cuspidal_submodule().hecke_polynomial(2); f
        x^3 + 2*x^2 - x - 1
        sage: E = HeckeEigensystem(M, 'cuspidal', [(theta, f)], theta, f, 1); E
        System of Hecke eigenvalues of degree 3 in Modular Symbols space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 1 over Rational Field
        sage: E.eigenvalue(3)
        -alpha^2 - 2*alpha
    """

    def __init__(self, ambient, part, cuts, theta, polynomial, multiplicity):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: E = S.decomposition()[0].eigensystem()
            sage: loads(dumps(E)).eigenvalue(3) == E.eigenvalue(3)
            True
        """
        self._ambient = ambient
        self._part = part
        self._cuts = tuple(cuts)
        self._theta = theta
        self._polynomial = polynomial
        self._multiplicity = multiplicity
        self._fields = {}
        self._eigenvalues = {}

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: E = S.decomposition()[0].eigensystem()
            sage: loads(dumps(E))
            System of Hecke eigenvalues of degree 3 in Modular Symbols space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 1 over Rational Field
        """
        return HeckeEigensystem, (self._ambient, self._part, self._cuts,
                                  self._theta, self._polynomial, self._multiplicity)

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem()  # indirect doctest
            System of Hecke eigenvalues of degree 1 in Modular Symbols space of dimension 5 for Congruence Subgroup Gamma_ns+(11) of weight 2 with sign 1 over Rational Field
        """
        return f"System of Hecke eigenvalues of degree {self.degree()} in {self._ambient}"

    def ambient(self):
        r"""
        Return the space of modular symbols.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2, sign=1)
            sage: M.cuspidal_submodule().decomposition()[0].eigensystem().ambient() is M
            True
        """
        return self._ambient

    def polynomial(self):
        r"""
        Return the polynomial that defines the field of eigenvalues.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().polynomial()
            x^3 + 2*x^2 - x - 1
        """
        return self._polynomial

    def generator(self):
        r"""
        Return the linear combination of Hecke operators whose eigenvalue is
        the generator of the field of eigenvalues.

        OUTPUT: a list of pairs `(c, T)` of a coefficient and the name of an
        operator

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().generator()
            [(1, 'T_2')]
        """
        return [(c, f"T_{n}" if name == 'T' else f"<{n}>") for c, (name, n) in self._theta]

    def degree(self):
        r"""
        Return the degree of the field of eigenvalues over the base field.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().degree()
            3
        """
        return self._polynomial.degree()

    def multiplicity(self):
        r"""
        Return the dimension of the space of eigenvectors over the field of
        eigenvalues.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().multiplicity()
            1

        If the sign is `0`, then every system occurs both in the plus and in
        the minus subspace::

            sage: S = ModularSymbols(Gamma_ns_plus(13), 2).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().multiplicity()
            2
        """
        return self._multiplicity

    def field(self, names='alpha'):
        r"""
        Return the field that is generated by the eigenvalues.

        INPUT:

        - ``names`` -- string; the name of the generator of the field

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().field('b')
            Number Field in b with defining polynomial x^3 + 2*x^2 - x - 1
            sage: S = ModularSymbols(Gamma_ns_plus(11), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem().field()
            Rational Field
        """
        F = self._ambient.base_ring()
        if self.degree() == 1:
            return F
        if names not in self._fields:
            if F is QQ:
                # the polynomial is known to be irreducible
                K = NumberField(self._polynomial, names, check=False)
            else:
                K = F.extension(self._polynomial, names)
            self._fields[names] = K
        return self._fields[names]

    def _field_element(self, v, names='alpha'):
        r"""
        Return the element `\sum_i v_i \alpha^i` of the field of eigenvalues.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: S.decomposition()[0].eigensystem()._field_element([1, 2, 3], 'b')
            3*b^2 + 2*b + 1
        """
        if self.degree() == 1:
            return v[0]
        return self.field(names)(list(v))

    def _seeds(self):
        r"""
        Return an iterator over linear forms on the space of modular symbols.

        If the eigenvectors are cuspidal, then the forms are zero on the
        Eisenstein subspace, and the other way around.

        OUTPUT: an iterator over matrices with one column

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2, sign=1)
            sage: E = M.eisenstein_submodule().decomposition()[0].eigensystem()
            sage: len(list(E._seeds()))
            5
            sage: S = M.cuspidal_submodule().decomposition()[0].eigensystem()
            sage: all(M.eisenstein_submodule().basis_matrix() * x == 0 for x in S._seeds())
            True
        """
        M = self._ambient
        if self._part == 'eisenstein':
            A = M.boundary_map().matrix().dense_matrix()
        elif self._part == 'cuspidal' and M.cuspidal_submodule().rank() < M.rank():
            A = M._eisenstein_operator()
        else:
            A = matrix.identity(M.base_ring(), M.rank())
        for i in range(A.ncols()):
            yield A.matrix_from_columns([i])

    def _linear_forms(self):
        r"""
        Return an iterator over linear forms on the space of modular symbols
        that are zero on the complement of the space of eigenvectors.

        OUTPUT: an iterator over matrices with one column

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(17), 2, sign=1)
            sage: D = M.cuspidal_submodule().decomposition()
            sage: D[0].T(2).charpoly(), D[1].T(2).charpoly()
            (x + 1, x^2 + x - 3)
            sage: x = next(D[0].eigensystem()._linear_forms())
            sage: D[0].basis_matrix() * x == 0, D[1].basis_matrix() * x == 0
            (False, True)
        """
        M = self._ambient
        for v in self._seeds():
            for theta, g in self._cuts:
                A = M._hecke_combination(theta)
                # compute h(A)*v, where h(A) is zero on the complement
                h = M._hecke_cofactor(theta, g, self._part)
                w = h.leading_coefficient() * v
                for i in range(h.degree() - 1, -1, -1):
                    w = A * w + h[i] * v
                v = w
                if M.base_ring().characteristic():
                    # A is not necessarily diagonalizable
                    while (w := g(A) * v) != 0:
                        v = w
            if v == 0:
                continue
            if M.base_ring() is QQ:
                # keep the numbers small
                w, d = v._clear_denom()
                v = v * (d / gcd(w.list()))
            yield v

    def _eigenvectors(self):
        r"""
        Return an iterator over the linear forms `\Phi` described in
        :mod:`modsym_gl2.eigensystem`.

        OUTPUT: an iterator over matrices `Q`; the row number `j` of `Q`
        contains the coefficients of `\Phi(x_j)` as a polynomial in the
        generator `\alpha` of the field of eigenvalues, where `x_j` is the
        basis element number `j` of the space of modular symbols

        ALGORITHM:

        Let `f` be the minimal polynomial of `\theta` and `\phi` a linear form
        on the space of modular symbols, such that `\phi \circ f(\theta)` is
        zero. Write `f(x) = (x - \alpha) g(x)`. Then `\phi \circ g(\theta)` is
        an eigenvector.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2, sign=1)
            sage: E = M.cuspidal_submodule().decomposition()[0].eigensystem()
            sage: Q = next(E._eigenvectors())
            sage: alpha = matrix(E.field().gen().matrix())
            sage: M.hecke_matrix(2) * Q == Q * alpha
            True
        """
        e = self.degree()
        f = self._polynomial
        F = self._ambient.base_ring()
        # The coefficient of x^i*alpha^j in g(x) is f[i + j + 1].
        C = matrix(F, e, e, lambda i, j: f[i + j + 1])
        A = self._ambient._hecke_combination(self._theta)
        for v in self._linear_forms():
            columns = [v]
            while len(columns) < e:
                columns.append(A * columns[-1])
            P = matrix.block(1, e, columns, subdivide=False)
            yield P * C

    @lazy_attribute
    def _eigenvector(self):
        r"""
        A linear form `\Phi` as in :meth:`_eigenvectors`, the number `j` of an
        element `x_j` of the basis such that `\Phi(x_j)` is not zero, and the
        inverse of `\Phi(x_j)`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2, sign=1)
            sage: E = M.cuspidal_submodule().decomposition()[0].eigensystem()
            sage: Q, j, c = E._eigenvector
            sage: Q[j][0] * c
            1
        """
        Q = next(self._eigenvectors())
        j = next(j for j in range(Q.nrows()) if not Q.row(j).is_zero())
        return Q, j, ~self._field_element(Q.row(j))

    @lazy_attribute
    def _all_eigenvectors(self):
        r"""
        A basis of the vector space of linear forms `\Phi` as in
        :meth:`_eigenvectors` over the field of eigenvalues.

        This is a pair of lists ``(forms, rows)`` of the same length. The
        second list contains the numbers of elements of the basis where the
        values of the forms are linearly independent.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma(3)), 3)
            sage: E = M.eisenstein_submodule().decomposition()[0].eigensystem()
            sage: E.multiplicity()
            2
            sage: forms, rows = E._all_eigenvectors
            sage: matrix([[Q[j][0] for j in rows] for Q in forms]).is_invertible()
            True
        """
        K = self.field()
        forms, rows = [], []
        for Q in self._eigenvectors():
            r = len(forms)
            # find an element of the basis where this form is not equal to the
            # linear combination of the previous forms that it should be
            if r:
                values = vector(K, [self._field_element(Q.row(j)) for j in rows])
                c = matrix(K, r, r, [[self._field_element(P.row(j)) for j in rows]
                                     for P in forms]).solve_left(values)
            for j in range(Q.nrows()):
                x = self._field_element(Q.row(j))
                x -= sum(c[i] * self._field_element(forms[i].row(j)) for i in range(r))
                if x:
                    forms.append(Q)
                    rows.append(j)
                    break
            if len(forms) == self._multiplicity:
                return forms, rows
        raise RuntimeError("the dimension of the space of eigenvectors is too small")

    @lazy_attribute
    def _normalized_minor(self):
        r"""
        The matrix of the values of the linear forms in
        :attr:`_all_eigenvectors`, multiplied with a scalar such that its first
        entry is `1`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: E = ModularSymbols(GammaG(Gamma(3)), 3).eisenstein_submodule()
            sage: E.decomposition()[0].eigensystem()._normalized_minor
            [[1, 0], [0, 1]]
        """
        forms, rows = self._all_eigenvectors
        A = [[self._field_element(Q.row(j)) for j in rows] for Q in forms]
        # the value of the first form at the first element is not zero
        c = ~A[0][0]
        return [[x * c for x in row] for row in A]

    def _is_scalar(self, rows):
        r"""
        Return whether a Hecke operator acts as a scalar on the space of
        linear forms spanned by the forms in :attr:`_all_eigenvectors`.

        INPUT:

        - ``rows`` -- the rows of the matrix of the Hecke operator that
          belong to the numbers in :attr:`_all_eigenvectors`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma(3)), 3)
            sage: E = M.eisenstein_submodule().decomposition()[0].eigensystem()
            sage: forms, rows = E._all_eigenvectors
            sage: E._is_scalar(M._hecke_rows(5, rows))
            True
            sage: E._is_scalar(matrix(QQ, 2, 4, range(8)))
            False
        """
        forms, _ = self._all_eigenvectors
        A = self._normalized_minor
        B = [rows * Q for Q in forms]
        a = self._field_element(B[0].row(0))
        return all(self._field_element(B[i].row(j)) == a * A[i][j]
                   for i in range(len(forms)) for j in range(len(forms)))

    def _refinement(self, W, operator, **options):
        r"""
        Decompose the space of eigenvectors, if this is not the only system of
        eigenvalues on it.

        INPUT:

        - ``W`` -- vector space; a subspace of the underlying space of the
          space of modular symbols

        - ``operator`` -- Hecke operator that is not a polynomial in `\theta`
          on ``W``

        - ``options`` -- options for the decomposition of matrices

        OUTPUT: a list of pairs; the first entries are subspaces of ``W``, and
        the second entries are systems of eigenvalues

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eigensystem import HeckeEigensystem
            sage: M = ModularSymbols(Gamma_ns_plus(17), 2, sign=1)
            sage: S = M.cuspidal_submodule()
            sage: E = HeckeEigensystem(M, 'cuspidal', [], (), polygen(QQ), 6)
            sage: [(W.dimension(), E1.degree()) for W, E1 in E._refinement(S.free_module(), ('T', 2))]
            [(1, 1), (2, 2), (3, 3)]
        """
        from .space import _primary_parts
        M = self._ambient
        coefficients = {op: c for c, op in self._theta}
        c0 = coefficients.get(operator, M.base_ring().zero())
        for c in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
            coefficients[operator] = c0 + c
            theta = tuple((a, op) for op, a in coefficients.items() if a)
            parts = _primary_parts(M._hecke_combination(theta), W, **options)
            if len(parts) > 1 or parts[0][1].degree() > self.degree():
                return [(U, HeckeEigensystem(M, self._part, self._cuts + ((theta, f),), theta, f,
                                             U.rank() // f.degree()))
                        for U, f in parts]
        raise RuntimeError("the space could not be decomposed")

    def _dual_free_module(self):
        r"""
        Return the space of the linear forms that are zero on the complement
        of the space of eigenvectors.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma(3)), 3)
            sage: E = M.eisenstein_submodule().decomposition()[0].eigensystem()
            sage: E._dual_free_module()
            Vector space of degree 4 and dimension 2 over Rational Field
            Basis matrix:
            [ 1  0  0  0]
            [ 0  0  1 -1]
        """
        forms, _ = self._all_eigenvectors
        return matrix.block(1, len(forms), forms, subdivide=False).transpose().row_module()

    def _operator_eigenvalue(self, operator, names='alpha'):
        r"""
        Return the eigenvalue of a Hecke operator.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(GammaG(Gamma1(13)), 2, sign=1)
            sage: E = M.cuspidal_submodule().decomposition()[0].eigensystem()
            sage: E._operator_eigenvalue(('<>', 2))
            alpha
        """
        try:
            a = self._eigenvalues[operator]
        except KeyError:
            Q, j, c = self._eigenvector
            row = self._ambient._hecke_operator_rows(operator, [j])
            a = self._field_element((row * Q).row(0)) * c
            self._eigenvalues[operator] = a
        if names == 'alpha' or self.degree() == 1:
            return a
        return self._field_element(a.list(), names)

    def eigenvalue(self, n, names='alpha'):
        r"""
        Return the eigenvalue of the Hecke operator `T_n`.

        INPUT:

        - ``n`` -- positive integer

        - ``names`` -- string; the name of the generator of the field of
          eigenvalues

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
            sage: E = S.decomposition()[0].eigensystem()
            sage: [E.eigenvalue(n, 'a') for n in [1..6]]
            [1, a, -a^2 - 2*a, a^2 - 2, a^2 + 2*a - 2, -a - 1]
            sage: E.eigenvalue(26)
            Traceback (most recent call last):
            ...
            ValueError: the Hecke operator T_26 is not defined, because 26 is not prime to the level 13; see the method double_coset_operator

        TESTS:

        The formulas for composite numbers agree with the Hecke operators::

            sage: M = ModularSymbols(GammaG(Gamma1(13)), 2, sign=1)
            sage: E = M.cuspidal_submodule().decomposition()[0].eigensystem()
            sage: all(E.eigenvalue(n) == E._operator_eigenvalue(('T', n)) for n in (1, 4, 6, 8, 9, 12))
            True
        """
        n = ZZ(n)
        M = self._ambient
        M._check_hecke_index(n)
        G = M.group()
        factors = list(n.factor())
        if not factors:
            return self.field(names).one()
        if len(factors) > 1:
            if all(G.has_determinant(p**e) for p, e in factors):
                result = self.field(names).one()
                for p, e in factors:
                    result *= self.eigenvalue(p**e, names)
                return result
        elif factors[0][1] > 1:
            p, e = factors[0]
            if G.has_determinant(p):
                return (self.eigenvalue(p, names) * self.eigenvalue(p**(e - 1), names)
                        - p**(M.weight() - 1) * self.diamond_eigenvalue(p, names)
                        * self.eigenvalue(p**(e - 2), names))
        return self._operator_eigenvalue(('T', n), names)

    def diamond_eigenvalue(self, d, names='alpha'):
        r"""
        Return the eigenvalue of the diamond operator `\langle d \rangle`.

        INPUT:

        - ``d`` -- integer

        - ``names`` -- string; the name of the generator of the field of
          eigenvalues

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(GammaG(Gamma1(13)), 2, sign=1).cuspidal_submodule()
            sage: E = S.decomposition()[0].eigensystem()
            sage: E.field()
            Number Field in alpha with defining polynomial x^2 - x + 1
            sage: [E.diamond_eigenvalue(d) for d in [1..6]]
            [1, alpha, -alpha, alpha - 1, -1, -alpha + 1]
        """
        M = self._ambient
        d = ZZ(d)
        M._check_diamond_index(d)
        if M.group().gl2_contains([d, 0, 0, d]):
            return self.field(names).one()
        return self._operator_eigenvalue(('<>', d % M.level()), names)
