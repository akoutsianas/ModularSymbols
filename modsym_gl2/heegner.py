r"""
Heegner points on modular curves

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` whose determinants are all units modulo
`N`, and let `D < 0` be the discriminant of an imaginary quadratic order
`\mathcal{O}`. A point of the upper half plane has discriminant `D` if it is a zero of
a polynomial `a x^2 + b x + c` with integral coefficients that are relatively prime,
and `b^2 - 4ac = D`. The images of these points in the modular curve `X_G` are the
points with complex multiplication by `\mathcal{O}`. Here they are called the Heegner
points of discriminant `D`. They are defined over abelian extensions of `\QQ(\sqrt
D)`. This file computes their coordinates on the models of :mod:`modsym_gl2.curve`.

A point together with its conjugates is a closed point of the curve `X_G` over `\QQ`.
Its degree is the number of conjugates.

EXAMPLES:

The modular curve `X_{\mathrm{ns}}^+(13)` has seven rational points, and they are all
Heegner points::

    sage: from modsym_gl2.all import *
    sage: G = Gamma_ns_plus(13)
    sage: for D in (-7, -8, -11, -19, -28, -67, -163):
    ....:     print(D, G.heegner_points(D))
    -7 [(1 : 1 : 0)]
    -8 [(0 : 1 : 0)]
    -11 [(0 : 1 : 1)]
    -19 [(0 : 0 : 1)]
    -28 [(-1 : 1 : 0)]
    -67 [(1 : 0 : 0)]
    -163 [(2/3 : 1 : 1)]

A Heegner point of degree two. The class number of the order is two::

    sage: P, = G.heegner_points(-15); P
    {(2*a - 3 : a - 1 : 1) | a^2 - a - 1 = 0}

Its `j`-invariant is a zero of the Hilbert class polynomial, see
:meth:`~modsym_gl2.group.GammaG_class.j_map`::

    sage: j = G.j_map()
    sage: j(P), hilbert_class_polynomial(-15)(j(P))
    (85995*a - 138510, 0)

A modular curve of genus six. It has no rational points, but points that are defined over
quadratic fields::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: for D in (-7, -8, -19, -28, -43):
    ....:     print(D, G.heegner_points(D))
    -7 [{(0 : -a - 3 : -1 : 0 : a + 4 : 1) | a^2 - a - 19 = 0}]
    -8 [{(2 : 2 : 1/2*a - 1 : 1 : 0 : 0) | a^2 - 22 = 0}]
    -19 [{(1/2*a - 5 : 0 : 0 : 1/2*a - 4 : 1/2*a - 4 : 1) | a^2 - a - 52 = 0}]
    -28 [{(0 : a - 4 : -1 : 0 : a - 7 : 1) | a^2 - a - 19 = 0}]
    -43 [{(-1/8*a - 21/8 : 0 : -1/4*a - 5/4 : -1/4*a - 9/4 : -1/4*a - 9/4 : 1) | a^2 - a - 118 = 0}]

The coordinates are elements of a number field. The method ``point`` returns a point on
the curve over this field::

    sage: P, = G.heegner_points(-8)
    sage: P.field().discriminant()
    88
    sage: P.point()
    (2 : 2 : 1/2*a - 1 : 1 : 0 : 0)

ALGORITHM:

Let `b` be `0` or `1`, such that `b \equiv D` modulo `2`, let `c = (b - D)/4` and
`\tau_0 = (-b + \sqrt D)/2`. Then `\mathcal{O} = \ZZ[\tau_0]`. Every Heegner point of
discriminant `D` is the image of `\gamma \tau`, where `\gamma` is in `\SL_2(\ZZ)`, and
`\tau` is the zero of a reduced quadratic form of discriminant `D`. It depends only on
`\tau` and on the coset `G \gamma` in `\GL_2(\ZZ/N\ZZ)`. Shimura's reciprocity law
describes the conjugates of the point `\gamma \tau_0`, see [GS1998]_:

- Let `x + y \tau_0` be an element of `\mathcal{O}` that is a unit modulo `N`. It gives
  the conjugate `\gamma' \tau_0`, where

  .. MATH::

      G \gamma' = G \gamma \begin{pmatrix} x - by & -cy \\ y & x \end{pmatrix}.

- Let `a x^2 + b' x + c'` be a quadratic form of discriminant `D` such that `a > 0` is
  prime to `N`, and let `\tau = (-b' + \sqrt D)/(2a)` be its zero. It gives the
  conjugate `\gamma' \tau`, where

  .. MATH::

      G \gamma' = G \gamma \begin{pmatrix} 1 & (b - b')/2 \\ 0 & a \end{pmatrix}^{-1}.

- The complex conjugate is `\gamma' \tau_0`, where

  .. MATH::

      G \gamma' = G \gamma \begin{pmatrix} 1 & b \\ 0 & -1 \end{pmatrix}.

All conjugates are obtained in this way. So we know the closed points, and their
degrees. Then we compute the coordinates of the conjugates as complex numbers, from the
Fourier expansions of the cusp forms. All of them together give the coordinates as
elements of a number field, see :func:`algebraic_numbers`. Finally we check that these
algebraic numbers are a solution of the equations of the curve. So it is proved that
the result is a point on the curve. (It is not proved that this point is the Heegner
point, because the computation with complex numbers is not rigorous.)

REFERENCES:

.. [GS1998] A. Gee, P. Stevenhagen, *Generating class fields using Shimura
   reciprocity*, Algorithmic Number Theory (ANTS-III), Lecture Notes in Computer
   Science 1423, Springer, 1998, 441--453.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from itertools import count
from math import ceil, gcd, log, pi, sqrt

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from sage.arith.misc import binomial, crt, primitive_root
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.misc.cachefunc import cached_method
from sage.misc.misc_c import prod
from sage.misc.verbose import verbose
from sage.modules.free_module_element import vector
from sage.quadratic_forms.binary_qf import BinaryQF_reduced_representatives
from sage.rings.complex_mpfr import ComplexField
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import CyclotomicField, NumberField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .gl2zn import gl2_det, gl2_inv, gl2_mul
from .modular_forms import CuspForms
from .verbose import plural

# The precisions in bits that are used for complex numbers.
MIN_PRECISION = 50
MAX_PRECISION = 3200

# The maximal memory in bytes that is used to compute Fourier coefficients. The Heegner
# points that need more memory are not computed.
MAX_MEMORY = 2**30


class ClosedPoint(SageObject):
    r"""
    A closed point on the model of a modular curve.

    It consists of a point with coordinates in a number field, and of its conjugates. The
    coordinates must be normalized, such that the last one that is not zero is `1`. (If the
    curve is hyperelliptic, then one of the coordinates `x` and `z` must be `1`.)

    This class should not be used directly, use
    :meth:`~modsym_gl2.group.GammaG_class.heegner_points`.

    INPUT:

    - ``curve`` -- the model; a subscheme of a projective space over `\QQ`, or a
      hyperelliptic curve over `\QQ`

    - ``coordinates`` -- the coordinates of the point, elements of a field

    - ``discriminant`` -- integer or ``None`` (default: `0`); the discriminant of a Heegner
      point, `0` for a cusp, or ``None`` if it is not known

    - ``field`` -- the field that is generated by the coordinates (default: `\QQ`)

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: P, = Gamma_ns_plus(13).heegner_points(-7); P
        (1 : 1 : 0)
        sage: Q, = Gamma_ns_plus(13).heegner_points(-20); Q
        {(a - 1 : a - 1 : 1) | a^2 - a - 1 = 0}
        sage: P.degree(), Q.degree()
        (1, 2)

    TESTS::

        sage: loads(dumps(Q)) == Q
        True
    """
    def __init__(self, curve, coordinates, discriminant=0, field=QQ):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: P, = Gamma_ns_plus(13).heegner_points(-7)
            sage: TestSuite(P).run()
        """
        self._curve = curve
        self._field = field
        self._coordinates = tuple(field(x) for x in coordinates)
        self._discriminant = None if discriminant is None else ZZ(discriminant)

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(Gamma0(37))
            sage: G.heegner_points(-7)  # indirect doctest
            [{(a - 1 : -1 : 1) | a^2 - a + 2 = 0}]
        """
        s = "(" + " : ".join(str(x) for x in self._coordinates) + ")"
        if self._field is QQ:
            return s
        name = self._field.variable_name()
        f = self._field.defining_polynomial().change_variable_name(name)
        return f"{{{s} | {f} = 0}}"

    def _latex_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: latex(Gamma_ns_plus(13).heegner_points(-7)[0])
            \left(1 : 1 : 0\right)
            sage: latex(Gamma_ns_plus(13).heegner_points(-20)[0])
            \left\{\left(a - 1 : a - 1 : 1\right) \mid a^{2} - a - 1 = 0\right\}
        """
        from sage.misc.latex import latex
        s = "\\left(" + " : ".join(latex(x) for x in self._coordinates) + "\\right)"
        if self._field is QQ:
            return s
        name = self._field.variable_name()
        f = self._field.defining_polynomial().change_variable_name(name)
        return f"\\left\\{{{s} \\mid {latex(f)} = 0\\right\\}}"

    def __eq__(self, other):
        r"""
        Return whether two closed points are equal.

        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import ClosedPoint
            sage: G = Gamma_ns_plus(13)
            sage: P, = G.heegner_points(-20); P
            {(a - 1 : a - 1 : 1) | a^2 - a - 1 = 0}
            sage: P == G.heegner_points(-20)[0], P == G.heegner_points(-15)[0]
            (True, False)

        The same closed point, but another field or another conjugate::

            sage: K.<s> = QuadraticField(5)
            sage: Q = ClosedPoint(P.curve(), [-(1 + s)/2, -(1 + s)/2, 1], field=K); Q
            {(-1/2*s - 1/2 : -1/2*s - 1/2 : 1) | s^2 - 5 = 0}
            sage: P == Q and hash(P) == hash(Q)
            True
            sage: P == ClosedPoint(P.curve(), [(1 + s)/2, (1 + s)/2, 1], field=K)
            False
        """
        if not isinstance(other, ClosedPoint) or self._curve != other._curve:
            return False
        if self._field == other._field and self._coordinates == other._coordinates:
            return True
        return (self.degree() == other.degree()
                and any(all(f(x) == y for x, y in zip(self._coordinates, other._coordinates))
                        for f in self._field.embeddings(other._field)))

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_ns_plus(13)
            sage: G.heegner_points(-7)[0] != G.heegner_points(-8)[0]
            True
        """
        return not self == other

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_ns_plus(13)
            sage: len({*G.heegner_points(-7), *G.heegner_points(-8), *G.heegner_points(-7)})
            2
        """
        # this must not change if the point is replaced by one of its conjugates
        return hash(tuple(x.trace() for x in self._coordinates))

    def curve(self):
        r"""
        Return the model of the modular curve that contains this point.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: P, = Gamma_ns_plus(16).heegner_points(-43); P
            (1 : 0 : 1)
            sage: P.curve()
            Hyperelliptic Curve over Rational Field defined by y^2 = x^6 - 3*x^4 + x^2 + 1
        """
        return self._curve

    def discriminant(self):
        r"""
        Return the discriminant of this Heegner point, `0` if it is a cusp, or ``None`` if it is
        not known.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: P, = Gamma_ns_plus(16).heegner_points(-43)
            sage: P.discriminant()
            -43
        """
        return self._discriminant

    def degree(self):
        r"""
        Return the degree of this closed point.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: P, = Gamma_ns_plus(13).heegner_points(-20)
            sage: P.degree()
            2
        """
        return self._field.degree()

    def field(self):
        r"""
        Return the number field that is generated by the coordinates.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: P, = Gamma_ns_plus(13).heegner_points(-20)
            sage: P.field()
            Number Field in a with defining polynomial x^2 - x - 1
        """
        return self._field

    def coordinates(self):
        r"""
        Return the coordinates of one of the conjugate points.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: P, = Gamma_ns_plus(13).heegner_points(-20)
            sage: P.coordinates()
            (a - 1, a - 1, 1)
        """
        return self._coordinates

    def point(self):
        r"""
        Return one of the conjugate points, as a point of Sage.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: P, = GammaG(Gamma0(37)).heegner_points(-7)
            sage: Q = P.point(); Q
            (a - 1 : -1 : 1)
            sage: Q.codomain()
            Hyperelliptic Curve over Number Field in a with defining polynomial x^2 - x + 2 defined by y^2 + y = -x^6 - 3*x^5 - 6*x^4 - 7*x^3 - 5*x^2 - 2*x
        """
        if self._field is QQ:
            return self._curve(list(self._coordinates))
        return self._curve.change_ring(self._field)(list(self._coordinates))


class HeegnerPoints(SageObject):
    r"""
    The Heegner points on a modular curve.

    See :mod:`modsym_gl2.heegner`.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.heegner import HeegnerPoints
        sage: H = HeegnerPoints(Gamma_ns_plus(13)); H
        Heegner points on the modular curve of Congruence Subgroup Gamma_ns+(13)
        sage: H.degrees(-7)
        [1, 7, 14, 14, 14, 14, 14]
    """
    def __init__(self, group):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: HeegnerPoints(Gamma_ns_plus(11))
            Traceback (most recent call last):
            ...
            ValueError: the genus of the modular curve must be at least 2, it is 1
        """
        self._group = group
        self._curve, self._transformation = group._model()
        self._hyperelliptic = hasattr(self._curve, 'hyperelliptic_polynomials')
        self._space = CuspForms(group, 2)
        # the modular curve is the same for the group that is generated by G and -1
        self._even = group.to_even_subgroup()
        self._lifts = np.array([[int(x) % int(group.level()) for x in gamma]
                                for gamma in self._even._coset_lifts()], dtype=np.int64).T
        self._expansions = {}

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: HeegnerPoints(Gamma_ns_plus(16))  # indirect doctest
            Heegner points on the modular curve of Congruence Subgroup Gamma_ns+(16)
        """
        return f"Heegner points on the modular curve of {self._group}"

    ###########################################################################
    # the action of the Galois group
    ###########################################################################

    def _action(self, M):
        r"""
        Return the action of a matrix on the cosets of `G` in `\GL_2(\ZZ/N\ZZ)`, as a
        numpy array.

        INPUT:

        - ``M`` -- an invertible matrix modulo the level, as a 4-tuple

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(Gamma0(22)))
            sage: H._action((1, 0, 0, 1)).tolist() == list(range(36))
            True
            sage: s = H._action((3, 1, 0, 5)); s.tolist() == list(range(36))
            False

        TESTS::

            sage: t = H._action((1, 2, 4, 3))
            sage: (t[s] == H._action((7, 9, 20, 15))).all()
            True
            sage: G = H._group
            sage: all(G._gl2_coset((3*a, a + 5*b, 3*c, c + 5*d))[1] == s[j] for j, (a, b, c, d) in enumerate(G._coset_lifts()))
            True
        """
        G = self._even
        N = int(G.level())
        # multiply by an element of G such that the determinant becomes 1
        e, f, g, h = G._section[pow(gl2_det(M, N), -1, N)]
        a, b, c, d = self._lifts
        a, b, c, d = (e*a + f*c) % N, (e*b + f*d) % N, (g*a + h*c) % N, (g*b + h*d) % N
        e, f, g, h = (int(x) % N for x in M)
        return G._table.index(a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h)

    @cached_method
    def _elliptic_action(self, D):
        r"""
        Return the action of the units of the order of discriminant ``D`` on the
        cosets.

        OUTPUT: ``None``, or a numpy array if ``D`` is `-3` or `-4`; the points `\gamma
        \tau_0` and `\gamma' \tau_0` are the same point of the modular curve if and only
        if the cosets of `\gamma` and `\gamma'` are in the same orbit. If the coset of
        `\gamma` is fixed, then this is an elliptic point.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: G = GammaG(Gamma0(37))
            sage: H = HeegnerPoints(G)
            sage: [sum(H._elliptic_action(D)[j] == j for j in range(38)) for D in (-3, -4)]
            [2, 2]
            sage: G.nu3(), G.nu2()
            (2, 2)
            sage: H._elliptic_action(-7) is None
            True
        """
        if D not in (-3, -4):
            return None
        b = D % 2
        return self._action((-b, (D - b) // 4, 1, 0))

    @cached_method
    def _orbits(self, D):
        r"""
        Return the orbits of the Galois group on the Heegner points of discriminant
        ``D`` that have the same `j`-invariant as `\tau_0`.

        OUTPUT: a list of lists of numbers of cosets; each number represents one point.
        The lists are sorted by their lengths.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(Gamma0(37)))
            sage: [len(x) for x in H._orbits(-7)], [len(x) for x in H._orbits(-8)]
            ([2, 36], [38])

        If the discriminant is `-3` or `-4`, then there are less points::

            sage: [len(x) for x in H._orbits(-3)], [len(x) for x in H._orbits(-4)]
            ([2, 12], [2, 18])
        """
        n = self._lifts.shape[1]
        b = D % 2
        c = (b - D) // 4
        permutations = [self._action((x - b*y, -c*y, y, x))
                        for x, y in _unit_generators(b, c, self._even.level())]
        permutations.append(self._action((1, b, 0, -1)))
        edges = (np.tile(np.arange(n), len(permutations)), np.concatenate(permutations))
        number, labels = connected_components(csr_matrix((np.ones(len(edges[0]), dtype=np.int8), edges),
                                                         shape=(n, n)), directed=False)
        # choose one coset for each point
        representatives = np.arange(n)
        s = self._elliptic_action(D)
        if s is not None:
            # the order of s divides 3 or 2
            representatives = np.minimum(np.minimum(representatives, s), s[s])
        result = [[] for _ in range(number)]
        for j in np.unique(representatives).tolist():
            result[labels[j]].append(j)
        return sorted(result, key=len)

    @cached_method
    def _classes(self, D):
        r"""
        Return the reduced quadratic forms of discriminant ``D``, and matrices that
        describe the action of the class group on the Heegner points.

        OUTPUT: a list of pairs; the first element of each pair is the 3-tuple of
        coefficients of the quadratic form. Let `\tau` be its zero. The second element is
        a matrix `M` modulo the level, as a 4-tuple, such that `\gamma \tau_0` has the
        conjugate `\gamma' \tau`, where `G \gamma' = G \gamma M`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(Gamma0(37)))
            sage: H._classes(-7)
            [((1, 1, 2), (1, 0, 0, 1))]
            sage: H._classes(-23)
            [((1, 1, 6), (1, 0, 0, 1)), ((2, -1, 3), (1, 18, 0, 19)), ((2, 1, 3), (1, 0, 0, 19))]
        """
        N = int(self._even.level())
        b = D % 2
        result = []
        for form in BinaryQF_reduced_representatives(D, primitive_only=True):
            p, r = _prime_to(form, N)
            # an equivalent quadratic form, whose first coefficient is prime to N
            _, s, q = ZZ(p).xgcd(-r)
            a1, b1, _ = form.matrix_action_right(matrix(ZZ, [[p, q], [r, s]]))
            A = gl2_inv((1, (b - b1) // 2, 0, a1), N)
            result.append((tuple(int(x) for x in form), gl2_mul(A, (s, -q, -r, p), N)))
        return result

    def degrees(self, D):
        r"""
        Return the degrees of the closed points that consist of Heegner points of
        discriminant ``D``.

        EXAMPLES:

        If `37` is inert in the quadratic field, then there is only one closed point on
        `X_0(37)`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(Gamma0(37)))
            sage: [(D, H.degrees(D)) for D in (-7, -8, -11, -15, -19, -20, -23)]
            [(-7, [2, 36]),
             (-8, [38]),
             (-11, [2, 36]),
             (-15, [76]),
             (-19, [38]),
             (-20, [76]),
             (-23, [114])]

        TESTS:

        The number of points is the index of the group, multiplied by the class
        number::

            sage: for G in (Gamma_ns_plus(13), GammaG(Gamma0(33)), GammaG(Gamma1(16))):
            ....:     H = HeegnerPoints(G)
            ....:     for D in range(-100, -4):
            ....:         if D % 4 < 2:
            ....:             assert sum(H.degrees(D)) == G.projective_index() * len(BinaryQF_reduced_representatives(D, primitive_only=True))
        """
        h = len(self._classes(D))
        return [h * len(x) for x in self._orbits(D)]

    ###########################################################################
    # complex numbers
    ###########################################################################

    @cached_method
    def _cusps(self):
        r"""
        Return a description of the cosets of `G` in `\GL_2(\ZZ/N\ZZ)`.

        OUTPUT:

        - a list of pairs `(\gamma, h)`; here `\gamma` is a matrix in `\SL_2(\ZZ)`, as a
          4-tuple, and `h` is the width of the cusp `\gamma(\infty)`

        - a dictionary; the value for the number of a coset is a triple `(k, d, t)`; let
          `(\gamma, h)` be the `k`-th element of the list, then the coset contains the
          matrix `\gamma \begin{pmatrix} 1 & 0 \\ 0 & d \end{pmatrix} \begin{pmatrix} 1 & t
          \\ 0 & 1 \end{pmatrix}`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: cusps, cosets = HeegnerPoints(GammaG(Gamma0(22)))._cusps()
            sage: cusps
            [((1, 0, 0, 1), 1), ((0, -1, 1, 0), 22), ((1, 0, 2, 1), 11), ((1, 0, 11, 1), 2)]
            sage: len(cosets)
            36
            sage: cosets[5]
            (1, 1, 4)
        """
        N = int(self._group.level())
        cusps = []
        cosets = {}
        for k, (r, s) in enumerate(self._space._cusps_up_to_conjugation()):
            _, x, y = ZZ(r).xgcd(s)
            gamma = (int(r), int(-y), int(s), int(x))
            h = int(self._space.period(gamma))
            cusps.append((gamma, h))
            for d in range(1, N):
                if gcd(d, N) == 1:
                    A = gl2_mul(gamma, (1, 0, 0, d), N)
                    for t in range(h):
                        j = self._even._gl2_coset(gl2_mul(A, (1, t, 0, 1), N))[1]
                        cosets.setdefault(j, (k, d, t))
        return cusps, cosets

    def _memory(self, n):
        r"""
        Return an estimate of the memory that is needed to compute Fourier coefficients.

        INPUT:

        - ``n`` -- integer; the number of coefficients

        OUTPUT: integer; the number of bytes

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(Gamma_ns_plus(13))
            sage: H._memory(100)
            2089600
            sage: H._memory(5000) < 2^30 < H._memory(6000)
            True
        """
        S = self._space
        N = int(S._eisenstein().level())
        # the table of Eisenstein series, the matrix for the interpolation, and the
        # coefficients of the traces
        return 32 * n * (N**2 + n + 4 * S._basis()[1].ncols() * len(S._eisenstein()._units))

    def _fourier_coefficients(self, k, prec):
        r"""
        Return the Fourier coefficients of the cusp forms that belong to the model, at
        one of the cusps.

        INPUT:

        - ``k`` -- integer; the number of a cusp in the list of :meth:`_cusps`

        - ``prec`` -- integer; the minimal number of coefficients

        OUTPUT:

        - an integral matrix

        - a positive integer ``n``

        - a list of integers ``M``; the Fourier coefficients are linear combinations of
          `\zeta_N^m` for `m` in ``M``

        If each row of the matrix is divided into blocks, whose length is the length of
        ``M``, then each block describes one Fourier coefficient, multiplied by ``n``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(Gamma0(26)))
            sage: A, n, M = H._fourier_coefficients(1, 6)
            sage: A.matrix_from_columns(range(7))
            [ 0 -1  0  1 -1  2  2]
            [ 0  0 -1  2  0 -1  1]
            sage: n, M
            (26, [0])
            sage: A, n, M = HeegnerPoints(Gamma_ns_plus(13))._fourier_coefficients(0, 100)
            sage: n, M
            (1, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        """
        result = self._expansions.get(k)
        if result is None or result[0].ncols() < prec * len(result[2]):
            S = self._space
            phi = len(S._eisenstein()._units)
            gamma, h = self._cusps()[0][k]
            # the number of coefficients that are needed for most Heegner points
            n = _number_of_terms(MIN_PRECISION + 32, h, sqrt(3) / 2)
            if self._memory(n) <= MAX_MEMORY:
                prec = max(prec, n)
            tm = verbose(f"computing the Fourier expansions at the cusp {k} to the precision {prec}", level=2)
            A = self._transformation * S._coefficient_matrix(prec, gamma)
            # leave out the powers of zeta that do not occur
            M = [m for m in range(phi)
                 if m == 0 or not A.matrix_from_columns(range(m, A.ncols(), phi)).is_zero()]
            A = A.matrix_from_columns([i for i in range(A.ncols()) if i % phi in M])
            n = A.denominator()
            result = self._expansions[k] = ((n * A).change_ring(ZZ), n, M)
            verbose(f"computed the Fourier expansions at the cusp {k}", tm, level=2)
        return result

    def _differentials(self, D, points, prec):
        r"""
        Return the differentials that belong to the model, at some Heegner points.

        INPUT:

        - ``D`` -- the discriminant

        - ``points`` -- list of pairs; each pair consists of the coefficients of a
          reduced quadratic form, and of the number of a coset

        - ``prec`` -- integer; the precision in bits

        OUTPUT: a list that contains two vectors `u` and `v` of complex numbers for each
        point, such that the differentials are `f_i \frac{dq}{q} = (u_i + v_i t +
        \ldots) dt` for some local parameter `t` of the curve. The vector `v` is only
        computed if the curve is hyperelliptic.

        ALGORITHM:

        Let `\tau` be the zero of the quadratic form. Then `w(z) = (z - \tau)/(z -
        \overline\tau)` is a local parameter of the upper half plane at `\tau`. If
        `f(z) = \sum_j c_j (z - \tau)^j`, then `f(z) dz = \sum_m F_m w^m dw`, where

        .. MATH::

            F_m = \sum_{j=0}^m \binom{m + 1}{j + 1} (\tau - \overline\tau)^{j + 1} c_j.

        A local parameter of the modular curve is `t = w^n`, where `n` is the order of
        the elliptic point, or `n = 1` for the other points, and `F_m = 0` if `n` does
        not divide `m + 1`. So `f(z) dz = \frac{1}{n} (F_{n - 1} + F_{2n - 1} t + \ldots)
        dt`.

        EXAMPLES:

        The Heegner point of discriminant `-163` on `X_{\mathrm{ns}}^+(13)` has the
        coordinates `(2/3 : 1 : 1)`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(Gamma_ns_plus(13))
            sage: j, = min(H._orbits(-163), key=len)
            sage: (u, v), = H._differentials(-163, [((1, 1, 41), j)], 100)
            sage: abs(u[0]/u[2] - 2/3) < 2^-90 and abs(u[1]/u[2] - 1) < 2^-90
            True

        An elliptic point on `X_0(37)`::

            sage: H = HeegnerPoints(GammaG(Gamma0(37)))
            sage: j = min(H._orbits(-4), key=len)[0]
            sage: (u, v), = H._differentials(-4, [((1, 0, 1), j)], 100)
            sage: abs((u[1]/u[0] + 1/2)^2 + 1) < 2^-90
            True
        """
        elliptic = self._elliptic_action(D)
        # more bits are lost if we compute derivatives
        bits = prec + 32
        if elliptic is not None and any(elliptic[j] == j for _, j in points):
            bits += 64
        C = ComplexField(bits)
        sqrt_D = C(D).sqrt()
        # the order of the elliptic point, or 1
        orders = [(3 if D == -3 else 2) if elliptic is not None and elliptic[j] == j else 1 for _, j in points]
        return self._differentials_at([((sqrt_D - b) / (2*a), j, n) for ((a, b, _), j), n in zip(points, orders)], bits)

    def _differentials_at(self, points, bits):
        r"""
        Return the differentials that belong to the model, at some points of the modular curve.

        INPUT:

        - ``points`` -- list of triples `(\tau, j, n)`: a point `\tau` of the upper half plane,
          the number `j` of a coset, and the order `n` of the point `\gamma \tau` as an elliptic
          point, or `n = 1` if it is not an elliptic point, where `\gamma` is in the coset

        - ``bits`` -- integer; the precision in bits

        OUTPUT: a list that contains two vectors `u` and `v` of complex numbers for each
        point, as in the method :meth:`_differentials`

        EXAMPLES:

        A point of `X_{\mathrm{ns}}^+(13)` that is not a Heegner point. Its coordinates satisfy
        the equation of the canonical model::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: G = Gamma_ns_plus(13)
            sage: H = HeegnerPoints(G)
            sage: (u, v), = H._differentials_at([(CC(0.1, 1.2), 5, 1)], 60)
            sage: F, = G.canonical_model().defining_polynomials()
            sage: abs(F(*u)) / max(abs(x) for x in u)^4 < 1e-15
            True
        """
        cusps, cosets = self._cusps()
        N = int(self._space._eisenstein().level())
        g = self._transformation.nrows()
        C = ComplexField(bits)
        two_pi_i = 2 * C.pi() * C.gen()
        result = [None] * len(points)
        points_at_cusp = [[] for _ in cusps]
        for i, (tau, j, n) in enumerate(points):
            points_at_cusp[cosets[j][0]].append((i, C(tau), j, n))
        for k, data in enumerate(points_at_cusp):
            if not data:
                continue
            h = cusps[k][1]
            lengths = [_number_of_terms(bits, h, tau.imag()) for _, tau, _, _ in data]
            if self._memory(max(lengths)) > MAX_MEMORY:
                raise ArithmeticError("too many Fourier coefficients are needed")
            A, denominator, M = self._fourier_coefficients(k, max(lengths))
            for (i, tau, j, n), length in zip(data, lengths):
                # B contains the real and imaginary parts of zeta^(d*m)*q^r, as integers
                _, d, t = cosets[j]
                q = (two_pi_i * (tau + t) / h).exp()
                powers_of_zeta = [(two_pi_i * (d*m % N) / N).exp() for m in M]
                x = C(ZZ(2)**bits)
                B = []
                for _ in range(length):
                    for z in powers_of_zeta:
                        y = x * z
                        B.append([y.real().round(), y.imag().round()])
                    x *= q
                B = matrix(ZZ, B + [[0, 0]] * (A.ncols() - len(B)))
                y = 2 * tau.imag() * C.gen()
                F = [vector(C, g), vector(C, g)]
                for l in range(2*n if self._hyperelliptic else n):
                    if l > 0:
                        # the next derivative
                        B = matrix(ZZ, B.nrows(), 2, [r // len(M) * x for r, row in enumerate(B.rows()) for x in row])
                    # the coefficient c_l, for all cusp forms
                    c = vector(C, [C(*row) for row in (A * B).rows()])
                    c *= (two_pi_i / h)**l / ZZ(l).factorial()
                    for e, m in enumerate((n - 1, 2*n - 1)):
                        F[e] += binomial(m + 1, l + 1) * y**(l + 1) * c
                # f*dq/q = f*(2*pi*i/h_oo)*dz, where h_oo is the width of the cusp infinity
                scale = two_pi_i / (n * denominator * ZZ(2)**bits * self._space.period())
                result[i] = (scale * F[0], scale * F[1])
        return result

    def _homogeneous_coordinates(self, u, v):
        r"""
        Return the homogeneous coordinates of a point.

        INPUT:

        - ``u``, ``v`` -- vectors over a field; they describe the differentials at the
          point, as in the method :meth:`_differentials`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(Gamma_ns_plus(13))
            sage: H._homogeneous_coordinates(vector([1, 2, 0]), vector([3, 4, 5]))
            [1, 2, 0]

        Points on a hyperelliptic curve::

            sage: H = HeegnerPoints(GammaG(Gamma0(37)))
            sage: H._homogeneous_coordinates(vector(QQ, [1, 1]), vector(QQ, [2, 3]))
            [1, 0, 1]
            sage: H._homogeneous_coordinates(vector(QQ, [0, 1]), vector(QQ, [1, 0]))
            [1, -1/2, 0]
        """
        if not self._hyperelliptic:
            return list(u)
        # x = u_1/u_0 and 2*y + h(x) = (v_1*u_0 - u_1*v_0)/u_0^3, see the
        # documentation of hyperelliptic_model
        _, h = self._curve.hyperelliptic_polynomials()
        g = len(u)
        h = h.padded_list(g + 2)
        K = u.base_ring()
        if abs(u[0]) >= abs(u[-1]):
            x, y, z = u[1] / u[0], (v[1]*u[0] - u[1]*v[0]) / u[0]**3, K(1)
        else:
            # the weights of the coordinates x, y, z are 1, g + 1, 1
            x, y, z = K(1), (u[-2]*v[-1] - v[-2]*u[-1]) / u[-1]**3, u[-2] / u[-1]
        return [x, (y - sum(c * x**i * z**(g + 1 - i) for i, c in enumerate(h))) / 2, z]

    def _normalized(self, P):
        r"""
        Return homogeneous coordinates such that the last one that is not zero is `1`.

        On a hyperelliptic curve, this is the last one of the coordinates `x` and `z`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(Gamma_ns_plus(13))
            sage: H._normalized([1, 2, 0])
            [1/2, 1, 0]
            sage: H = HeegnerPoints(Gamma_sp_plus(11))
            sage: H._normalized([2, 16, 2]), H._normalized([2, 8, 0])
            ([1, 2, 1], [1, 1, 0])
        """
        if not self._hyperelliptic:
            c = next(x for x in reversed(P) if x)
            return [x / c for x in P]
        x, y, z = P
        c = z if z else x
        return [x / c, y / c**(self._transformation.nrows() + 1), z / c]

    ###########################################################################
    # closed points
    ###########################################################################

    def _is_on_curve(self, P):
        r"""
        Return whether the homogeneous coordinates satisfy the equations of the curve.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(Gamma_ns_plus(13))
            sage: H._is_on_curve([1, 1, 0]), H._is_on_curve([1, 1, 1])
            (True, False)
            sage: H = HeegnerPoints(GammaG(Gamma0(37)))
            sage: H._is_on_curve([0, -1, 1]), H._is_on_curve([1, 0, 1])
            (True, False)
            sage: K.<i> = QuadraticField(-1)
            sage: H._is_on_curve([1, i, 0]), H._is_on_curve([1, 1, 0])
            (True, False)
        """
        if not self._hyperelliptic:
            return all(f(*P) == 0 for f in self._curve.defining_polynomials())
        f, h = self._curve.hyperelliptic_polynomials()
        g = self._transformation.nrows()
        x, y, z = P
        f, h = (sum(c * x**i * z**(d - i) for i, c in enumerate(p.list()))
                for p, d in ((f, 2*g + 2), (h, g + 1)))
        return y**2 + h*y == f

    @cached_method
    def closed_point(self, D, i):
        r"""
        Return a closed point that consists of Heegner points of discriminant ``D``.

        INPUT:

        - ``D`` -- the discriminant

        - ``i`` -- integer; the number of the closed point. Its degree is the number `i`
          in the list that is returned by the method :meth:`degrees`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: H = HeegnerPoints(G)
            sage: H.degrees(-8)
            [2, 10, 10, 10, 10, 10, 20, 20, 20, 20]
            sage: H.closed_point(-8, 0)
            {(2 : 2 : 1/2*a - 1 : 1 : 0 : 0) | a^2 - 22 = 0}
            sage: P = H.closed_point(-8, 1)
            sage: P.degree(), P.field().discriminant().factor()
            (10, -1 * 2^15 * 11^8)
        """
        tm = verbose(f"computing a Heegner point of discriminant {D}", level=2)
        points = []
        for form, M in self._classes(D):
            s = self._action(M)
            points += [(form, int(s[j])) for j in self._orbits(D)[i]]
        g = self._transformation.nrows()
        weights = [1, g + 1, 1] if self._hyperelliptic else [1] * g
        # the coordinates of weight one, beginning with the last one
        linear = [k for k in reversed(range(len(weights))) if weights[k] == 1]
        prec = MIN_PRECISION
        while prec <= MAX_PRECISION:
            conjugates = [self._homogeneous_coordinates(u, v)
                          for u, v in self._differentials(D, points, prec)]
            # find the last coordinate that is not zero; we make it equal to 1
            for k in linear:
                if any(abs(P[k]) * ZZ(2)**(3*prec // 4) > max(abs(P[j]) for j in linear) for P in conjugates):
                    break
            others = [j for j, w in enumerate(weights) if j < k or w > 1]
            result = algebraic_numbers([[P[j] / P[k]**weights[j] for j in others] for P in conjugates], prec)
            if result is not None:
                K, x = result
                P = [K.zero()] * len(weights)
                P[k] = K.one()
                for j, y in zip(others, x):
                    P[j] = y
                if self._is_on_curve(P):
                    verbose(f"computed a Heegner point of discriminant {D} and degree {len(points)}", tm, level=2)
                    return ClosedPoint(self._curve, P, D, K)
            verbose(f"{prec} bits of precision are not sufficient", level=2)
            prec *= 2
        raise ArithmeticError("the coordinates of the Heegner point could not be found")

    def closed_points(self, D, max_degree=None):
        r"""
        Return the closed points that consist of Heegner points of discriminant ``D``.

        INPUT:

        - ``D`` -- negative integer, the discriminant

        - ``max_degree`` -- integer; the maximal degree of the closed points. The
          default is `2h`, where `h` is the class number of the order of discriminant
          `D`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(Gamma_ns_plus(13))
            sage: H.closed_points(-11)
            [(0 : 1 : 1)]
            sage: [P.degree() for P in H.closed_points(-11, 10)]
            [1, 7]

        TESTS::

            sage: H.closed_points(-5)
            Traceback (most recent call last):
            ...
            ValueError: -5 is not the discriminant of an imaginary quadratic order
            sage: H.closed_points(8)
            Traceback (most recent call last):
            ...
            ValueError: 8 is not the discriminant of an imaginary quadratic order
        """
        D = int(ZZ(D))
        if D >= 0 or D % 4 > 1:
            raise ValueError(f"{D} is not the discriminant of an imaginary quadratic order")
        h = len(self._classes(D))
        if max_degree is None:
            max_degree = 2*h
        return [self.closed_point(D, i) for i, d in enumerate(self.degrees(D)) if d <= max_degree]

    @cached_method
    def cusps(self):
        r"""
        Return the closed points that consist of cusps.

        OUTPUT: a list, which is sorted by the degrees of the closed points

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: for P in HeegnerPoints(G).cusps():
            ....:     print(P.degree(), P.field())
            2 Number Field in a with defining polynomial x^2 - x + 3
            5 Number Field in a with defining polynomial x^5 - x^4 - 4*x^3 + 3*x^2 + 3*x - 1
            5 Number Field in a with defining polynomial x^5 - x^4 - 4*x^3 + 3*x^2 + 3*x - 1
            sage: HeegnerPoints(Gamma_sp_plus(11)).cusps()
            [(1 : -1 : 0),
             {(-a^4 + 4*a^2 - 1 : 3*a^4 + 3*a^3 - 13*a^2 - 8*a + 1 : 1) | a^5 - a^4 - 4*a^3 + 3*a^2 + 3*a - 1 = 0}]
        """
        return sorted(self._cusp_points(), key=lambda P: P.degree())

    @cached_method
    def _cusp_points(self):
        r"""
        Return the closed points that consist of cusps, in the order of the
        representatives of the orbits of the Galois group on the cusps.

        The representatives are returned by the method ``_cusps_up_to_conjugation``
        of :class:`~modsym_gl2.modular_forms.CuspForms`. The orbits are the orbits of
        `G` on the cusps.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(Gamma1(16)))
            sage: H._space._cusps_up_to_conjugation()
            [(1, 0), (0, 1), (1, 2), (1, 4), (1, 8), (3, 16), (3, 8), (5, 16), (7, 16)]
            sage: [P.degree() for P in H._cusp_points()]
            [1, 4, 2, 2, 1, 1, 1, 1, 1]
            sage: [P.degree() for P in H.cusps()]
            [1, 1, 1, 1, 1, 1, 2, 2, 4]
        """
        S = self._space
        E = S._eisenstein()
        K = CyclotomicField(E.level())
        phi = len(E._units)
        automorphisms = [K.hom([K.gen()**d]) for d in E._units]
        tm = verbose("computing the coordinates of the cusps", level=2)
        result = []
        for gamma, h in self._cusps()[0]:
            A = self._transformation * S._coefficient_matrix(3, gamma)
            # the coefficients of q and q^2, multiplied by h/h_oo, where h_oo is the width
            # of the cusp infinity
            u, v = (h / S.period() * vector(K, [K(row.list()[m*phi:(m + 1)*phi]) for row in A.rows()])
                    for m in (1, 2))
            P = self._homogeneous_coordinates(u, v)
            conjugates = {tuple(f(x) for x in self._normalized(P)) for f in automorphisms}
            prec = MIN_PRECISION
            while prec <= MAX_PRECISION:
                C = ComplexField(prec)
                P = algebraic_numbers([[C(x) for x in Q] for Q in sorted(conjugates, key=str)], prec)
                if P is not None and self._is_on_curve(P[1]):
                    break
                prec *= 2
            else:
                raise ArithmeticError("the coordinates of the cusps could not be found")
            result.append(ClosedPoint(self._curve, P[1], 0, P[0]))
        verbose(f"computed the coordinates of the cusps: {plural(len(result), 'closed point')}", tm, level=2)
        return result

    def points(self, bound, max_degree=None, cusps=False):
        r"""
        Iterate over the closed points that consist of Heegner points, in the order of
        their degrees.

        INPUT:

        - ``bound`` -- integer; the maximal absolute value of the discriminants

        - ``max_degree`` -- integer; the maximal degree (default: no bound)

        - ``cusps`` -- boolean (default: ``False``); whether to return also the closed
          points that consist of cusps

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.heegner import HeegnerPoints
            sage: H = HeegnerPoints(GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]))
            sage: [(P.degree(), P.discriminant()) for P in H.points(40, 4)]
            [(2, -7), (2, -8), (2, -19), (2, -28), (4, -3), (4, -3), (4, -3), (4, -3), (4, -3), (4, -24), (4, -32), (4, -35), (4, -40)]
            sage: [(P.degree(), P.discriminant()) for P in H.points(8, 5, cusps=True)]
            [(2, 0), (2, -7), (2, -8), (4, -3), (4, -3), (4, -3), (4, -3), (4, -3), (5, 0), (5, 0)]
        """
        points = [(P.degree(), 0, i) for i, P in enumerate(self.cusps())] if cusps else []
        for D in range(-3, -bound - 1, -1):
            if D % 4 < 2:
                points += [(d, -D, i) for i, d in enumerate(self.degrees(D))]
        for d, D, i in sorted(points):
            if max_degree is not None and d > max_degree:
                break
            try:
                yield self.closed_point(-D, i) if D else self.cusps()[i]
            except ArithmeticError:
                verbose(f"a Heegner point of discriminant {-D} could not be computed")


def _number_of_terms(bits, h, y):
    r"""
    Return the number of terms of a power series in `q = \exp(2 \pi i \tau/h)` that must be
    added to get the value with a given precision.

    INPUT:

    - ``bits`` -- integer; the precision

    - ``h`` -- integer

    - ``y`` -- the imaginary part of `\tau`

    EXAMPLES::

        sage: from modsym_gl2.heegner import _number_of_terms
        sage: _number_of_terms(100, 11, sqrt(3)/2)
        151
    """
    return ceil(bits * log(2) * h / (2 * pi * float(y))) + 10


def _unit_generators(b, c, N):
    r"""
    Return generators of the group of units of `\mathcal{O}/N\mathcal{O}`, where
    `\mathcal{O} = \ZZ[\tau]` and `\tau^2 + b \tau + c = 0`.

    OUTPUT: a list of pairs `(x, y)`, which represent the units `x + y \tau`

    EXAMPLES::

        sage: from modsym_gl2.heegner import _unit_generators
        sage: _unit_generators(0, 1, 3)
        [(0, 1), (1, 1), (2, 1), (2, 0)]
        sage: _unit_generators(1, 2, 12)
        [(7, 0), (1, 6), (9, 4), (1, 4), (5, 4), (5, 0)]

    TESTS::

        sage: def number(b, c, N):
        ....:     units = {(1, 0)}
        ....:     todo = [(1, 0)]
        ....:     gens = _unit_generators(b, c, N)
        ....:     for x, y in todo:
        ....:         for z, t in gens:
        ....:             u = ((x*z - c*y*t) % N, (x*t + y*z - b*y*t) % N)
        ....:             if u not in units:
        ....:                 units.add(u)
        ....:                 todo.append(u)
        ....:     return len(units)
        sage: for N in (2, 3, 4, 5, 7, 8, 9, 12, 16, 25, 27, 30, 32):
        ....:     for b, c in ((0, 1), (0, 2), (1, 2), (1, 3), (1, 7), (0, 27)):
        ....:         assert number(b, c, N) == sum(gcd(x^2 - b*x*y + c*y^2, N) == 1 for x in range(N) for y in range(N))
    """
    N = ZZ(N)
    result = []
    for p, k in N.factor():
        # generators of the group of units modulo p
        gens = [(t, 1) for t in range(p) if (t**2 - b*t + c) % p]
        if p > 2:
            gens.append((primitive_root(p), 0))
        # generators of the kernel of the reduction modulo p
        if k > 1:
            gens += [(1 + p, 0), (1, p)]
        if p == 2 and k > 2:
            gens += [(5, 0), (1, 4)]
        # they must be equal to 1 modulo the other prime numbers
        q = p**k
        e = crt(1, 0, q, N // q)
        result += [(int((1 + (x - 1)*e) % N), int(y*e % N)) for x, y in gens]
    return result


def _prime_to(form, N):
    r"""
    Return relatively prime integers `p` and `r` such that the value of a quadratic form
    at `(p, r)` is prime to ``N``.

    EXAMPLES::

        sage: from modsym_gl2.heegner import _prime_to
        sage: _prime_to(BinaryQF([2, 1, 3]), 6)
        (2, 1)
        sage: _prime_to(BinaryQF([2, 1, 3]), 5)
        (1, 0)

    TESTS::

        sage: for f in BinaryQF_reduced_representatives(-420, primitive_only=True):
        ....:     p, r = _prime_to(f, 210)
        ....:     assert gcd(p, r) == 1 and gcd(f(p, r), 210) == 1
    """
    for n in count(1):
        for m in range(n + 1):
            for p, r in ((n, m), (n, -m), (m, n), (-m, n)):
                if gcd(p, r) == 1 and gcd(int(form(p, r)), N) == 1:
                    return p, r


def rational_number(x, prec):
    r"""
    Return the rational number that is approximated by a complex number.

    INPUT:

    - ``x`` -- complex number

    - ``prec`` -- integer; the precision in bits

    OUTPUT: a rational number whose denominator is not larger than `2^{\mathrm{prec}/4}`,
    or ``None``

    EXAMPLES::

        sage: from modsym_gl2.heegner import rational_number
        sage: C = ComplexField(100)
        sage: rational_number(C(22/7, 2^-100), 100)
        22/7
        sage: rational_number(C(pi), 100) is None
        True
        sage: rational_number(C(1, 1), 100) is None
        True
    """
    c = ZZ(2)**(2*prec // 3)
    if abs(x.imag()) * c < 1:
        x = x.real()
        r = pari(x).bestappr(ZZ(2)**(prec // 4))
        if r.type() in ('t_INT', 't_FRAC') and abs(x - QQ(r)) * c < 1:
            return QQ(r)
    return None


def algebraic_numbers(conjugates, prec):
    r"""
    Return the algebraic numbers that are approximated by complex numbers.

    INPUT:

    - ``conjugates`` -- list of lists of complex numbers; let `x_1, \ldots, x_m` be
      elements of a number field `K` that generate `K`, then each list contains the images
      of `x_1, \ldots, x_m` under one of the embeddings of `K` into the complex numbers,
      and all embeddings occur

    - ``prec`` -- integer; the precision in bits

    OUTPUT: the field `K` and the list of the elements `x_1, \ldots, x_m`, or ``None`` if
    they were not found

    ALGORITHM:

    Let `\theta` be a linear combination of `x_1, \ldots, x_m` such that the conjugates
    `\theta_1, \ldots, \theta_d` of `\theta` are different, and let `x_{j,1}, \ldots,
    x_{j,d}` be the conjugates of `x_j`. Then the polynomials

    .. MATH::

        F = \prod_{k} (T - \theta_k), \qquad
        F_j = \sum_k x_{j,k} \prod_{l \ne k} (T - \theta_l)

    have rational coefficients, and `x_j = F_j(\theta)/F'(\theta)`.

    EXAMPLES::

        sage: from modsym_gl2.heegner import algebraic_numbers
        sage: C = ComplexField(100)
        sage: algebraic_numbers([[C(2/3), C(5)]], 100)
        (Rational Field, [2/3, 5])
        sage: s = C(5).sqrt()
        sage: algebraic_numbers([[(1 + s)/3, s, C(2)], [(1 - s)/3, -s, C(2)]], 100)
        (Number Field in a with defining polynomial x^2 - x - 1, [2/3*a, 2*a - 1, 2])

    A field of degree three::

        sage: K.<z> = NumberField(x^3 - 2)
        sage: y = [z^2 + 1, (z + 2)/(z - 5)]
        sage: L, y1 = algebraic_numbers([[f(t) for t in y] for f in K.embeddings(C)], 100)
        sage: L
        Number Field in a with defining polynomial x^3 - 2
        sage: [t.minpoly() for t in y] == [t.minpoly() for t in y1]
        True

    TESTS::

        sage: algebraic_numbers([[(1 + s)/3, s], [(1 - s)/3, s]], 100) is None
        True

    One of the numbers is zero, up to rounding errors::

        sage: e = C(2)^-95
        sage: algebraic_numbers([[e, s], [-e, -s]], 100)
        (Number Field in a with defining polynomial x^2 - x - 1, [0, 2*a - 1])
        sage: algebraic_numbers([[C(pi)]], 100) is None
        True

    None of the numbers generates the field::

        sage: K.<s,t> = NumberField([x^2 - 2, x^2 - 3])
        sage: L, y = algebraic_numbers([[f(s), f(t)] for f in K.embeddings(C)], 100)
        sage: L.degree(), y[0]^2, y[1]^2
        (4, 2, 3)
    """
    d = len(conjugates)
    if d == 1:
        x = [rational_number(z, prec) for z in conjugates[0]]
        return None if None in x else (QQ, x)
    m = len(conjugates[0])
    C = conjugates[0][0].parent()
    R = PolynomialRing(C, 'T')
    S = PolynomialRing(QQ, 'x')
    best = None
    # First try the numbers themselves, and then some linear combinations.
    for i in range(3*m + 10):
        if i < m:
            theta = [x[i] for x in conjugates]
        else:
            if best is not None:
                break
            e = i - m + 1
            theta = [sum(e**j * z for j, z in enumerate(x)) for x in conjugates]
        # The numbers can be zero, so that the computed ones are only small.
        size = 1 + max(abs(z) for z in theta)
        if min(abs(theta[k] - theta[l]) for k in range(d) for l in range(k)) * ZZ(2)**(prec // 8) <= size:
            # they are not different
            continue
        F = prod(R([-z, 1]) for z in theta)
        c = [rational_number(z, prec) for z in F.list()]
        if None in c or not S(c).is_irreducible():
            continue
        height = sum(z.numerator().nbits() + z.denominator().nbits() for z in c)
        if best is None or height < best[0]:
            best = (height, theta, F, S(c))
    if best is None:
        return None
    _, theta, FC, F = best
    # find the polynomials F_j
    quotients = [FC // R([-z, 1]) for z in theta]
    numerators = []
    for j in range(m):
        Fj = sum(x[j] * Q for x, Q in zip(conjugates, quotients))
        c = [rational_number(z, prec) for z in Fj.padded_list(d)]
        if None in c:
            return None
        numerators.append(S(c))
    # find a better polynomial that defines the same field
    n = F.denominator()
    H = S([z * n**(d - i) for i, z in enumerate(F.list())])     # the zeros are n*theta
    polynomial, root = pari(H).polredabs(1) if d <= 8 else pari(H).polredbest(1)
    K = NumberField(S(polynomial), 'a')
    theta = K(S(root.lift())) / n
    denominator = F.derivative()(theta)
    return K, [Fj(theta) / denominator for Fj in numerators]
