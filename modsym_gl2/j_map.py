r"""
The map from a modular curve to the `j`-line

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` whose determinants are all units modulo `N`.
Every point of the modular curve `X_G` that is not a cusp belongs to an elliptic curve.
This file computes the map from `X_G` to the projective line that maps the point to the
`j`-invariant of this elliptic curve. It uses the models of :mod:`modsym_gl2.curve`.

EXAMPLES:

The modular curve `X_{S_4}(13)` has four rational points, see [BC2014]_. Three of them
belong to elliptic curves without complex multiplication::

    sage: from modsym_gl2.all import *
    sage: G = Gamma_S4(13)
    sage: j = G.j_map()
    sage: for P in Curve(G.canonical_model()).rational_points(bound=5):
    ....:     print(P, j(P))
    (-1 : -1 : 1) -160855552000/1594323
    (-1/2 : -2 : 1) 90616364985637924505590372621162077487104/197650497353702094308570556640625
    (0 : 1 : 0) 11225615440/1594323
    (1 : 1 : 0) 0

The modular curve `X_0(37)` is hyperelliptic. Two of its rational points are cusps, and
the other ones belong to elliptic curves that have isogenies of degree `37`::

    sage: G = GammaG(Gamma0(37))
    sage: j = G.j_map()
    sage: for P in G.hyperelliptic_model().rational_points(bound=10):
    ....:     print(P, j(P))
    (-1 : -1 : 1) -9317
    (-1 : 0 : 1) +Infinity
    (0 : -1 : 1) -162677523113838677
    (0 : 0 : 1) +Infinity

Some points of degree two on a modular curve of genus six::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: j = G.j_map()
    sage: for D in (-7, -8, -19, -28, -43):
    ....:     P, = G.heegner_points(D)
    ....:     print(P, j(P))
    {(0 : -a - 3 : -1 : 0 : a + 4 : 1) | a^2 - a - 19 = 0} -3375
    {(2 : 2 : 1/2*a - 1 : 1 : 0 : 0) | a^2 - 22 = 0} 8000
    {(1/2*a - 5 : 0 : 0 : 1/2*a - 4 : 1/2*a - 4 : 1) | a^2 - a - 52 = 0} -884736
    {(0 : a - 4 : -1 : 0 : a - 7 : 1) | a^2 - a - 19 = 0} 16581375
    {(-1/8*a - 21/8 : 0 : -1/4*a - 5/4 : -1/4*a - 9/4 : -1/4*a - 9/4 : 1) | a^2 - a - 118 = 0} -884736000

ALGORITHM:

Let `E_4 = 1 + 240q + \ldots` and `E_6 = 1 - 504q - \ldots` be the Eisenstein series of
weights four and six for the group `\SL_2(\ZZ)`. Then

.. MATH::

    j = \frac{1728 E_4^3}{E_4^3 - E_6^2}.

We write `E_4` and `E_6` as quotients of polynomials in the coordinates.

*Canonical models.* The coordinates are cusp forms `f_0, \ldots, f_{g - 1}` of weight two.
We look for homogeneous polynomials `A` and `B` of degrees `d + 2` and `d` such that

.. MATH::

    E_4 \cdot B(f_0, \ldots, f_{g - 1}) = A(f_0, \ldots, f_{g - 1}).

The Fourier expansions give linear equations for the coefficients of `A` and `B`. Which
degrees `d` are possible? Let `K` be a canonical divisor of `X_G`. Then the polynomials of
degree `d` give the sections of `dK`, and `E_4` is a meromorphic section of `2K`. It has
poles of order two at the cusps and of order one at the elliptic points, and no other
poles. Let `D` be the divisor of these poles. The possible denominators `B` are the
sections of `dK - D`. If the degree of this divisor is greater than `2g - 2`, then we know
the dimension of the space of its sections, by the theorem of Riemann and Roch. We choose
`d` such that this dimension is not too small. Then there are denominators `B` with small
coefficients, and the function :func:`short_relations` finds them.

For `E_6` we do the same. This is a meromorphic section of `3K`. It has poles of order three
at the cusps, of order one at the elliptic points of order two, and of order two at the
elliptic points of order three.

Both sides of the equation are sections of a divisor, `(d + 2)K + D` for `E_4` and `(d +
3)K + D` for `E_6`. If sufficiently many of their Fourier coefficients are equal, then they
are equal. So the formulas are proved.

*Hyperelliptic curves.* Here we use the divisor of the poles of the coordinate `x` instead
of `K`, see :class:`HyperellipticCoordinates`.

*Evaluation.* Let `E_4 = A_4/B_4` and `E_6 = A_6/B_6`. At a point, the `j`-invariant is
the quotient of the values of `1728 A_4^3 B_6^2` and `A_4^3 B_6^2 - A_6^2 B_4^3`. If both
values are zero, for example at the cusps and at the elliptic points, then we replace the
point by a nearby point. Its coordinates are power series in a local parameter, or `p`-adic
numbers if the field is finite with `p` elements. The leading terms of the two expressions
give the `j`-invariant, see :meth:`JMap._limit`.

REFERENCES:

.. [BC2014] B. Banwait, J. Cremona, *Tetrahedral elliptic curves and the local-global
   principle for isogenies*, Algebra & Number Theory 8 (2014), 1201--1229.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from itertools import accumulate
from random import Random

from sage.arith.misc import GCD as gcd
from sage.arith.misc import sigma
from sage.matrix.constructor import matrix
from sage.matrix.special import block_matrix
from sage.misc.cachefunc import cached_method
from sage.misc.verbose import verbose
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.fraction_field_element import FractionFieldElement
from sage.rings.infinity import infinity
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.power_series_ring import PowerSeriesRing
from sage.rings.rational_field import QQ
from sage.schemes.projective.projective_space import ProjectiveSpace
from sage.structure.sage_object import SageObject

from .curve import PRIME, PowerSeriesProducts, _integral_basis
from .heegner import ClosedPoint
from .modular_forms import CuspForms
from .verbose import quiet

# The degrees of the polynomials are chosen such that the vector space of the possible
# denominators has at least this dimension.
MIN_DIMENSION = 8


class MapFromModularCurve(SageObject):
    r"""
    Base class of the maps whose domain is a model of a modular curve.

    The model is the one that is returned by
    :meth:`~modsym_gl2.group.GammaG_class.canonical_model`, or by
    :meth:`~modsym_gl2.group.GammaG_class.hyperelliptic_model` if the curve is
    hyperelliptic. This class handles the points of the model. See :class:`JMap` and
    :class:`~modsym_gl2.maps.ModularCurveMap`.
    """
    def _set_domain(self, group, names):
        r"""
        Set the model of the modular curve and its equations.

        INPUT:

        - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`; its determinants must be
          all units, and its genus must be at least two

        - ``names`` -- string; the names of the coordinates, if the curve is not hyperelliptic

        OUTPUT: the polynomial ring over `\ZZ` that contains the equations of the model

        If the curve is hyperelliptic, then the coordinates are `x, y, z`, with the weights
        `1, g + 1, 1`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: j = GammaG(Gamma0(37)).j_map()
            sage: j._equations
            [x^6 + 3*x^5*z + 6*x^4*z^2 + 7*x^3*z^3 + 5*x^2*z^4 + 2*x*z^5 + y*z^3 + y^2]
            sage: j._linear, j._genus
            ([0, 2], 2)
        """
        self._group = group
        self._curve, self._transformation = group._model()
        self._hyperelliptic = hasattr(self._curve, 'hyperelliptic_polynomials')
        g = self._genus = self._transformation.nrows()
        if self._hyperelliptic:
            R = PolynomialRing(ZZ, 'x,y,z')
            x, y, z = R.gens()
            f, h = (R.sum(ZZ(c) * x**i * z**(n - i) for i, c in enumerate(p.list()))
                    for p, n in zip(self._curve.hyperelliptic_polynomials(), (2*g + 2, g + 1)))
            self._equations = [y**2 + h*y - f]
            # the numbers of the coordinates of weight one; the weight of y is g + 1
            self._linear = [0, 2]
        else:
            P = ProjectiveSpace(g - 1, QQ, names)
            self._curve = P.subscheme([f(*P.gens()) for f in self._curve.defining_polynomials()])
            R = P.coordinate_ring().change_ring(ZZ)
            self._equations = [R(f) for f in self._curve.defining_polynomials()]
            self._linear = list(range(g))
        return R

    def domain(self):
        r"""
        Return the model of the modular curve.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).j_map('x,y,z').domain()
            Closed subscheme of Projective Space of dimension 2 over Rational Field defined by:
            x^3*y - x*y^3 + 2*x^3*z - 2*x^2*y*z + 2*x*y^2*z - y^3*z + y^2*z^2 - x*z^3
            sage: Gamma_ns_plus(16).j_map().domain()
            Hyperelliptic Curve over Rational Field defined by y^2 = x^6 - 3*x^4 + x^2 + 1
        """
        return self._curve

    def _coordinates(self, P):
        r"""
        Return the coordinates of a point, as a list of elements of a field.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: j = Gamma_ns_plus(13).j_map()
            sage: j._coordinates([2, 2, 0])
            [2, 2, 0]
            sage: j._coordinates(Gamma_ns_plus(13).heegner_points(-20)[0])
            [a - 1, a - 1, 1]
            sage: GammaG(Gamma0(37)).j_map()._coordinates([-1, 0])
            [-1, 0, 1]

        TESTS::

            sage: for P in ([1, 2, 3], [0, 0, 0], [1, 1], [GF(13)(1), 1, 0]):
            ....:     try:
            ....:         j._coordinates(P)
            ....:     except ValueError as error:
            ....:         print(error)
            the point is not on the modular curve
            the point is not on the modular curve
            the point is not on the modular curve
            the characteristic of the field must not be 13
        """
        P = vector(P.coordinates() if isinstance(P, ClosedPoint) else list(P))
        K = P.base_ring().fraction_field()
        p = K.characteristic()
        if p and self._group.level() % p == 0:
            raise ValueError(f"the characteristic of the field must not be {p}")
        P = [K(x) for x in P]
        if self._hyperelliptic and len(P) == 2:
            P.append(K(1))
        if (len(P) != self._equations[0].parent().ngens() or not any(P[i] for i in self._linear)
                or any(f(*P) for f in self._equations)):
            raise ValueError("the point is not on the modular curve")
        return P

    def _nearby_point(self, P, prec):
        r"""
        Return the coordinates of a point that is close to a point.

        INPUT:

        - ``P`` -- list of elements of a field, the coordinates of a point; the characteristic
          of the field must be zero, or the number of its elements must be a prime number

        - ``prec`` -- positive integer

        OUTPUT: a list of coordinates. If the characteristic is zero, then they are power
        series in a local parameter `t`, modulo `t^n`, where `n` is ``prec``. If the field has
        `p` elements, then they are integers modulo `p^n`.

        ALGORITHM:

        One coordinate is constant. By the implicit function theorem, we can choose one of the
        other coordinates, and then the remaining ones are determined by the equations. We
        compute them with Newton's method.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: j = Gamma_ns_plus(13).j_map()
            sage: x = j._nearby_point(j._coordinates([1, 1, 0]), 4); x
            [1 + O(t^4), 1 + 1/2*t - 1/8*t^2 + 1/16*t^3 + O(t^4), t + O(t^4)]
            sage: j._equations[0](*x)
            O(t^4)
            sage: x = j._nearby_point(j._coordinates([GF(7)(1), 1, 0]), 4)
            sage: j._equations[0](*x), x[0].parent()
            (0, Ring of integers modulo 2401)
            sage: [c % 7 for c in x]
            [1, 1, 0]

        Points on a hyperelliptic curve::

            sage: j = Gamma_sp_plus(11).j_map()
            sage: x = j._nearby_point(j._coordinates([0, 0]), 4); x
            [-1/2*t + 1/16*t^3 + O(t^4), t + O(t^4), 1 + O(t^4)]
            sage: j._equations[0](*x)
            O(t^4)
            sage: x = j._nearby_point(j._coordinates([1, -1, 0]), 4); x
            [1 + O(t^4), -1 + t - t^2 + O(t^4), t + O(t^4)]
            sage: j._equations[0](*x)
            O(t^4)
        """
        K = P[0].parent()
        p = K.characteristic()
        if p and K.cardinality() != p:
            raise NotImplementedError("the number of elements of the field must be a prime number")
        variables = self._equations[0].parent().gens()
        constant = next(i for i in self._linear if P[i])
        others = [i for i in range(len(P)) if i != constant]
        J = matrix(K, [[f.derivative(variables[i])(*P) for i in others] for f in self._equations])
        rows, columns = J.pivot_rows(), J.pivots()
        if len(rows) != len(others) - 1:
            raise ValueError("the model of the modular curve is singular at this point")
        equations = [self._equations[i] for i in rows]
        dependent = [others[k] for k in columns]
        free, = set(others).difference(dependent)
        inverse = J.matrix_from_rows_and_columns(rows, columns).inverse()
        if p:
            R = Zmod(p**prec)
            x = [R(c.lift()) for c in P]
            x[free] += p * R.random_element()
            inverse = inverse.lift()
        else:
            R = PowerSeriesRing(K, 't', default_prec=prec)
            x = [R(c, prec) for c in P]
            x[free] += R.gen()
        inverse = inverse.change_ring(R)
        for _ in range(1, prec):
            error = inverse * vector(R, [f(*x) for f in equations])
            for i, c in zip(dependent, error):
                x[i] -= c
        return x


class JMap(MapFromModularCurve):
    r"""
    The map from a modular curve to the `j`-line.

    This class should not be used directly, use
    :meth:`~modsym_gl2.group.GammaG_class.j_map`.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`; its determinants must be
      all units, and its genus must be at least two

    - ``names`` -- string (default: ``'x'``); the names of the coordinates, if the curve is
      not hyperelliptic

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: j = Gamma_ns_plus(13).j_map(); j
        Map from the modular curve of Congruence Subgroup Gamma_ns+(13) to the j-line
        sage: j([1, 1, 0])
        -3375

    TESTS::

        sage: TestSuite(j).run()
        sage: TestSuite(Gamma_ns_plus(16).j_map()).run()
    """
    def __init__(self, group, names='x'):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import JMap
            sage: JMap(Gamma_ns_plus(11))
            Traceback (most recent call last):
            ...
            ValueError: the genus of the modular curve must be at least 2, it is 1
        """
        R = self._set_domain(group, names)
        g = self._genus
        tm = verbose("computing the j-map")
        # the degree of the divisor of a polynomial of degree one, and the degree of the
        # polynomials that belong to differentials
        degree, weight = (2, g - 1) if self._hyperelliptic else (2*g - 2, 1)
        # the number of poles of the Eisenstein series of weight 2*k
        even = group.to_even_subgroup()
        cusps, nu2, nu3 = even.ncusps(), even.nu2(), even.nu3()
        poles = {2: 2*cusps + nu2 + nu3, 3: 3*cusps + nu2 + 2*nu3}
        # The degree d of the denominator. The space of the possible denominators has
        # dimension
        #   n - (g - 1), where n = d*degree - poles[k],
        # if n > 2*g - 2.
        d = {k: (ZZ(poles[k] + g - 1 + max(g, MIN_DIMENSION)) / degree).ceil() for k in poles}
        # the degree of the numerator
        e = {k: d[k] + k*weight for k in poles}
        # We have to prove that two sections of a divisor of degree n = e*degree + poles[k]
        # are equal. It is sufficient that their first n + 1 coefficients in the local
        # parameter q_h are equal. These are the Fourier coefficients number e - k, ...,
        # e - k + n.
        prec = max(e[k] - k + e[k]*degree + poles[k] + 1 for k in poles)
        coordinates = HyperellipticCoordinates if self._hyperelliptic else CanonicalCoordinates
        verbose(f"computing the Fourier expansions of the coordinates to the precision {prec}", level=2)
        coordinates = coordinates(group, prec)
        self._quotients = []
        for k in poles:
            verbose(f"writing E_{2*k} as a quotient of polynomials of degrees {e[k]} and {d[k]}", level=2)
            self._quotients.append(coordinates.eisenstein_quotient(R, k, d[k], e[k]))
        verbose("computed the j-map", tm)

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(16).j_map()  # indirect doctest
            Map from the modular curve of Congruence Subgroup Gamma_ns+(16) to the j-line
        """
        return f"Map from the modular curve of {self._group} to the j-line"

    def __eq__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: j = Gamma_ns_plus(13).j_map()
            sage: j == loads(dumps(j)), j == Gamma_S4(13).j_map()
            (True, False)
        """
        return (isinstance(other, JMap) and self._group == other._group
                and self._quotients == other._quotients)

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).j_map() != Gamma_S4(13).j_map()
            True
        """
        return not self == other

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: j = Gamma_ns_plus(13).j_map()
            sage: hash(j) == hash(loads(dumps(j)))
            True
        """
        return hash((JMap, self._group))

    def degree(self):
        r"""
        Return the degree of this map.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(37)).j_map().degree()
            38
        """
        return self._group.projective_index()

    def eisenstein_series(self):
        r"""
        Return the Eisenstein series `E_4` and `E_6` as rational functions of the coordinates.

        They give the map `j = \frac{1728 E_4^3}{E_4^3 - E_6^2}`.

        OUTPUT:

        If the curve is not hyperelliptic, then the coordinates are cusp forms of weight two,
        see :meth:`~modsym_gl2.group.GammaG_class.canonical_model`. The result is `E_4` and
        `E_6`, as quotients of homogeneous polynomials in these cusp forms.

        If the curve is hyperelliptic, then the result is `\frac{E_4}{f_0^2}` and
        `\frac{E_6}{f_0^3}`, as quotients of polynomials in `x` and `y`. Here `f_0` is the first
        one of the cusp forms that are returned by
        :meth:`~modsym_gl2.group.GammaG_class.hyperelliptic_model`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp(8)
            sage: E4, E6 = G.j_map('x,y,z').eisenstein_series()
            sage: E4
            (232*x^8*y^2 + y^10 + 68*x^4*y^5*z + 16*x^8*z^2 - 60*y^8*z^2)/(x^2*y^6 + 4*x^6*y*z - 12*x^2*y^4*z^2)
            sage: E6
            (256*x^8*y^6 - y^14 + 2048*x^12*y*z + 508*x^4*y^9*z + 10528*x^8*y^4*z^2 - 260*y^12*z^2 - 256*x^8*z^6)/(4*x^11 - x^3*y^8 - 20*x^7*y^3*z + 28*x^3*y^6*z^2)

        The Fourier expansions. The cusp infinity has width `8`::

            sage: X, T = G.canonical_model(transformation=True)
            sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(30))
            sage: E4.numerator()(*f) / E4.denominator()(*f)
            1 + 240*q^8 + 2160*q^16 + 6720*q^24 + O(q^28)
            sage: E6.numerator()(*f) / E6.denominator()(*f)
            1 - 504*q^8 - 16632*q^16 - 122976*q^24 + O(q^28)

        A hyperelliptic curve::

            sage: G = GammaG(Gamma0(23))
            sage: C, T = G.hyperelliptic_model(transformation=True); C
            Hyperelliptic Curve over Rational Field defined by y^2 + (x^3 + x + 1)*y = -2*x^5 - 3*x^2 + 2*x - 2
            sage: E4, E6 = G.j_map().eisenstein_series()
            sage: E4
            x^4 - 820*x^3 + 46*x^2 - 528*x*y - 204*x + 240*y - 15
            sage: E6
            -x^6 - 23826*x^5 + 15621*x^4 - 12168*x^3*y + 2816*x^3 + 24840*x^2*y - 9891*x^2 - 7704*x*y + 13698*x + 1080*y - 7209

        The Fourier expansions::

            sage: f0, f1 = T * vector(CuspForms(G, 2).q_expansion_basis(8))
            sage: f, h = C.hyperelliptic_polynomials()
            sage: x = f1 / f0
            sage: y = (x.derivative().shift(1)/f0 - h(x)) / 2
            sage: f0^2 * E4.numerator()(x, y) / E4.denominator()(x, y)
            1 + 240*q + 2160*q^2 + 6720*q^3 + 17520*q^4 + 30240*q^5 + O(q^6)
            sage: f0^3 * E6.numerator()(x, y) / E6.denominator()(x, y)
            1 - 504*q - 16632*q^2 - 122976*q^3 - 532728*q^4 - 1575504*q^5 + O(q^6)
        """
        if self._hyperelliptic:
            R = PolynomialRing(QQ, 'x,y')
            x = [*R.gens(), R.one()]
        else:
            R = self._curve.ambient_space().coordinate_ring()
            x = R.gens()
        F = R.fraction_field()
        # do not change the coefficients, they are integers
        return tuple(FractionFieldElement(F, A(*x), B(*x), coerce=False, reduce=False)
                     for A, B in self._quotients)

    def __call__(self, P):
        r"""
        Return the `j`-invariant that belongs to a point.

        INPUT:

        - ``P`` -- a point of the modular curve: a point of Sage, a closed point, or a list of
          coordinates. If the curve is hyperelliptic, then the coordinates are `x, y`, or `x,
          y, z` with the weights `1, g + 1, 1`.

        OUTPUT: an element of the field that contains the coordinates, or ``+Infinity`` if the
        point is a cusp

        The field can be a finite field whose characteristic does not divide the level. If the
        number of its elements is not a prime number, then some points are not supported, see
        the section *Evaluation* in :mod:`modsym_gl2.j_map`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_ns_plus(13)
            sage: j = G.j_map()
            sage: X = G.canonical_model()
            sage: j(X([0, 1, 0])), j([0, 1, 0])
            (8000, 8000)

        The method ``heegner_points`` returns closed points. Their `j`-invariants are elements
        of the number fields that are generated by the coordinates::

            sage: P, = G.heegner_points(-20); P
            {(a - 1 : a - 1 : 1) | a^2 - a - 1 = 0}
            sage: j(P)
            565760*a + 349120
            sage: hilbert_class_polynomial(-20)(j(P))
            0

        Points on a hyperelliptic curve. Two of them are cusps::

            sage: j0 = GammaG(Gamma0(37)).j_map()
            sage: j0([-1, -1]), j0([-1, 0]), j0([0, 0, 1])
            (-9317, +Infinity, +Infinity)

        Points over a finite field::

            sage: X = G.canonical_model().change_ring(GF(7))
            sage: [j(P) for P in X.rational_points()]
            [1, 6, 6, 6, 6, 6, 5, 6, 6, 4, 6]

        TESTS::

            sage: j([1, 2, 3])
            Traceback (most recent call last):
            ...
            ValueError: the point is not on the modular curve

        Cusps over finite fields::

            sage: j0([GF(2)(-1), 0]), j0([GF(3)(-1), 0])
            (+Infinity, +Infinity)
            sage: j0([GF(4)(-1), 0])
            Traceback (most recent call last):
            ...
            NotImplementedError: the number of elements of the field must be a prime number
        """
        P = self._coordinates(P)
        x, y = self._fraction(P)
        prec = 2
        while not x and not y:
            prec *= 2
            x, y = self._limit(P, prec)
        return x / y if y else infinity

    def _fraction(self, P):
        r"""
        Return the numerator and the denominator of the `j`-invariant.

        INPUT:

        - ``P`` -- list of elements of a ring, the coordinates of a point

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: j = GammaG(Gamma0(37)).j_map()
            sage: x, y = j._fraction([-1, -1, 1])
            sage: x / y
            -9317

        For some points, both numbers are zero::

            sage: j._fraction([-1, 0, 1]), j._fraction([0, 0, 1])
            ((0, 0), (0, 0))
        """
        (A4, B4), (A6, B6) = ([f(*P) for f in quotient] for quotient in self._quotients)
        x = A4**3 * B6**2
        return 1728 * x, x - A6**2 * B4**3

    def _limit(self, P, prec):
        r"""
        Return two numbers whose quotient is the `j`-invariant, if the numerator and the
        denominator that are returned by :meth:`_fraction` are zero.

        INPUT:

        - ``P`` -- list of elements of a field, the coordinates of a point

        - ``prec`` -- positive integer

        OUTPUT: two elements of the field; if both are zero, then ``prec`` was too small

        ALGORITHM:

        We replace the point by a nearby point, see :meth:`_nearby_point`, and compute the
        leading terms of the numerator and of the denominator.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: j = GammaG(Gamma0(37)).j_map()
            sage: j._limit(j._coordinates([-1, 0]), 8)
            (5049445641855302592, 0)
            sage: x, y = j._limit(j._coordinates([0, -1]), 8)
            sage: x / y
            -162677523113838677
            sage: j._limit(j._coordinates([0, -1]), 2)
            (0, 0)
        """
        x, y = self._fraction(self._nearby_point(P, prec))
        K = P[0].parent()
        p = K.characteristic()
        if p:
            x, y = x.lift(), y.lift()
            v = min(x.valuation(p), y.valuation(p))
            return (K(x // p**v), K(y // p**v)) if v < prec else (K(0), K(0))
        v = min(x.valuation(), y.valuation())
        return (x[v], y[v]) if v < min(x.prec(), y.prec()) else (K(0), K(0))


class Coordinates:
    r"""
    The Fourier expansions of polynomials in the coordinates of a modular curve.

    This is the base class of :class:`CanonicalCoordinates` and
    :class:`HyperellipticCoordinates`. The Fourier expansions are represented by polynomials,
    see :class:`~modsym_gl2.curve.PowerSeriesProducts`.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`

    - ``prec`` -- positive integer; the precision of the Fourier expansions

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.j_map import Coordinates
        sage: Coordinates(GammaG(Gamma0(43)), 8)._forms
        [x^7 - x^5 - x^3 + x^2,
         -x^7 + x^6 - x^5 + x^4 - x^3 - x^2 + x,
         -x^7 - 3*x^6 + 3*x^5 - x^4 + x^3 + x^2]
    """
    def __init__(self, group, prec):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import Coordinates
            sage: C = Coordinates(Gamma_ns_plus(16), 20)
            sage: C._period, C._scale
            (16, 4)
        """
        T = group._model()[1]
        S = CuspForms(group, 2)
        A, N = _integral_basis(S, prec)
        self._period = int(S.period())
        # The cusp forms that belong to the rows of T. We multiply them by a constant, such
        # that their coefficients are integral.
        self._scale = T.denominator()
        self._series = PowerSeriesProducts((self._scale * T).change_ring(ZZ) * A, N)
        self._forms = list(self._series._products(1).values())

    def eisenstein_series(self, k):
        r"""
        Return the Fourier expansion of the Eisenstein series of weight ``2*k``.

        INPUT:

        - ``k`` -- `2` or `3`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import Coordinates
            sage: C = Coordinates(GammaG(Gamma0(43)), 5)
            sage: C.eisenstein_series(2), C.eisenstein_series(3)
            (17520*x^4 + 6720*x^3 + 2160*x^2 + 240*x + 1,
             -532728*x^4 - 122976*x^3 - 16632*x^2 - 504*x + 1)

        For the following group, the Fourier expansions are power series in `q^{1/7}`::

            sage: C = Coordinates(GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]]), 15)
            sage: C.eisenstein_series(2)
            2160*x^14 + 240*x^7 + 1
        """
        P = self._series
        coefficients = [ZZ(0)] * (P._phi * P._prec)
        coefficients[0] = ZZ(1)
        c = {2: 240, 3: -504}[k]
        for n in range(1, (P._prec - 1) // self._period + 1):
            coefficients[P._phi * self._period * n] = c * sigma(n, 2*k - 1)
        return P._pack(coefficients)

    def eisenstein_quotient(self, R, k, d, e):
        r"""
        Return polynomials whose quotient is an Eisenstein series.

        INPUT:

        - ``R`` -- a polynomial ring over `\ZZ`

        - ``k`` -- `2` or `3`; the weight of the Eisenstein series is ``2*k``

        - ``d``, ``e`` -- positive integers; the degrees of the denominator and of the
          numerator

        OUTPUT: the numerator and the denominator, two elements of ``R``

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import HyperellipticCoordinates
            sage: C = HyperellipticCoordinates(GammaG(Gamma0(22)), 50)
            sage: A, B = C.eisenstein_quotient(ZZ['x,y,z'], 2, 9, 11)
            sage: A
            121*x^6 + 122*x^5*z + 239*x^4*z^2 + 1564*x^3*z^3 + 2743*x^2*z^4 + 3402*x*z^5 - 255*z^6 + 120*x^3*y - 360*x^2*y*z - 1560*x*y*z^2 - 2040*y*z^3
            sage: B
            x^2*z^2 - 2*x*z^3 + z^4
        """
        multiply, unpack = self._series._multiply, self._series._unpack
        E = self.eisenstein_series(k)
        denominators, numerators = self.basis(d), self.basis(e)
        M = matrix(ZZ, [unpack(multiply(E, f)) for _, f in denominators]
                   + [unpack(f) for _, f in numerators])
        c = min(short_relations(M).rows(), key=lambda row: sum(x.nbits() for x in row)).list()
        n = len(denominators)
        B = R.sum(x * R.monomial(*m) for x, (m, _) in zip(c[:n], denominators))
        A = R.sum(x * R.monomial(*m) for x, (m, _) in zip(c[n:], numerators))
        # This is the relation E*B + A = 0, but the cusp forms were multiplied by a constant.
        A *= -self._scale**k
        C = gcd(A, B)
        if B.lc() < 0:
            C = -C
        return A // C, B // C


class CanonicalCoordinates(Coordinates):
    r"""
    The Fourier expansions of polynomials in the coordinates of a canonical model.

    The coordinates `x_0, \ldots, x_{g - 1}` are cusp forms of weight two.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`; the modular curve must not
      be hyperelliptic

    - ``prec`` -- positive integer; the precision of the Fourier expansions

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.j_map import CanonicalCoordinates
        sage: CanonicalCoordinates(GammaG(Gamma0(43)), 8).basis(1)
        [((1, 0, 0), x^7 - x^5 - x^3 + x^2),
         ((0, 1, 0), -x^7 + x^6 - x^5 + x^4 - x^3 - x^2 + x),
         ((0, 0, 1), -x^7 - 3*x^6 + 3*x^5 - x^4 + x^3 + x^2)]
    """
    def basis(self, d):
        r"""
        Return monomials of degree ``d`` that are a basis of the vector space of polynomials of
        degree ``d`` modulo those that are zero on the curve.

        OUTPUT: a list of pairs; the exponents of a monomial, and its Fourier expansion

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import CanonicalCoordinates
            sage: C = CanonicalCoordinates(Gamma_ns_plus(13), 60)
            sage: [len(C.basis(d)) for d in range(7)]
            [1, 3, 6, 10, 14, 18, 22]
            sage: [m for m, _ in C.basis(2)]
            [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
        """
        multiples, others = self._basis(d)
        return multiples + others

    @cached_method
    def _basis(self, d):
        r"""
        Return the elements of :meth:`basis` that are multiples of `x_0`, and the other ones.

        ALGORITHM:

        Let `B` be the basis in degree `d - 1`. The products of `x_0` and the elements of `B`
        are linearly independent. If an element of `B` is a multiple of `x_0`, then its products
        with the other variables are linear combinations of those products. So we only have to
        consider the products of the other variables and the other elements of `B`. We choose
        linearly independent ones, modulo a prime number.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import CanonicalCoordinates
            sage: C = CanonicalCoordinates(Gamma_ns_plus(13), 60)
            sage: for d in range(6):
            ....:     multiples, others = C._basis(d)
            ....:     print(len(multiples), [m for m, _ in others])
            0 [(0, 0, 0)]
            1 [(0, 1, 0), (0, 0, 1)]
            3 [(0, 2, 0), (0, 1, 1), (0, 0, 2)]
            6 [(0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)]
            10 [(0, 4, 0), (0, 3, 1), (0, 1, 3), (0, 0, 4)]
            14 [(0, 5, 0), (0, 4, 1), (0, 1, 4), (0, 0, 5)]
        """
        P = self._series
        (x0, f0), *variables = P._products(1).items()
        if d == 0:
            return [], [((0,) * len(x0), P._ring.one())]
        lower, candidates = self._basis(d - 1)
        multiples = [(tuple(a + b for a, b in zip(m, x0)), P._multiply(f, f0))
                     for m, f in lower + candidates]
        others = {}
        for x, f in variables:
            for m, h in candidates:
                e = tuple(a + b for a, b in zip(m, x))
                if e not in others:
                    others[e] = P._multiply(f, h)
        products = multiples + list(others.items())
        M = matrix(ZZ, [P._unpack(f) for _, f in products]).change_ring(GF(PRIME))
        return multiples, [products[i] for i in quiet(M.pivot_rows)() if i >= len(multiples)]


class HyperellipticCoordinates(Coordinates):
    r"""
    The Fourier expansions of polynomials in the coordinates of a hyperelliptic curve.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`; the modular curve must be
      hyperelliptic

    - ``prec`` -- positive integer; the precision of the Fourier expansions

    ALGORITHM:

    The coordinates `x, y, z` have the weights `1, g + 1, 1`. Let `D` be the divisor of the
    poles of `x/z`. Then the polynomials of weighted degree `d` give the sections of `dD`, and
    `(g - 1)D` is a canonical divisor.

    Let `f_0, \ldots, f_{g - 1}` be the cusp forms that belong to the differentials
    `\frac{x^i dx}{2y + h(x)}`. If the function `x` does not have a pole at the cusp infinity,
    then we use the Fourier expansions

    .. MATH::

        z = f_0, \qquad x = f_1.

    The form `f = f_0` has a zero of order one at infinity. If `x` has a pole, then we use

    .. MATH::

        z = f_{g - 2}, \qquad x = f_{g - 1},

    because now `f = f_{g - 1}` has a zero of order one. In both cases, `f^{g - 2} f_i = x^i
    z^{g - 1 - i}`. So the form `f^{k(g - 2)} E_{2k}` is a quotient of polynomials whose degrees
    differ by `k(g - 1)`. The coordinate `y` satisfies

    .. MATH::

        2y + h(x, z) = f^{g - 2} \left(z \cdot q \frac{dx}{dq} - x \cdot q \frac{dz}{dq}\right).

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.j_map import HyperellipticCoordinates
        sage: HyperellipticCoordinates(GammaG(Gamma0(37)), 8).basis(1)
        [((0, 0, 1), -2*x^7 - 4*x^4 + 2*x^3 + 2*x),
         ((1, 0, 0), 2*x^7 - 6*x^6 + 2*x^5 + 2*x^3 + 2*x^2 - 2*x)]
    """
    def __init__(self, group, prec):
        r"""
        TESTS:

        The Fourier expansions satisfy the equation of the curve::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import HyperellipticCoordinates
            sage: def value(C, p, d):
            ....:     return sum(ZZ(c) * f for c, f in zip(p.list(), C._monomials(d)))
            sage: for G in (Gamma_ns_plus(16), Gamma_sp_plus(11), GammaG(Gamma0(35)), GammaG(Gamma0(37)), GammaG(Gamma0(48))):
            ....:     C = HyperellipticCoordinates(G, 60)
            ....:     f, h = G.hyperelliptic_model().hyperelliptic_polynomials()
            ....:     f, h = value(C, f, 2*G.genus() + 2), value(C, h, G.genus() + 1)
            ....:     assert C._series._multiply(C._y, C._y + 2*h) == 4*f
        """
        super().__init__(group, prec)
        P = self._series
        g = self._genus = len(self._forms)
        self._form, self._z, self._x = self._forms[0], self._forms[0], self._forms[1]
        if self._form.valuation() >= 2*P._size:
            # the form f_0 has a zero of higher order at infinity
            self._form, self._z, self._x = self._forms[-1], self._forms[-2], self._forms[-1]
        dx, dz = (P._ring([(i // P._size) * c for i, c in enumerate(f.list())])
                  for f in (self._x, self._z))
        y = P._multiply(self._z, dx) - P._multiply(self._x, dz)
        for _ in range(g - 2):
            y = P._multiply(y, self._form)
        # The two sides of the equation for y have degrees g + 1 and g, but the cusp forms
        # were multiplied by a constant.
        y *= self._scale
        h = group._model()[0].hyperelliptic_polynomials()[1]
        # the Fourier expansion of 2*y
        self._y = y - sum(ZZ(c) * f for c, f in zip(h.list(), self._monomials(g + 1)))

    def _monomials(self, d):
        r"""
        Return the Fourier expansions of `z^d, x z^{d - 1}, \ldots, x^d`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import HyperellipticCoordinates
            sage: HyperellipticCoordinates(GammaG(Gamma0(37)), 6)._monomials(2)
            [-4*x^5 + 2*x^4 + x^2, 3*x^5 + x^3 - x^2, 2*x^5 - x^4 - 2*x^3 + x^2]
        """
        multiply, one = self._series._multiply, self._series._ring.one()
        x, z = (list(accumulate([f] * d, multiply, initial=one)) for f in (self._x, self._z))
        return [multiply(x[i], z[d - i]) for i in range(d + 1)]

    def basis(self, d):
        r"""
        Return the monomials `x^i z^{d - i}` and `x^i y z^{d - g - 1 - i}`.

        They are a basis of the vector space of polynomials of weighted degree ``d`` modulo
        those that are zero on the curve.

        OUTPUT: a list of pairs; the exponents of a monomial, and the Fourier expansion of two
        times this monomial

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import HyperellipticCoordinates
            sage: C = HyperellipticCoordinates(GammaG(Gamma0(37)), 8)
            sage: [m for m, _ in C.basis(4)]
            [(0, 0, 4), (1, 0, 3), (2, 0, 2), (3, 0, 1), (4, 0, 0), (0, 1, 1), (1, 1, 0)]
        """
        g = self._genus
        result = [((i, 0, d - i), 2*f) for i, f in enumerate(self._monomials(d))]
        if d > g:
            result += [((i, 1, d - g - 1 - i), self._series._multiply(self._y, f))
                       for i, f in enumerate(self._monomials(d - g - 1))]
        return result

    def eisenstein_series(self, k):
        r"""
        Return the Fourier expansion of `f^{k(g - 2)} E_{2k}`, where `E_{2k}` is the Eisenstein
        series of weight ``2*k``.

        INPUT:

        - ``k`` -- `2` or `3`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.j_map import HyperellipticCoordinates
            sage: HyperellipticCoordinates(GammaG(Gamma0(37)), 6).eisenstein_series(2)
            30240*x^5 + 17520*x^4 + 6720*x^3 + 2160*x^2 + 240*x + 1
            sage: HyperellipticCoordinates(GammaG(Gamma0(35)), 6).eisenstein_series(2)
            6720*x^5 + 2160*x^4 + 240*x^3 + x^2
        """
        result = super().eisenstein_series(k)
        for _ in range(k * (self._genus - 2)):
            result = self._series._multiply(result, self._form)
        return result


@quiet
def short_relations(A):
    r"""
    Return short integral vectors `v` such that `vA = 0`.

    INPUT:

    - ``A`` -- integral matrix whose rows are linearly dependent

    OUTPUT: an integral matrix whose rows are linearly independent and reduced by the LLL
    algorithm. Usually they generate all vectors `v`, but this is not guaranteed.

    ALGORITHM:

    Let `p` be a large prime number. Some rows of `A` are a basis modulo `p` of the space that
    is generated by all rows. The other rows are linear combinations of these rows, with
    rational coefficients. Let `X` be the matrix of the coefficients. We compute it modulo a
    power `p^k`, see [Dix1982]_. The vectors `v` are determined by their entries `u` that belong
    to the other rows, because the remaining entries are `-uX`. Let `S` be a random matrix with
    entries in `\{0, 1, -1\}`. If `v` is short, then `-uXS` is also short. So we apply the LLL
    algorithm to the lattice of all vectors `(u, w)` such that `w` is congruent to `-uXS` modulo
    `p^k`. If `k` is not large enough, then we try it again with a larger number.

    Usually there are only few linearly independent vectors `v`. Then this is much faster than
    the function :func:`~modsym_gl2.curve.integral_relations`.

    REFERENCES:

    .. [Dix1982] J. Dixon, *Exact solution of linear equations using p-adic expansions*, Numer.
       Math. 40 (1982), 137--141.

    EXAMPLES::

        sage: from modsym_gl2.j_map import short_relations
        sage: A = matrix(ZZ, [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
        sage: short_relations(A)
        [ 1 -1 -1  1]
        [ 0  1 -2  1]

    TESTS::

        sage: v = vector(ZZ, [(-1)^i * 10^(40 + i) + i^30 for i in range(10)])
        sage: A = matrix(v).right_kernel_matrix().transpose()
        sage: short_relations(A) in (matrix(v), -matrix(v))
        True
        sage: short_relations(identity_matrix(ZZ, 3))
        Traceback (most recent call last):
        ...
        ArithmeticError: there are no relations
    """
    p = PRIME
    F = GF(p)
    rows = A.change_ring(F).pivot_rows()
    columns = A.matrix_from_rows(rows).change_ring(F).pivots()
    others = [i for i in range(A.nrows()) if i not in rows]
    n, r = len(rows), len(others)
    m = max(r, 20)
    random = Random(0)
    S = matrix(ZZ, n, m, [random.randint(-1, 1) for _ in range(n * m)])
    B = A.matrix_from_rows_and_columns(rows, columns)
    inverse = B.change_ring(F).inverse()
    # the other rows are X*B + modulus*C
    X, C = matrix(ZZ, r, n), A.matrix_from_rows_and_columns(others, columns)
    modulus = ZZ(1)
    k = 5
    while r and k < 200:
        while modulus < p**k:
            D = (C.change_ring(F) * inverse).lift()
            X += modulus * D
            C = ((C - D*B) / p).change_ring(ZZ)
            modulus *= p
        L = block_matrix(ZZ, [[1, (-X*S) % modulus], [0, modulus]], subdivide=False).LLL()
        U = L.matrix_from_rows_and_columns(range(r), range(r))
        V = (-U*X).change_ring(Zmod(modulus)).lift_centered()
        relations = []
        for u, v in zip(U, V):
            relation = vector(ZZ, A.nrows(), dict(zip([*others, *rows], [*u, *v])), sparse=False)
            # this is quite certainly not a relation if the entries are not small
            if relation and relation.norm(infinity) < modulus >> 30 and not relation * A:
                relations.append(relation)
        if relations:
            return matrix(relations).LLL()
        k *= 2
    raise ArithmeticError("there are no relations")
