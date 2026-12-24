r"""
Maps from modular curves to elliptic curves

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` whose determinants are all units, such that the
modular curve `X_G` has genus `g \geq 2`. Let `\omega` be a holomorphic differential on `X_G`
whose periods generate a lattice `L` of rank two in `\CC`. For example `\omega = f \, dq/q`,
where `f` is a newform with rational coefficients, see
:meth:`~modsym_gl2.differentials.HolomorphicDifferentials.decomposition`. Then `\CC/L` is an
elliptic curve `E` over `\QQ`, a quotient of the Jacobian of `X_G`. If `P_0` is a rational
point of `X_G`, then the map

.. MATH::

    \phi \colon X_G \to E, \quad P \mapsto \int_{P_0}^P \omega \bmod L,

is defined over `\QQ`. This file computes it on the canonical or hyperelliptic model of `X_G`,
see :meth:`~modsym_gl2.group.GammaG_class.canonical_model`: the image of a point `P` is `(U(P)
: V(P) : W(P))`, for three forms `U, V, W` of the same degree in the coordinates. The codomain
is the minimal model of `E`. So the pullback of its invariant differential `dx/(2y + a_1 x +
a_3)` is `c \omega` for a rational number `c`, see :meth:`EllipticCurveMap.differential`.

If `E(\QQ)` is finite, then every rational point of `X_G` is in the inverse image of one of
the points of `E(\QQ)`. So we can find all rational points of `X_G`, see
:meth:`EllipticCurveMap.rational_points`.

EXAMPLES:

The Jacobian of `X_0(37)` is isogenous to the product of the elliptic curves 37a1 and 37b1.
The newform of 37b1 belongs to the second part of the decomposition of the differentials::

    sage: from modsym_gl2.all import *
    sage: G = GammaG(Gamma0(37))
    sage: w, = G.holomorphic_differentials().decomposition()[1].basis()
    sage: w.q_expansion(5)
    q + q^3 - 2*q^4 + O(q^5)
    sage: phi = G.elliptic_curve_map(w); phi
    Map from the modular curve of Congruence Subgroup Gamma0(37) to Elliptic Curve defined by y^2 + y = x^3 + x^2 - 23*x - 50 over Rational Field
    sage: E = phi.codomain(); E.label()
    '37b1'
    sage: phi.degree(), phi.differential() == w
    (2, True)

The base point is the cusp at infinity, and its image is the origin::

    sage: P0 = phi.base_point(); P0
    (-1 : 0 : 1)
    sage: phi(P0)
    (0 : 1 : 0)

The group `E(\QQ)` has order three, so the rational points of `X_0(37)` are in the inverse
images of three points. There are four of them: the cusps `\infty = (-1 : 0 : 1)` and `0 =
(0 : 0 : 1)`, and two other points. The cusp `0` maps to a point of order three, the image of
the divisor class of `(0) - (\infty)`::

    sage: E.rank(), E.torsion_order()
    (0, 3)
    sage: points = phi.rational_points(); points
    [(-1 : -1 : 1), (-1 : 0 : 1), (0 : -1 : 1), (0 : 0 : 1)]
    sage: [phi(P) for P in points]
    [(8 : 18 : 1), (0 : 1 : 0), (0 : 1 : 0), (8 : 18 : 1)]

The map is the Abel-Jacobi map, followed by the projection to `\CC/L` and the elliptic
exponential of `E`::

    sage: A = G.abel_jacobi_map(100)
    sage: z = w.vector() * A([0, 0])
    sage: E.period_lattice().elliptic_exponential(z)  # abs tol 1e-25
    (8.0000000000000000000000000000 : 18.000000000000000000000000000 : 1.0000000000000000000000000000)

ALGORITHM:

*The elliptic curve.* Let `z_1, \ldots, z_{2g}` be the periods of `\omega` over the basis of
`H_1(X_G, \ZZ)` of :meth:`~modsym_gl2.group.GammaG_class.period_matrix`. With the LLL
algorithm we find a basis `\omega_1, \omega_2` of the lattice `L` that they generate, with
`\mathrm{Im}(\omega_1/\omega_2) > 0`, and the integral matrix `X` such that `(z_1, \ldots,
z_{2g}) = (\omega_1, \omega_2) X`. The Weierstrass function `\wp` of `L` satisfies `\wp'^2 =
4 \wp^3 - g_2 \wp - g_3`, where `g_2` and `g_3` are rational numbers. We recognize them, and
`z \mapsto (\wp(z), \wp'(z)/2)` is an isomorphism from `\CC/L` to the curve `y^2 = x^3 -
\frac{g_2}{4} x - \frac{g_3}{4}`, which maps `dz` to `dx/(2y)`. Then we change it to the
minimal model.

*The degree.* The map `\phi_*` from `H_1(X_G, \ZZ)` to `H_1(E, \ZZ) = \ZZ^2` is given by the
matrix `X`, and its adjoint `\phi^*` for the intersection pairings by `E^{-1} X^T J`, where `E`
is the intersection matrix of :func:`~modsym_gl2.periods.intersection_matrix`, and `J =
\left(\begin{smallmatrix} 0 & -1 \\ 1 & 0 \end{smallmatrix}\right)` is the intersection matrix
of the basis of `H_1(E, \ZZ)` whose periods are `\omega_1, \omega_2`. So `X E^{-1} X^T J` is
the degree of `\phi` times the identity.

*The forms.* Let `t` be the local parameter at `P_0` of
:meth:`~modsym_gl2.differentials.HolomorphicDifferentials.local_parameter`, and let `c \omega
= a(t) \, dt`. Near `P_0`, the image of the point with the parameter `t` is the point of the
formal group of `E` with the parameter `s(t) = \exp_E(\int_0^t a(t) \, dt)`, where `\exp_E` is
the inverse of the formal logarithm. So `x \circ \phi` and `y \circ \phi` are the Laurent
series `x(s(t))` and `y(s(t))`. We search forms `U, V, W` of degree `d` such that `U = xW`
and `V = yW`, and compare the coefficients of `t^{-3e}, \ldots, t^{n - 1}`, where `e - 1` is
the order of `\omega` at `P_0`. Since `W` must vanish on `3 \phi^*(O)`, it exists if the
degree `\delta` of the line bundle of the forms of degree `d` is at least `3m + g`, where `m`
is the degree of `\phi`, by the theorem of Riemann-Roch. We take the smallest such `d`, and `n
= \delta + 3m + 2g + 2`. This is a linear system of equations over `\QQ`.

*The proof.* The forms are checked exactly. The cubic equation of `E` holds for `U, V, W` on
`X_G`, and `W` is not zero on `X_G`, so `\psi = (U : V : W)` is a morphism from `X_G` to
`E`. It maps `P_0` to the origin, and the holomorphic differential `\psi^*(dx/(2y + a_1 x +
a_3)) - c \omega` vanishes at `P_0` to the order at least `n - \delta + 3e - 1 > 2g - 2`, so
it is zero. Two morphisms from `X_G` to `E` that map `P_0` to the origin and pull back the
invariant differential to the same differential are equal, so `\psi = \phi`. Only the
isomorphism between `E` and `\CC/L`, and the degree, depend on the numerical periods: the
period lattice of `E` must be `cL`, so `E` is not an elliptic curve that is only isogenous to
`\CC/L`. The rational points of :meth:`EllipticCurveMap.rational_points` do not depend on
them, since `\psi` is a morphism to `E` in any case.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.arith.misc import gcd, sigma
from sage.functions.other import ceil
from sage.matrix.constructor import matrix
from sage.misc.verbose import verbose
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField
from sage.schemes.elliptic_curves.constructor import EllipticCurve

from .abel_jacobi import _reduce
from .maps import MapToCurve, _integral_weighted
from .periods import intersection_matrix

# the precisions in bits that are tried for the periods
PRECISIONS = (128, 256)

# bits that may be lost in the computation of the periods and of g_2, g_3
LOST_BITS = 32


class EllipticCurveMap(MapToCurve):
    r"""
    The map `P \mapsto \int_{P_0}^P \omega` from a modular curve to an elliptic curve.

    See :mod:`modsym_gl2.elliptic_curve_map`. This class should not be used directly, use
    :meth:`~modsym_gl2.group.GammaG_class.elliptic_curve_map`.

    INPUT:

    - ``differential`` -- a holomorphic differential `\omega` on `X_G` whose periods generate
      a lattice of rank two, see
      :meth:`~modsym_gl2.group.GammaG_class.holomorphic_differentials`

    - ``base_point`` -- a rational point `P_0` of the model of `X_G`: a point of Sage, a
      closed point, or a list of coordinates (default: the cusp at infinity, if it is a
      rational point)

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.elliptic_curve_map import EllipticCurveMap
        sage: D = Gamma_sp_plus(11).holomorphic_differentials()
        sage: phi = EllipticCurveMap(D([1, 1])); phi
        Map from the modular curve of Congruence Subgroup Gamma_sp+(11) to Elliptic Curve defined by y^2 + y = x^3 - x^2 over Rational Field

    TESTS::

        sage: TestSuite(phi).run()
    """
    def __init__(self, differential, base_point=None):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.elliptic_curve_map import EllipticCurveMap
            sage: D = Gamma_sp_plus(11).holomorphic_differentials()
            sage: EllipticCurveMap(D([1, 1]), [1, 2])
            Traceback (most recent call last):
            ...
            ValueError: the point is not on the modular curve
            sage: EllipticCurveMap(D([1, 1]), [GF(7)(0), 0])
            Traceback (most recent call last):
            ...
            ValueError: the base point must be a rational point
        """
        D = differential.parent()
        group = D.group()
        R = self._set_domain(group, D._names)
        if base_point is None:
            base_point = group._heegner()._cusp_points()[0]
            if base_point.degree() != 1:
                raise ValueError("the cusp at infinity is not a rational point, so a rational "
                                 "base point must be given")
        P0 = self._coordinates(base_point)
        if P0[0].parent() is not QQ:
            raise ValueError("the base point must be a rational point")
        self._differential = differential
        self._base_point = P0
        tm = verbose(f"computing the map to an elliptic curve of {differential}")
        E, self._factor, self._degree = self._elliptic_curve()
        self._codomain = E
        self._target_hyperelliptic = False
        self._weights = [1, 1, 1]
        self._polynomials = [R(f) for f in _integral_weighted(self._forms(), self._weights)]
        verbose(f"computed the map of degree {self._degree} to {E}", tm)

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: G.elliptic_curve_map([1, -1])  # indirect doctest
            Map from the modular curve of Congruence Subgroup Gamma_sp+(11) to Elliptic Curve defined by y^2 + y = x^3 - x^2 - 7*x + 10 over Rational Field
        """
        return f"Map from the modular curve of {self._group} to {self._codomain}"

    def __eq__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: phi, psi = G.elliptic_curve_map([1, 1]), G.elliptic_curve_map([1, 1], [0, 0])
            sage: phi == loads(dumps(phi)), phi == psi, phi != psi
            (True, False, True)
        """
        return (isinstance(other, EllipticCurveMap) and self._group == other._group
                and self._differential == other._differential
                and self._base_point == other._base_point)

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: phi = Gamma_sp_plus(11).elliptic_curve_map([1, 1])
            sage: hash(phi) == hash(loads(dumps(phi)))
            True
        """
        return hash((EllipticCurveMap, self._group, tuple(self._base_point)))

    def codomain(self):
        r"""
        Return the elliptic curve, a minimal model.

        EXAMPLES:

        The optimal quotient of the Jacobian of `X_{\mathrm{sp}}^+(11)` in the isogeny class
        11a is the curve 11a3, not the optimal curve 11a1 of `X_0(11)`::

            sage: from modsym_gl2.all import *
            sage: E = Gamma_sp_plus(11).elliptic_curve_map([1, 1]).codomain(); E
            Elliptic Curve defined by y^2 + y = x^3 - x^2 over Rational Field
            sage: E.label()
            '11a3'
        """
        return self._codomain

    def base_point(self):
        r"""
        Return the base point `P_0`; its image is the origin.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: G.elliptic_curve_map([1, 1]).base_point()
            (1 : -1 : 0)
            sage: G.elliptic_curve_map([1, 1], [0, 0]).base_point()
            (0 : 0 : 1)
        """
        return self._curve(self._base_point)

    def differential(self):
        r"""
        Return the pullback of the invariant differential `dx/(2y + a_1 x + a_3)` of the
        elliptic curve.

        OUTPUT: the differential `c \omega`, where `\omega` is the differential of this map
        and `c` is a rational number

        EXAMPLES:

        The pullbacks of the invariant differentials are the differentials `f \, dq/q` of
        the newforms, up to sign::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: for V in G.holomorphic_differentials().decomposition():
            ....:     w, = V.basis()
            ....:     phi = G.elliptic_curve_map(w)
            ....:     print(phi.codomain().label(), w.vector(), phi.differential().q_expansion(4))
            11a3 (1, 1) -q + 2*q^2 + q^3 + O(q^4)
            121b1 (1, -1) q - q^3 + O(q^4)
        """
        return self._differential * self._factor

    def degree(self):
        r"""
        Return the degree of this map.

        EXAMPLES:

        The degree is the modular degree for `X_0(N)` and the optimal curves of conductor
        `N`::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(Gamma0(37))
            sage: [G.elliptic_curve_map(V.basis()[0]).degree() for V in G.holomorphic_differentials().decomposition()]
            [2, 2]
            sage: EllipticCurve('37a1').modular_degree(), EllipticCurve('37b1').modular_degree()
            (2, 2)
        """
        return self._degree

    def defining_polynomials(self):
        r"""
        Return the polynomials that define this map.

        OUTPUT: a list of three polynomials `U, V, W` of the same degree in the coordinates of
        the model of `X_G`. If `X_G` is hyperelliptic, then they are weighted homogeneous in
        `x, y, z`, with the weights `1, g + 1, 1`. The image of a point `P` is `(U(P) : V(P) :
        W(P))`.

        At some points all three polynomials are zero. Then the image is computed in another
        way, see :meth:`__call__`.

        EXAMPLES:

        The map from `X_{\mathrm{sp}}^+(11)` to 11a3::

            sage: from modsym_gl2.all import *
            sage: phi = Gamma_sp_plus(11).elliptic_curve_map([1, 1])
            sage: U, V, W = phi.defining_polynomials()
            sage: U.factor()
            (-x + z) * (x^3 - 2*x^2*z + 3*x*z^2 + y)
            sage: V
            3*x^3*z - 6*x^2*z^2 + 3*x*z^3 - z^4 + x*y - y*z
            sage: W
            -x^4 + 2*x^3*z - 2*x^2*z^2 + 2*x*z^3 - x*y + y*z

        They satisfy the equation of the elliptic curve on the model::

            sage: F = phi.codomain().defining_polynomial()(U, V, W)
            sage: F.parent().ideal(phi.domain().defining_polynomial()).reduce(F)
            0
        """
        return super().defining_polynomials()

    def __call__(self, P):
        r"""
        Return the image of a point.

        INPUT:

        - ``P`` -- a point of the model of `X_G`: a point of Sage, a closed point, or a list
          of coordinates. If the curve is hyperelliptic, then the coordinates are `x, y`, or
          `x, y, z` with the weights `1, g + 1, 1`.

        OUTPUT: a point of the elliptic curve over the field that contains the coordinates of
        ``P``, or over the field of ``P`` if it is a closed point

        The field can be a finite field whose characteristic does not divide the level of
        `G`. If the number of its elements is not a prime number, then some points are not
        supported, see the section *Evaluation* in :mod:`modsym_gl2.j_map`.

        EXAMPLES:

        The six rational points of `X_{\mathrm{sp}}^+(11)`, and the reductions modulo `7`::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: phi = G.elliptic_curve_map([1, 1])
            sage: points = G.rational_points(10)
            sage: [phi(P) for P in points]
            [(0 : 1 : 0), (1 : 0 : 1), (1 : 0 : 1), (0 : 1 : 0), (0 : -1 : 1), (0 : -1 : 1)]
            sage: [phi([GF(7)(a) for a in P]) for P in points]
            [(0 : 1 : 0), (1 : 0 : 1), (1 : 0 : 1), (0 : 1 : 0), (0 : 6 : 1), (0 : 6 : 1)]

        A Heegner point of degree two maps to a point over its field::

            sage: P, = G.heegner_points(-24); P
            {(a + 2 : -8*a - 12 : 1) | a^2 - 2 = 0}
            sage: phi(P)
            (1/2 : 1/4*a - 1/2 : 1)

        TESTS::

            sage: phi([1, 2, 3])
            Traceback (most recent call last):
            ...
            ValueError: the point is not on the modular curve
        """
        y = self._image(self._coordinates(P))
        K = y[0].parent()
        E = self._codomain if K is QQ else self._codomain.change_ring(K)
        return E(y)

    def inverse_image(self, Q):
        r"""
        Return the closed points of `X_G` that map to a point of the elliptic curve.

        INPUT:

        - ``Q`` -- a point of the elliptic curve whose coordinates are rational numbers or
          elements of a number field: a point of Sage, or a list of coordinates

        OUTPUT: a list of closed points of the model of `X_G`, sorted by their degrees. The
        sum of their degrees is at most the degree of the map times the degree of the field
        of ``Q``.

        See :meth:`~modsym_gl2.maps.MapToCurve.inverse_image` for the algorithm.

        EXAMPLES:

        The curve 121b1 has rank one, and `(4, 5)` is a generator of its group of rational
        points. Its inverse image is a point of degree two with `j = 0`::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: phi = G.elliptic_curve_map([1, -1])
            sage: E = phi.codomain(); E.gens()
            [(4 : 5 : 1)]
            sage: P, = phi.inverse_image(E.gens()[0]); P
            {(-1/2*a + 2 : 9/2*a - 16 : 1) | a^2 - a - 8 = 0}
            sage: G.j_map()(P)
            0
            sage: phi(P)
            (4 : 5 : 1)
        """
        return super().inverse_image(Q)

    def rational_points(self):
        r"""
        Return all rational points of the model of `X_G`, if the elliptic curve has rank zero.

        OUTPUT: the list of the rational points of the model of `X_G`, sorted as by
        :meth:`~modsym_gl2.group.GammaG_class.rational_points`

        ALGORITHM:

        The rational points of `X_G` are the rational points in the inverse images of the
        points of `E(\QQ)`, which is a finite group if the rank of `E` is zero. The rank
        is computed with :meth:`~sage.schemes.elliptic_curves.ell_rational_field.EllipticCurve_rational_field.rank`,
        which proves it. So the result is proved.

        EXAMPLES:

        The curve `X_{\mathrm{sp}}^+(11)` has exactly six rational points, since the curve
        11a3 has rank zero and five rational points::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: phi = G.elliptic_curve_map([1, 1])
            sage: phi.codomain().torsion_order()
            5
            sage: phi.rational_points()
            [(1 : -1 : 0), (1 : 0 : 0), (0 : -1 : 1), (0 : 0 : 1), (1 : -3 : 1), (1 : -1 : 1)]
            sage: phi.rational_points() == G.rational_points(10^4)
            True

        TESTS::

            sage: G.elliptic_curve_map([1, -1]).rational_points()
            Traceback (most recent call last):
            ...
            ValueError: the elliptic curve has positive rank
        """
        E = self._codomain
        if E.rank():
            raise ValueError("the elliptic curve has positive rank")
        points = set()
        for T in E.torsion_points():
            points.update(tuple(P.coordinates()) for P in self.inverse_image(T) if P.degree() == 1)
        if self._hyperelliptic:
            # the order of ratpoints: the points at infinity, and then the affine points
            # sorted by x and y
            return (sorted(self._curve(P) for P in points if not P[2])
                    + [self._curve(P) for P in sorted(P for P in points if P[2])])
        return sorted(self._curve(P) for P in points)

    ###########################################################################
    # the computation of the map
    ###########################################################################

    def _elliptic_curve(self):
        r"""
        Return the minimal model of the elliptic curve, the factor `c`, and the degree.

        See the section *Algorithm* in :mod:`modsym_gl2.elliptic_curve_map`.

        OUTPUT: a triple; the minimal model of `\CC/L`, where `L` is the lattice of the periods
        of `\omega`, the rational number `c` such that the pullback of its invariant
        differential is `c \omega`, and the degree of the map

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: phi = GammaG(Gamma0(37)).elliptic_curve_map([1, 2])
            sage: phi._elliptic_curve()
            (Elliptic Curve defined by y^2 + y = x^3 - x over Rational Field, 1, 2)

        TESTS::

            sage: GammaG(Gamma0(37)).elliptic_curve_map([1, 1])
            Traceback (most recent call last):
            ...
            ValueError: the periods of the differential do not generate a lattice of rank two
        """
        v = self._differential.vector()
        I = intersection_matrix(self._group).change_ring(QQ)
        J = matrix(ZZ, [[0, -1], [1, 0]])
        for prec in PRECISIONS:
            lattice = _lattice(list(v * self._group.period_matrix(prec)), prec)
            if lattice is None:
                continue
            w1, w2, X = lattice
            D = X * I.inverse() * X.transpose() * J
            m = D[0, 0]
            if D != m * D.parent().one() or m <= 0:
                raise ArithmeticError("the degree is not a positive integer, this is a bug")
            g2, g3 = (_rational(g, prec) for g in _invariants(w1, w2))
            if g2 is None or g3 is None or g2**3 == 27 * g3**2:
                continue
            E = EllipticCurve(QQ, [-g2 / 4, -g3 / 4])
            F = E.minimal_model()
            c = E.isomorphism_to(F).scaling_factor()
            # the lattice of F must be c*L
            u1, u2 = F.period_lattice().basis(prec)
            A = matrix([[u1.real(), u2.real()], [u1.imag(), u2.imag()]])
            B = A.solve_right(matrix([[(c * w).real() for w in (w1, w2)], [(c * w).imag() for w in (w1, w2)]]))
            Y = B.apply_map(lambda a: a.round())
            if max(abs(a) for a in (B - Y).list()) < 2.0**(-prec // 2) and abs(Y.det()) == 1:
                return F, c, ZZ(m)
        raise ValueError("the periods of the differential do not generate a lattice of rank two")

    def _monomials(self, d):
        r"""
        Return monomials of degree ``d`` that are a basis of the forms of degree ``d`` modulo
        those that are zero on the model.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: phi = Gamma_sp_plus(11).elliptic_curve_map([1, 1])
            sage: phi._monomials(3)
            [z^3, x*z^2, x^2*z, x^3, y]
            sage: phi = Gamma_sp(8).elliptic_curve_map([1, 0, 0])
            sage: len(phi._monomials(3)), len(phi._monomials(4))
            (10, 14)
        """
        S = self._equations[0].parent().change_ring(QQ)
        if self._hyperelliptic:
            x, y, z = S.gens()
            g = self._genus
            return ([x**i * z**(d - i) for i in range(d + 1)]
                    + [x**i * y * z**(d - g - 1 - i) for i in range(d - g)])
        return list(S.ideal([S(f) for f in self._equations]).normal_basis(d))

    def _forms(self):
        r"""
        Return the three forms that define this map.

        See the section *Algorithm* in :mod:`modsym_gl2.elliptic_curve_map`.

        OUTPUT: a list of three forms `U, V, W` of the same degree, with rational coefficients

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: phi = GammaG(Gamma0(37)).elliptic_curve_map([1, 0])
            sage: U, V, W = phi._forms()
            sage: E = phi.codomain()
            sage: F = E.defining_polynomial()(U, V, W)
            sage: F.parent().ideal(phi._equations).reduce(F)
            0
        """
        g, m = self._genus, self._degree
        A = self._differential.parent()
        P0 = self._base_point
        E = self._codomain
        # the degree of the line bundle of the forms of degree one
        bundle = 2 if self._hyperelliptic else 2*g - 2
        d = ceil((3*m + g) / bundle)
        n = d * bundle + 3*m + 2*g + 2
        # the order of w at P0 is at most 2g - 2, so e is at most 2g - 1
        N = n + 8*g + 4
        a = self._differential.expansion(P0, N)
        e = a.valuation() + 1
        F = E.formal_group()
        s = F.log(N + 1).revert()(self._factor * a.integral())
        x, y = F.x(N + 1)(s), F.y(N + 1)(s)
        if min(x.prec(), y.prec()) < n:
            raise ArithmeticError("the precision is too small, this is a bug")
        L = x.parent()
        monomials = self._monomials(d)
        values = [L(f(*A.local_coordinates(P0, N))) for f in monomials]
        indices = range(-3*e, n)
        zero = [0] * len(indices)

        def coefficients(f):
            return [f[i] for i in indices]

        M = matrix(QQ, [coefficients(f) + zero for f in values]
                   + [zero + coefficients(f) for f in values]
                   + [coefficients(-x * f) + coefficients(-y * f) for f in values])
        K = M.left_kernel().basis_matrix()
        if not K.nrows():
            raise ArithmeticError("the forms of the map could not be found, this is a bug")
        u = (K.denominator() * K).change_ring(ZZ).saturation().LLL()[0]
        k = len(monomials)
        U, V, W = (sum(c * f for c, f in zip(u[i*k:(i + 1)*k], monomials)) for i in range(3))
        h = gcd([U, V, W])
        U, V, W = U // h, V // h, W // h
        # the proof
        S = U.parent()
        I = S.ideal([S(f) for f in self._equations])
        if W in I or I.reduce(E.defining_polynomial()(U, V, W)):
            raise ArithmeticError("the equation of the elliptic curve does not hold, this is a bug")
        return [U, V, W]


def _lattice(periods, prec):
    r"""
    Return a basis of the lattice that is generated by some complex numbers, and their
    coordinates.

    INPUT:

    - ``periods`` -- a list of `n` complex numbers, whose errors are about `2^{-\mathrm{prec}}`

    - ``prec`` -- integer

    OUTPUT: ``None`` if the numbers do not seem to generate a lattice of rank two in `\CC`.
    Otherwise a triple ``(w1, w2, X)``: a basis `w_1, w_2` of the lattice such that
    `\mathrm{Im}(w_1/w_2) > 0`, and an integral matrix `X` with two rows such that the numbers
    are `(w_1, w_2) X`.

    ALGORITHM:

    We apply the LLL algorithm to the rows `(e_k, \lfloor 2^b z_k \rceil)`, where `e_k` is the
    `k`-th unit vector of `\ZZ^n` and the real and imaginary parts of `2^b z_k` are rounded.
    The first `n` columns of the result are a unimodular matrix `U`. If `L` has rank two, then
    the first `n - 2` rows of `U` are relations `\sum_k u_k z_k = 0`, and the other two give
    a basis: the last two columns of `U^{-1}` are the rows of `X`. The basis is reduced, so
    `X` has small entries.

    EXAMPLES::

        sage: from modsym_gl2.elliptic_curve_map import _lattice
        sage: C = ComplexField(100)
        sage: w1, w2 = C(1, 2), C(3, -1)
        sage: z = [w1 + w2, 2*w1 - w2, 3*w1 + w2]
        sage: u1, u2, X = _lattice(z, 100)
        sage: X
        [ 1 -1  1]
        [-1 -2 -3]
        sage: max(abs(a - b) for a, b in zip(vector([u1, u2]) * X, z)) < 1e-25
        True
        sage: (u1 / u2).imag() > 0
        True
        sage: _lattice([C(1), C(2).sqrt(), C(I)], 100) is None
        True
    """
    n = len(periods)
    R = RealField(prec)
    size = max(abs(z) for z in periods)
    bits = prec - LOST_BITS
    scale = R(2)**bits / size
    B = matrix(ZZ, n, n + 2)
    for k, z in enumerate(periods):
        B[k, k] = 1
        B[k, n] = (scale * z.real()).round()
        B[k, n + 1] = (scale * z.imag()).round()
    L = B.LLL()
    U = L.matrix_from_columns(range(n))
    for row in L.rows()[:n - 2]:
        u = sum(abs(c) for c in row[:n])
        if u > 2**(bits // 4) or abs(row[n]) > u or abs(row[n + 1]) > u:
            return None
    X = U.inverse().matrix_from_columns([n - 2, n - 1]).transpose().change_ring(ZZ)
    # The last two rows of U can have large entries, so we compute w1 and w2 from the
    # numbers, with the small rational coefficients of X^T (X X^T)^-1.
    Y = X.transpose() * (X * X.transpose()).inverse()
    w1, w2 = (sum(c * z for c, z in zip(column, periods)) for column in Y.columns())
    if not abs((w1 * w2.conjugate()).imag()) > R(2)**(-bits // 2) * abs(w1) * abs(w2):
        return None
    if (w1 / w2).imag() < 0:
        w1, w2 = w2, w1
        X = X.matrix_from_rows([1, 0])
    return w1, w2, X


def _invariants(w1, w2):
    r"""
    Return the invariants `g_2` and `g_3` of a lattice.

    INPUT:

    - ``w1``, ``w2`` -- complex numbers, a basis of the lattice with `\mathrm{Im}(w_1/w_2) > 0`

    OUTPUT: the complex numbers `g_2` and `g_3` such that `\wp'^2 = 4 \wp^3 - g_2 \wp - g_3`,
    where `\wp` is the Weierstrass function of the lattice

    ALGORITHM:

    We replace the basis by a basis `u_1, u_2` such that `\tau = u_1/u_2` is in the
    fundamental domain of `\SL_2(\ZZ)`. Then `g_2 = \frac{4 \pi^4}{3 u_2^4} E_4(\tau)` and
    `g_3 = \frac{8 \pi^6}{27 u_2^6} E_6(\tau)`, where `E_4 = 1 + 240 \sum_n \sigma_3(n) q^n`
    and `E_6 = 1 - 504 \sum_n \sigma_5(n) q^n` with `q = e^{2 \pi i \tau}`, and `|q| \leq
    e^{-\pi \sqrt{3}}`.

    EXAMPLES:

    The period lattice of the curve 121b1, `y^2 + y = x^3 - x^2 - 7x + 10`, where `g_2 =
    c_4/12` and `g_3 = c_6/216`. The basis of Sage has `\mathrm{Im}(w_2/w_1) > 0`::

        sage: from modsym_gl2.elliptic_curve_map import _invariants
        sage: E = EllipticCurve('121b1')
        sage: w1, w2 = E.period_lattice().basis(200)
        sage: g2, g3 = _invariants(w2, w1)
        sage: abs(g2 - E.c4() / 12) < 1e-50, abs(g3 - E.c6() / 216) < 1e-50
        (True, True)
        sage: g2, g3 = _invariants(w2 + 5*w1, 2*w2 + 11*w1)
        sage: abs(g2 - E.c4() / 12) < 1e-50, abs(g3 - E.c6() / 216) < 1e-50
        (True, True)
    """
    a, b, c, d = _reduce(w1 / w2)[0]
    # the basis (d w1 - b w2, -c w1 + a w2) has the quotient tau = gamma^-1 (w1/w2)
    u1, u2 = d * w1 - b * w2, -c * w1 + a * w2
    C = u2.parent()
    q = (2 * C.pi() * C.gen() * u1 / u2).exp()
    # |q| < 2^(-7.8), and sigma_5(n) < 2 n^5
    terms = C.prec() // 7 + 10
    E4 = 1 + 240 * sum(sigma(n, 3) * q**n for n in range(1, terms))
    E6 = 1 - 504 * sum(sigma(n, 5) * q**n for n in range(1, terms))
    pi = C.pi()
    return 4 * pi**4 / (3 * u2**4) * E4, 8 * pi**6 / (27 * u2**6) * E6


def _rational(z, prec):
    r"""
    Return the rational number that is equal to a complex number, up to the errors.

    INPUT:

    - ``z`` -- a complex number, whose relative error is about `2^{-\mathrm{prec}}`

    - ``prec`` -- integer

    OUTPUT: the rational number `r` with the smallest denominator `q` such that `|z - r|` is at
    most the error, if `q` is so small that there is no other one; otherwise ``None``

    EXAMPLES::

        sage: from modsym_gl2.elliptic_curve_map import _rational
        sage: C = ComplexField(128)
        sage: _rational(C(-4537/108), 128), _rational(C(-4537/108, 1e-20), 128)
        (-4537/108, None)
        sage: _rational(C(pi), 128) is None
        True
        sage: _rational(C(10^20 + 1) / 7, 128)
        100000000000000000001/7
    """
    R = RealField(prec)
    x, y = R(z.real()), R(z.imag())
    error = max(R(1), abs(x)) * R(2)**(LOST_BITS - prec)
    if abs(y) > error:
        return None
    r = x.nearby_rational(max_error=error)
    # two rational numbers with the denominators q and q' differ by at least 1/(q q'), so r is
    # the only one with a small denominator
    if 2 * error * r.denominator()**2 >= 1:
        return None
    return r
