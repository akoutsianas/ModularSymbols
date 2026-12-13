r"""
Holomorphic differentials on modular curves

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` whose determinants are all units modulo `N`, such
that the modular curve `X_G` has genus `g \ge 2`. The holomorphic differentials on `X_G` are
the forms `f \, dq/q`, where `f` is a cusp form of weight two on `\Gamma_G`, and `q = q_h` is
the variable of the Fourier expansions, see
:meth:`~modsym_gl2.modular_forms.ModularFormsSpace_gammaG.q_expansion_basis`. This file writes
them as differential forms in the coordinates of the models of :mod:`modsym_gl2.curve`, it
decomposes them under the Hecke operators, and it computes their expansions at points, their
`p`-adic integrals in residue discs, and the bounds of the method of Chabauty and Coleman.

EXAMPLES:

The modular curve `X_{S_4}(13)` is a plane quartic `F(x, y, z) = 0`. Its differentials are
`L x^2 d(y/x) / C`, where `L` is a linear form and `C` is a multiple of `\partial F/\partial
z`. With the affine coordinates `u = y/x` and `v = z/x`, this is the classical formula
`L(1, u, v) \, du / F_z(1, u, v)`, up to a constant::

    sage: from modsym_gl2.all import *
    sage: D = Gamma_S4(13).holomorphic_differentials('x,y,z'); D
    Space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma_S4(13)
    sage: D.basis()
    [(13*x^3/(-x*y^2 + 2*y^3 + 8*x^2*z - 14*x*y*z + 18*y^2*z + 9*x*z^2 + 15*y*z^2 + 12*z^3)) d(y/x),
     (13*x^2*y/(-x*y^2 + 2*y^3 + 8*x^2*z - 14*x*y*z + 18*y^2*z + 9*x*z^2 + 15*y*z^2 + 12*z^3)) d(y/x),
     (13*x^2*z/(-x*y^2 + 2*y^3 + 8*x^2*z - 14*x*y*z + 18*y^2*z + 9*x*z^2 + 15*y*z^2 + 12*z^3)) d(y/x)]
    sage: F, = D.model().defining_polynomials()
    sage: x, y, z = F.parent().gens()
    sage: D.basis()[0].coefficient().denominator() == F.derivative(z)
    True

The zeros of the differential `L x^2 d(y/x) / C` are the points of the model where `L = 0`.
The method :meth:`~HolomorphicDifferential.polynomial` returns `L`. The differential that
vanishes at the rational points `(-1 : -1 : 1)` and `(0 : 1 : 0)`::

    sage: w = D([1, 0, 1]); w.polynomial()
    x + z
    sage: [w.polynomial()(*P) for P in [(-1, -1, 1), (0, 1, 0)]]
    [0, 0]

The coordinates are cusp forms `f_x, f_y, f_z`, and a differential `R \, dt` is `R(f_x, f_y,
f_z) \, \theta(t(f_x, f_y, f_z)) \, dq/q`, where `\theta = q \frac{d}{dq}`::

    sage: X, T = Gamma_S4(13).canonical_model(transformation=True)
    sage: f = T * vector(CuspForms(Gamma_S4(13), 2).q_expansion_basis(30))
    sage: q = f[0].parent().gen()
    sage: theta = lambda h: q * h.derivative()
    sage: w = D.basis()[1]
    sage: R, t = w.coefficient(), w.variable()
    sage: R(*f) * theta(t(*f)) == w.q_expansion(30) == f[1]
    True

The modular curve `X_0(37)` is hyperelliptic. The differentials are `P(x) dx/(2y + h(x))`,
where `P` is a polynomial of degree less than the genus::

    sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
    sage: D.model()
    Hyperelliptic Curve over Rational Field defined by y^2 + y = -x^6 - 3*x^5 - 6*x^4 - 7*x^3 - 5*x^2 - 2*x
    sage: D.basis()
    [(1/(2*y + 1)) d(x), (x/(2*y + 1)) d(x)]

The differentials of the newforms. The modular curve `X_{D_{10}}(11)` of :arxiv:`2501.17602`
has genus six. The newforms of its Jacobian `J` have analytic rank zero, except one, which has
analytic rank one. The differentials of the newforms of rank zero annihilate `J(\QQ)`, so
they are the differentials for the method of Chabauty and Coleman::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: D = G.holomorphic_differentials()
    sage: for V in D.decomposition():
    ....:     f = V.newform()
    ....:     print(f.level(), f.analytic_rank(), [w.polynomial() for w in V.basis()])
    121 0 [3*x0 - 2*x1 - 2*x3 - 3*x4 + x5]
    121 1 [x0]
    121 0 [x0 + 2*x2 - 3*x4 - x5]
    121 0 [3*x0 + 4*x1 + 6*x2 - 8*x3 - 2*x5]
    11 0 [x1 + x2 + x5, x0 - x1 + x2 + x5]

The Hecke operators act on the differentials::

    sage: D.hecke_matrix(2).charpoly().factor()
    (x - 2) * (x - 1) * x * (x + 1) * (x + 2)^2

Near a point `P`, a differential is `a(t) \, dt`, where `t` is a local parameter. The
expansion at the quadratic Heegner point of discriminant `-7` of the differential of the
newform of rank one::

    sage: P, = G.heegner_points(-7); P
    {(0 : -a - 3 : -1 : 0 : a + 4 : 1) | a^2 - a - 19 = 0}
    sage: D.local_parameter(P)
    x0/x5
    sage: w = D.decomposition()[1].basis()[0]; w.polynomial()
    x0
    sage: w.expansion(P, 4)
    (-1/14*a + 5/14)*t + (-12/343*a + 213/1372)*t^2 + (-8667/38416*a + 10805/9604)*t^3 + O(t^4)

The differentials of the newforms of rank zero annihilate `J(\QQ)`. Their reductions modulo a
prime number `p` bound the number of rational points in each residue disc, see
:meth:`~HolomorphicDifferentials.chabauty_bounds`. Modulo `7`, every residue disc contains at
most one rational point::

    sage: V = D.rank_zero_subspace(); V.dimension()
    5
    sage: bounds = V.chabauty_bounds(7)
    sage: len(bounds), set(bounds.values())
    (10, {1})

The method :meth:`~HolomorphicDifferentials.tiny_integrals` computes `p`-adic integrals
between two points in the same residue disc, and
:meth:`~HolomorphicDifferentials.expansion_matrix` the matrices of the method of Siksek for
points of higher degree.

ALGORITHM:

*Hyperelliptic models.* The equation `y^2 + h(x) y = f(x)` was chosen such that the
differentials are

.. MATH::

    f_i \frac{dq}{q} = \frac{x^i dx}{2y + h(x)}, \qquad i = 0, \ldots, g - 1,

where the cusp forms `f_i` are given by
:meth:`~modsym_gl2.group.GammaG_class.hyperelliptic_model`.

*Canonical models.* The coordinates `x_0, \ldots, x_{g - 1}` are cusp forms `f_0, \ldots,
f_{g - 1}`, see :meth:`~modsym_gl2.group.GammaG_class.canonical_model`. Let `\theta = q
\frac{d}{dq}` and `t = x_1/x_0`. Then

.. MATH::

    dt = \theta\left(\frac{f_1}{f_0}\right) \frac{dq}{q} = \frac{W}{f_0^2} \frac{dq}{q},
    \qquad W = f_0 \theta(f_1) - f_1 \theta(f_0).

Let `\omega_i = f_i \, dq/q`. Then `W (dq/q)^3 = \omega_0^2 \, d(\omega_1/\omega_0)`. This
is a holomorphic section of the third power of the canonical bundle: where `\omega_0` has a
zero of order `m > 0`, the function `\omega_1/\omega_0` has a pole of order at most `m`, so
its differential has a pole of order at most `m + 1 \le 2m`, and `\omega_0^2` has a zero of
order `2m`. By a theorem of Max Noether, the canonical model is projectively normal, so this
section is `C(\omega_0, \ldots, \omega_{g - 1})` for a homogeneous polynomial `C` of degree
three. Therefore `W = C(f_0, \ldots, f_{g - 1})`, and

.. MATH::

    f_i \frac{dq}{q} = \frac{x_i x_0^2}{C(x_0, \ldots, x_{g - 1})} \, d\left(\frac{x_1}{x_0}
    \right).

We find `C` by linear algebra on the Fourier expansions, as in :mod:`modsym_gl2.j_map`. It is
unique up to the cubic forms that vanish on the curve; we use the monomials of the basis of
:meth:`~modsym_gl2.j_map.CanonicalCoordinates.basis`. Both `W` and `C(f_0, \ldots, f_{g -
1})` belong to holomorphic sections of the third power of the canonical bundle, whose degree
is `6g - 6`. If the Fourier expansion of their difference is a multiple of `q^n`, then the
difference of the sections has a zero of order at least `n - 3` at the cusp infinity. So the
sections are equal if the coefficients of `q^0, \ldots, q^{6g - 3}` are equal. This proves
the formula.

If `g = 3`, then the model is a plane quartic `F = 0`, and `C` is a multiple of `\partial
F/\partial x_2`.

*Hecke operators.* Let `p` be a prime number that does not divide `N`. The matrix of `T_p`
on the differentials is `T H T^{-1}`, where `H` is the matrix of `T_p` on the cusp forms, and
the rows of `T` are the cusp forms `f_i`. The decomposition of the cuspidal modular symbols
of sign one gives the systems of Hecke eigenvalues and their newforms, see
:mod:`modsym_gl2.newform`. The differentials of a system of eigenvalues are annihilated by
`P(T_p)` for all `p`, where `P` is the product of the distinct irreducible factors of the
characteristic polynomial of `T_p` on the modular symbols with these eigenvalues. We
intersect these kernels for `p = 2, 3, 5, \ldots` until their dimensions are those of the
modular symbols.

The differentials of a newform `f` are the pullbacks of the differentials on the abelian
variety `A_f`, a quotient of the Jacobian `J` of `X_G`. If `A_f(\QQ)` is finite, for example
if `f` has analytic rank zero (see :mod:`modsym_gl2.mordell_weil`), then the `p`-adic
integrals of these differentials vanish on `J(\QQ)`: they annihilate `J(\QQ)`.

*Local expansions.* Near a point, one coordinate of the model is `1`, another one is `c + t`,
where `t` is the local parameter, and the other coordinates are power series in `t`, which
are computed with Newton's method. On a canonical model, let `x_a = 1` and `x_b = c + t`.
The argument above shows that the differentials are `x_i (x_a dx_b - x_b dx_a)/C_{ab}`,
where `C_{ab}` is a cubic form with `C_{ab}(f_0, \ldots, f_{g - 1}) = f_a \theta(f_b) - f_b
\theta(f_a)`. Since `x_a dx_b - x_b dx_a = dt`, they are `x_i(t) \, dt / C_{ab}(x(t))`, and
`C_{ab}(x(t))` is a unit in the ring of power series. Hyperelliptic models are similar, see
:meth:`~HolomorphicDifferentials._local_denominator`. If `p` does not divide `N`, then the
reductions of the differentials modulo `p` are computed in the same way, from the
reduction of `C_{ab}` modulo `p`, see :meth:`~HolomorphicDifferentials._reduced_cubic`.

REFERENCES:

.. [Col1985] R. F. Coleman, *Effective Chabauty*, Duke Math. J. 52 (1985), 765--770.

.. [MP2012] W. McCallum, B. Poonen, *The method of Chabauty and Coleman*, in: Explicit
   methods in number theory, Panoramas et Synthèses 36, Soc. Math. France, 2012, 99--117.

.. [Sik2009] S. Siksek, *Chabauty for symmetric powers of curves*, Algebra Number Theory 3
   (2009), 209--236.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.arith.misc import GCD as gcd
from sage.matrix.constructor import matrix
from sage.matrix.special import identity_matrix
from sage.misc.cachefunc import cached_method
from sage.misc.latex import latex
from sage.misc.timing import cputime
from sage.misc.verbose import verbose
from sage.modules.free_module import VectorSpace
from sage.modules.free_module_element import vector
from sage.rings.fast_arith import prime_range
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.fraction_field_element import FractionFieldElement
from sage.rings.infinity import infinity
from sage.rings.integer_ring import ZZ
from sage.rings.padics.factory import Qp
from sage.rings.padics.padic_generic import pAdicGeneric
from sage.rings.padics.precision_error import PrecisionError
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.power_series_ring import PowerSeriesRing
from sage.rings.rational_field import QQ
from sage.schemes.projective.projective_space import ProjectiveSpace
from sage.structure.sage_object import SageObject

from .heegner import ClosedPoint
from .j_map import CanonicalCoordinates
from .jacobian import closed_points
from .modular_forms import CuspForms
from .verbose import plural, quiet


class HolomorphicDifferentials(SageObject):
    r"""
    The space of holomorphic differentials on a modular curve.

    This class should not be used directly, use
    :meth:`~modsym_gl2.group.GammaG_class.holomorphic_differentials`. See
    :mod:`modsym_gl2.differentials`.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`; its determinants must be
      all units, and its genus must be at least two

    - ``names`` -- string (default: ``'x'``); the names of the coordinates, if the curve is
      not hyperelliptic

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: D = Gamma_ns_plus(13).holomorphic_differentials(); D
        Space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma_ns+(13)
        sage: D.basis()
        [(13*x0^3/(-2*x0^3 + 2*x0^2*x1 - 2*x0*x1^2 + x1^3 - 2*x1^2*x2 + 3*x0*x2^2)) d(x1/x0),
         (13*x0^2*x1/(-2*x0^3 + 2*x0^2*x1 - 2*x0*x1^2 + x1^3 - 2*x1^2*x2 + 3*x0*x2^2)) d(x1/x0),
         (13*x0^2*x2/(-2*x0^3 + 2*x0^2*x1 - 2*x0*x1^2 + x1^3 - 2*x1^2*x2 + 3*x0*x2^2)) d(x1/x0)]

    TESTS::

        sage: TestSuite(D).run()
        sage: TestSuite(D.basis()[0]).run()
        sage: TestSuite(GammaG(Gamma0(37)).holomorphic_differentials()).run()
        sage: Gamma_ns_plus(11).holomorphic_differentials()
        Traceback (most recent call last):
        ...
        ValueError: the genus of the modular curve must be at least 2, it is 1
    """
    def __init__(self, group, names='x'):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.differentials import HolomorphicDifferentials
            sage: D = HolomorphicDifferentials(Gamma_ns(11), 'a,b,c,d')
            sage: D.basis()[0]
            (11*a^3/(4*a^3 - 6*a^2*b + 9*a*b^2 - 5*b^3 + 12*a^2*c - 12*a*b*c + 10*b^2*c + 11*a*c^2 - 8*b*c^2 + 6*c^3 + 6*a*b*d - 3*a*d^2 + 5*b*d^2)) d(b/a)
        """
        X, T = group._model()
        g = T.nrows()
        self._group = group
        self._names = names
        self._transformation = T
        self._genus = g
        self._hyperelliptic = hasattr(X, 'hyperelliptic_polynomials')
        if self._hyperelliptic:
            self._curve = X
            R = self._ring = PolynomialRing(QQ, 'x,y')
            x, y = R.gens()
            h = X.hyperelliptic_polynomials()[1]
            self._variable = R.fraction_field()(x)
            self._denominator = 2*y + h(x)
            self._factor = R.one()
            self._monomials = [x**i for i in range(g)]
        else:
            P = ProjectiveSpace(g - 1, QQ, names)
            self._curve = P.subscheme([f(*P.gens()) for f in X.defining_polynomials()])
            R = self._ring = P.coordinate_ring()
            x = R.gens()
            # the differentials are x_i x_0^2 d(x_1/x_0) / (c C)
            c, C = self._cubic(0, 1)
            self._variable = x[1] / x[0]
            self._denominator = R(C)
            self._factor = ~c * x[0]**2
            self._monomials = list(x)

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials('x,y,z')
            sage: loads(dumps(D)) == D
            True
        """
        return HolomorphicDifferentials, (self._group, self._names)

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(16).holomorphic_differentials()  # indirect doctest
            Space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma_ns+(16)
        """
        return f"Space of holomorphic differentials on the modular curve of {self._group}"

    def __eq__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials()
            sage: D == Gamma_ns_plus(13).holomorphic_differentials('x,y,z')
            False
            sage: D == loads(dumps(D)), D == D.decomposition()[0]
            (True, False)
        """
        return (type(other) is type(self) and self._group == other._group
                and self._names == other._names)

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials()
            sage: D != Gamma_S4(13).holomorphic_differentials()
            True
        """
        return not self == other

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials()
            sage: hash(D) == hash(loads(dumps(D)))
            True
        """
        return hash((HolomorphicDifferentials, self._group, self._names))

    def group(self):
        r"""
        Return the group `G` of the modular curve `X_G`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).holomorphic_differentials().group()
            Congruence Subgroup Gamma_ns+(13)
        """
        return self.ambient()._group

    def model(self):
        r"""
        Return the model of the modular curve whose coordinates are used.

        It is the canonical model or the hyperelliptic model, see
        :meth:`~modsym_gl2.group.GammaG_class.canonical_model` and
        :meth:`~modsym_gl2.group.GammaG_class.hyperelliptic_model`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: Gamma_ns_plus(13).holomorphic_differentials('u,v,w').model()
            Closed subscheme of Projective Space of dimension 2 over Rational Field defined by:
              u^3*v - u*v^3 + 2*u^3*w - 2*u^2*v*w + 2*u*v^2*w - v^3*w + v^2*w^2 - u*w^3
            sage: Gamma_ns_plus(16).holomorphic_differentials().model()
            Hyperelliptic Curve over Rational Field defined by y^2 = x^6 - 3*x^4 + x^2 + 1
        """
        return self.ambient()._curve

    def ambient(self):
        r"""
        Return the space of all holomorphic differentials.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: D.ambient() is D, D.decomposition()[0].ambient() is D
            (True, True)
        """
        return self

    def is_ambient(self):
        r"""
        Return whether this is the space of all holomorphic differentials.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: D.is_ambient(), D.decomposition()[0].is_ambient()
            (True, False)
        """
        return self.ambient() is self

    def basis_matrix(self):
        r"""
        Return the matrix whose rows contain the coordinates of the basis.

        The coordinates are given with respect to the basis of the space of all holomorphic
        differentials, see :meth:`basis`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: D.basis_matrix()
            [1 0 0]
            [0 1 0]
            [0 0 1]
            sage: [V.basis_matrix() for V in D.decomposition()]
            [
                        [1 0 0]
            [ 0  1 -1], [0 1 1]
            ]
        """
        return identity_matrix(QQ, self._genus)

    def dimension(self):
        r"""
        Return the dimension of this space.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: D.dimension(), [V.dimension() for V in D.decomposition()]
            (3, [1, 2])
        """
        return self.basis_matrix().nrows()

    def basis(self):
        r"""
        Return a basis of this space.

        The basis of the space of all holomorphic differentials belongs to the coordinates of
        the model, see :mod:`modsym_gl2.differentials`:

        - if the model is canonical, then the element number `i` is `x_i x_0^2 d(x_1/x_0) /
          C(x_0, \ldots, x_{g - 1})`, where `C` is a homogeneous polynomial of degree three;

        - if the model is hyperelliptic, then the element number `i` is `x^i dx/(2y + h(x))`.

        In both cases it is `f_i \, dq/q`, where `f_i` is the cusp form that belongs to the row
        number `i` of the matrix returned by
        :meth:`~modsym_gl2.group.GammaG_class.canonical_model` or
        :meth:`~modsym_gl2.group.GammaG_class.hyperelliptic_model`.

        OUTPUT: a list of differentials

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(43)).holomorphic_differentials('x,y,z').basis()
            [(x^3/(3*x^3 + x*y^2 - y^3 + 4*x^2*z + 2*x*y*z - 2*y^2*z + 3*x*z^2 - 3*y*z^2)) d(y/x),
             (x^2*y/(3*x^3 + x*y^2 - y^3 + 4*x^2*z + 2*x*y*z - 2*y^2*z + 3*x*z^2 - 3*y*z^2)) d(y/x),
             (x^2*z/(3*x^3 + x*y^2 - y^3 + 4*x^2*z + 2*x*y*z - 2*y^2*z + 3*x*z^2 - 3*y*z^2)) d(y/x)]
            sage: Gamma_ns_plus(16).holomorphic_differentials().basis()
            [(1/(2*y)) d(x), (x/(2*y)) d(x)]
        """
        A = self.ambient()
        return [HolomorphicDifferential(A, v) for v in self.basis_matrix().rows()]

    def __call__(self, v):
        r"""
        Return the differential with the given coordinates.

        INPUT:

        - ``v`` -- a vector of rational numbers, the coordinates with respect to the basis of
          the space of all holomorphic differentials, or `0`, or a differential

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials('x,y,z')
            sage: D([1, 2, 0])
            ((x^3 + 2*x^2*y)/(3*x^3 + x*y^2 - y^3 + 4*x^2*z + 2*x*y*z - 2*y^2*z + 3*x*z^2 - 3*y*z^2)) d(y/x)
            sage: D(0)
            0
            sage: V = D.decomposition()[0]
            sage: V(D.basis()[0])
            Traceback (most recent call last):
            ...
            ValueError: the differential is not in this space
        """
        A = self.ambient()
        if isinstance(v, HolomorphicDifferential):
            if v.parent() != A:
                raise ValueError("the differential belongs to another modular curve")
            v = v.vector()
        elif not isinstance(v, (list, tuple)) and v == 0:
            v = [0] * A._genus
        w = HolomorphicDifferential(A, v)
        if w not in self:
            raise ValueError("the differential is not in this space")
        return w

    def __contains__(self, w):
        r"""
        Return whether a differential belongs to this space.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: V, W = D.decomposition()
            sage: V.basis()[0] in V, V.basis()[0] in W, V.basis()[0] in D
            (True, False, True)
            sage: 0 in V
            False
        """
        return (isinstance(w, HolomorphicDifferential) and w.parent() == self.ambient()
                and w.vector() in self.basis_matrix().row_space())

    @cached_method
    def _hecke_matrix(self, p):
        r"""
        Return the matrix of the Hecke operator `T_p` on the space of all differentials.

        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials()
            sage: D._hecke_matrix(2) is D._hecke_matrix(2)
            True
        """
        A = self.ambient()
        T = A._transformation
        return T * CuspForms(A._group, 2).hecke_matrix(p) * ~T

    def hecke_matrix(self, p):
        r"""
        Return the matrix of the Hecke operator `T_p` on this space.

        INPUT:

        - ``p`` -- a prime number that does not divide the level

        OUTPUT: a rational matrix; its row number `i` contains the coordinates of the image of
        the element number `i` of the basis, with respect to the basis

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials('x,y,z')
            sage: D.hecke_matrix(2)
            [ 0 -1  0]
            [ 0 -2  1]
            [-1  1  0]

        The trace of Frobenius::

            sage: C = Curve(D.model())
            sage: [p + 1 - D.hecke_matrix(p).trace() for p in (2, 3, 5)]
            [5, 6, 10]
            sage: [C.change_ring(GF(p)).count_points(1)[0] for p in (2, 3, 5)]
            [5, 6, 10]

        The matrix on a subspace::

            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: [V.hecke_matrix(2) for V in D.decomposition()]
            [
                  [0 1]
            [-2], [2 0]
            ]

        TESTS::

            sage: D.hecke_matrix(43)
            Traceback (most recent call last):
            ...
            ValueError: the Hecke operator T_43 is not defined, because 43 divides the level 43
        """
        B = self.basis_matrix()
        return B.solve_left(B * self.ambient()._hecke_matrix(p))

    @cached_method
    def _decomposition(self):
        r"""
        Return the decomposition of the space of all differentials.

        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: [V.dimension() for V in D._decomposition()]
            [1, 2, 3]
        """
        A = self.ambient()
        tm = verbose(f"decomposing the space of holomorphic differentials, of dimension {A._genus}")
        symbols = A._group._cuspidal_symbols().decomposition()
        spaces = [VectorSpace(QQ, A._genus)] * len(symbols)
        # The operators T_p with p up to the Hecke bound and the diamond operators separate
        # the systems of eigenvalues. We use only the operators T_p, but more of them.
        level = A._group.level()
        primes = (p for p in prime_range(4 * max(A._group.hecke_bound(), 10)) if level % p)
        while any(V.dimension() > S.dimension() for V, S in zip(spaces, symbols)):
            p = next(primes, None)
            if p is None:
                raise RuntimeError("the Hecke operators do not separate the systems of eigenvalues")
            verbose(f"using the Hecke operator T_{p}", level=2)
            H = A._hecke_matrix(p)
            for i, S in enumerate(symbols):
                if spaces[i].dimension() > S.dimension():
                    P = S.hecke_polynomial(p).radical()
                    spaces[i] = spaces[i].intersection(quiet(P(H).left_kernel)())
        result = [HolomorphicDifferentialsSubspace(A, _integral_basis(V.basis_matrix()), S)
                  for V, S in zip(spaces, symbols)]
        verbose(f"the space of holomorphic differentials is the direct sum of {plural(len(result), 'subspace')}", tm)
        return result

    def decomposition(self):
        r"""
        Return the decomposition of this space under the Hecke operators.

        OUTPUT: a list of subspaces. Each one belongs to a system of Hecke eigenvalues, up to
        conjugation; its dimension is the degree of the field of eigenvalues times the
        multiplicity. The method :meth:`newform` gives the newform with these eigenvalues.

        EXAMPLES:

        The modular curve `X_{\mathrm{ns}}^+(17)` has genus six. Its Jacobian is isogenous to
        a product of an elliptic curve and two abelian varieties of dimensions two and
        three::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: for V in D.decomposition():
            ....:     print(V.newform().level(), [w.polynomial() for w in V.basis()])
            289 [x1 + x2 - x4 + x5]
            289 [2*x0 + x2 + x3, x0 - 2*x1 - x3 - x4 + x5]
            289 [x2 - x5, x3 - x4, x1 - x4 - x5]

        A newform with multiplicity two::

            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: V = G.holomorphic_differentials().decomposition()[-1]; V
            Subspace of dimension 2 of the space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma_G(11) with G generated by [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]
            sage: V.newform()
            q - 2*q^2 - q^3 + 2*q^4 + q^5 + O(q^6)
            sage: V.hecke_matrix(2)
            [-2  0]
            [ 0 -2]
        """
        return [V for V in self.ambient()._decomposition()
                if V.basis_matrix().row_space().is_subspace(self.basis_matrix().row_space())]

    def newform(self, names='a', proof=True):
        r"""
        Return the newform that has the same Hecke eigenvalues as this space.

        This space must be isotypic, for example one of the subspaces returned by
        :meth:`decomposition`. See
        :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`.

        INPUT:

        - ``names`` -- string (default: ``'a'``); the name of the generator of the field of
          coefficients

        - ``proof`` -- boolean (default: ``True``); if it is ``False``, then only a few
          eigenvalues are compared

        EXAMPLES:

        The Jacobian of `X_{\mathrm{ns}}^+(13)` is simple::

            sage: from modsym_gl2.all import *
            sage: f = Gamma_ns_plus(13).holomorphic_differentials().newform(); f
            q + a*q^2 + (-a^2 - 2*a)*q^3 + (a^2 - 2)*q^4 + (a^2 + 2*a - 2)*q^5 + O(q^6)
            sage: f.level()
            169
        """
        return self.ambient()._group._cuspidal_symbols().newform(names, proof)

    def span(self, differentials):
        r"""
        Return the subspace that is spanned by some differentials.

        INPUT:

        - ``differentials`` -- a list of differentials in this space, or of their coordinates
          with respect to the basis of the space of all differentials

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: V = D.span([D.basis()[1], [0, 0, 2]]); V
            Subspace of dimension 2 of the space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma0(43)
            sage: V.basis_matrix()
            [0 1 0]
            [0 0 1]

        TESTS::

            sage: V.span([[0, 1, 0]]).basis_matrix()
            [0 1 0]
            sage: V.span([]).dimension()
            0
            sage: V.span([[1, 0, 0]])
            Traceback (most recent call last):
            ...
            ValueError: the differentials do not belong to this space
            sage: V.span([[0, 1, 0]]).newform()
            Traceback (most recent call last):
            ...
            ValueError: this space is not one of the spaces of the decomposition
        """
        A = self.ambient()
        rows = [A(w).vector() for w in differentials]
        if any(A(v) not in self for v in rows):
            raise ValueError("the differentials do not belong to this space")
        B = matrix(QQ, len(rows), A._genus, rows).row_space().basis_matrix()
        return HolomorphicDifferentialsSubspace(A, _integral_basis(B) if B.nrows() else B, None)

    @cached_method
    def rank_zero_subspace(self):
        r"""
        Return the subspace that is spanned by the differentials of the newforms of analytic
        rank zero.

        These differentials annihilate `J(\QQ)`, where `J` is the Jacobian of the modular
        curve, see :mod:`modsym_gl2.differentials`. So they are the differentials for the
        method of Chabauty and Coleman, see :meth:`chabauty_bounds`.

        EXAMPLES:

        One newform of the Jacobian of `X_{D_{10}}(11)` has analytic rank one, the others have
        analytic rank zero::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: V = G.holomorphic_differentials().rank_zero_subspace(); V
            Subspace of dimension 5 of the space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma_G(11) with G generated by [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]
            sage: [w.polynomial() for w in V.basis()]
            [x2 - x5, x4 + x5, x1 - x3, x1 + x2 - x4, x0 + x2 - x3 - x4]

        TESTS::

            sage: Gamma_ns_plus(13).holomorphic_differentials().rank_zero_subspace().dimension()
            0
        """
        tm = verbose("computing the differentials of the newforms of analytic rank zero")
        result = self.span([w for V in self.decomposition() if V.newform().analytic_rank() == 0
                            for w in V.basis()])
        verbose(f"the differentials of the newforms of analytic rank zero span a space of dimension "
                f"{result.dimension()}", tm)
        return result

    ###########################################################################
    # local expansions
    ###########################################################################

    @cached_method
    def _local_model(self):
        r"""
        Return the equations of the model, the weights of the coordinates, and the
        polynomials that belong to the basis.

        OUTPUT: a tuple ``(equations, weights, monomials)`` of lists. The equations are
        homogeneous polynomials with integral coefficients. If the model is hyperelliptic,
        then the coordinates are `x, y, z`, with the weights `1, g + 1, 1`, and ``monomials``
        are the polynomials `m_i = x^i z^{g - 1 - i}`. Otherwise the coordinates have the
        weight one, and `m_i = x_i`. In a chart of the model, the differentials of the basis
        are `\kappa m_i \, dt/D`, see :meth:`_local_denominator`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(37)).holomorphic_differentials()._local_model()
            ([x^6 + 3*x^5*z + 6*x^4*z^2 + 7*x^3*z^3 + 5*x^2*z^4 + 2*x*z^5 + y*z^3 + y^2],
             [1, 3, 1],
             [z, x])
            sage: Gamma_ns_plus(13).holomorphic_differentials('x,y,z')._local_model()
            ([x^3*y - x*y^3 + 2*x^3*z - 2*x^2*y*z + 2*x*y^2*z - y^3*z + y^2*z^2 - x*z^3],
             [1, 1, 1],
             [x, y, z])
        """
        A = self.ambient()
        g = A._genus
        if A._hyperelliptic:
            R = PolynomialRing(ZZ, 'x,y,z')
            x, y, z = R.gens()
            f, h = (R.sum(ZZ(c) * x**i * z**(n - i) for i, c in enumerate(P.list()))
                    for P, n in zip(A._curve.hyperelliptic_polynomials(), (2*g + 2, g + 1)))
            return [y**2 + h*y - f], [1, g + 1, 1], [x**i * z**(g - 1 - i) for i in range(g)]
        R = A._ring.change_ring(ZZ)
        return [R(f) for f in A._curve.defining_polynomials()], [1] * g, list(R.gens())

    @cached_method
    def _cubic_data(self):
        r"""
        Return the data that are needed for the cubic forms of :meth:`_cubic`.

        OUTPUT: a tuple ``(coordinates, monomials, M)``: the Fourier expansions of the
        coordinates of the canonical model (an instance of
        :class:`~modsym_gl2.j_map.CanonicalCoordinates`), a list of monomials of degree three
        whose Fourier expansions are a basis, and the matrix of these Fourier expansions

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials()
            sage: coordinates, monomials, M = D._cubic_data()
            sage: len(monomials), M.rank()
            (10, 10)
        """
        A = self.ambient()
        # the first 6*g - 2 Fourier coefficients prove the formula of the differentials
        coordinates = CanonicalCoordinates(A._group, 6*A._genus - 2)
        P = coordinates._series
        monomials = coordinates.basis(3)
        M = matrix(QQ, [P._unpack(f) for _, f in monomials])
        return coordinates, monomials, M

    @cached_method
    def _cubic(self, a, b):
        r"""
        Return the cubic form `C_{ab}` of the differentials on a canonical model.

        The differentials are `x_i (x_a dx_b - x_b dx_a)/C_{ab}(x_0, \ldots, x_{g - 1})`, see
        :mod:`modsym_gl2.differentials`. The model must not be hyperelliptic.

        INPUT:

        - ``a``, ``b`` -- distinct integers in `\{0, \ldots, g - 1\}`

        OUTPUT: a pair ``(c, C)``, where `c` is a positive rational number and `C` is a
        homogeneous polynomial of degree three with coprime integral coefficients, such
        that `C_{ab} = c C`

        EXAMPLES:

        The modular curve `X_{\mathrm{ns}}^+(13)` is a plane quartic `F = 0`, and `C_{01}` is
        a multiple of `\partial F/\partial z`::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials('x,y,z')
            sage: c, C = D._cubic(0, 1); c, C
            (1/13, -2*x^3 + 2*x^2*y - 2*x*y^2 + y^3 - 2*y^2*z + 3*x*z^2)
            sage: F, = D._local_model()[0]
            sage: C == -F.derivative(F.parent().gen(2))
            True

        The formula `C_{ab}(f_0, \ldots, f_{g - 1}) = f_a \theta(f_b) - f_b \theta(f_a)`::

            sage: G = Gamma_ns(11)
            sage: D = G.holomorphic_differentials()
            sage: X, T = G.canonical_model(transformation=True)
            sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(50))
            sage: q = f[0].parent().gen()
            sage: theta = lambda h: q * h.derivative()
            sage: all(prod(D._cubic(a, b)) (*f) == f[a] * theta(f[b]) - f[b] * theta(f[a])
            ....:     for a in range(4) for b in range(4) if a != b)
            True
        """
        coordinates, monomials, M = self._cubic_data()
        P = coordinates._series
        fa, fb = coordinates._forms[a], coordinates._forms[b]
        W = P._multiply(fa, _theta(P, fb)) - P._multiply(fb, _theta(P, fa))
        try:
            c = M.solve_left(vector(QQ, P._unpack(W)))
        except ValueError:
            raise RuntimeError("the differentials could not be computed")
        # The cusp forms were multiplied by a constant s, so W was multiplied by s^2, and the
        # monomials by s^3.
        R = self.ambient()._ring
        C = coordinates._scale * R.sum(e * R.monomial(*m) for e, (m, _) in zip(c, monomials))
        c = gcd(C.coefficients())
        return c, (~c * C).change_ring(ZZ)

    @cached_method
    def _reduced_cubic(self, a, b, p):
        r"""
        Return a cubic form of the differentials on a canonical model that does not vanish on
        the reduction of the model modulo `p`.

        INPUT:

        - ``a``, ``b`` -- distinct integers in `\{0, \ldots, g - 1\}`

        - ``p`` -- prime number; the model must have good reduction at `p`

        OUTPUT: a pair ``(c, C)`` as in :meth:`_cubic`, but `C` has integral coefficients, and
        its reduction modulo `p` does not vanish on the reduction of the model. The cubic form
        `cC` is equal to `C_{ab}` on the curve.

        ALGORITHM:

        Let `C_{ab} = c C` as in :meth:`_cubic`. If the reduction of `C` vanishes on the
        reduction of the model, then `C` is congruent modulo `p` to a combination of the
        equations of the model, and we replace `C` by the difference, divided by `p`.

        EXAMPLES:

        The reduction of `C_{01}` modulo `3` vanishes on the modular curve `X_{D_{10}}(11)`::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: D = G.holomorphic_differentials()
            sage: D._cubic(0, 1)[0], D._reduced_cubic(0, 1, 3)[0], D._reduced_cubic(0, 1, 5)[0]
            (1/33, 1/11, 1/33)
        """
        equations = self._local_model()[0]
        R = equations[0].parent()
        S = R.change_ring(GF(p))
        ideal = S.ideal([S(f) for f in equations])
        c, C = self._cubic(a, b)
        while S(C) in ideal:
            u = S(C).lift(ideal)
            C -= R.sum(R(h.map_coefficients(ZZ, ZZ)) * f for h, f in zip(u, equations))
            C = C.map_coefficients(lambda e: ZZ(e / p))
            c *= p
        return c, C

    @cached_method
    def _check_prime(self, p):
        r"""
        Check that the model has good reduction at a prime number.

        INPUT:

        - ``p`` -- an odd prime number that does not divide the level

        OUTPUT: ``p`` as an integer; an error is raised if `p` is not such a prime number, or
        if the model does not have good reduction at `p`

        ALGORITHM:

        A hyperelliptic model `y^2 + h(x) y = f(x)` has good reduction at `p` if `f` and
        `h` have `p`-integral coefficients, and `4f + h^2` is squarefree of degree at least
        `2g + 1` modulo `p`.

        The modular curve has good reduction at `p`. Let `\Lambda` be the module of the
        holomorphic differentials over `\ZZ_p`. The coordinates of a canonical model are
        Fourier expansions; if a multiple of them is a basis of `\Lambda`, then they give a
        morphism from the smooth model over `\ZZ_p` to the projective space, which is the
        canonical map on both fibers. By the `q`-expansion principle, this is the case if a
        multiple of their Fourier expansions has integral coefficients and is linearly
        independent modulo `p`. If moreover the reductions of the equations of the model
        define a curve whose Hilbert polynomial is `(2g - 2)t + 1 - g`, then this curve is
        the image of the special fiber.

        The special fiber is smooth if it is not hyperelliptic. Otherwise the curve that is
        defined by the equations is singular at all points, and an error is raised at the
        first point that is used, see :meth:`_chart`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]).holomorphic_differentials()
            sage: D._check_prime(3)
            3

        TESTS::

            sage: for p in [2, 9, 11]:
            ....:     try:
            ....:         D._check_prime(p)
            ....:     except ValueError as error:
            ....:         print(error)
            2 must be an odd prime number that does not divide the level 11
            9 must be an odd prime number that does not divide the level 11
            11 must be an odd prime number that does not divide the level 11
        """
        A = self.ambient()
        p = ZZ(p)
        N = A._group.level()
        if p == 2 or not p.is_prime() or p.divides(N):
            raise ValueError(f"{p} must be an odd prime number that does not divide the level {N}")
        error = ValueError(f"the model of the modular curve does not have good reduction at {p}")
        F = GF(p)
        g = A._genus
        if A._hyperelliptic:
            f, h = A._curve.hyperelliptic_polynomials()
            if p.divides(f.denominator()) or p.divides(h.denominator()):
                raise error
            f = 4*f + h**2
            f = f.change_ring(F)
            if f.degree() < 2*g + 1 or not f.is_squarefree():
                raise error
            return p
        coordinates = A._cubic_data()[0]
        M = matrix(QQ, [coordinates._series._unpack(f) for f in coordinates._forms])
        v = min(c.valuation(p) for c in M.list() if c)
        if (p**-v * M).change_ring(F).rank() < g:
            raise error
        equations = A._local_model()[0]
        S = equations[0].parent().change_ring(F)
        H = S.ideal([S(f) for f in equations]).hilbert_polynomial()
        if H != (2*g - 2) * H.parent().gen() + 1 - g:
            raise error
        return p

    def _coordinates(self, P):
        r"""
        Return the coordinates of a point, as a list of elements of a field.

        INPUT:

        - ``P`` -- a point of the model: a closed point, a point of the model over a field, or
          a list of coordinates; if the model is hyperelliptic `y^2 + h(x) y = f(x)`, then
          the coordinates are `x, y, z` with the weights `1, g + 1, 1`, or `x, y` for an
          affine point

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: D._coordinates([0, -1])
            [0, -1, 1]
            sage: D._coordinates(D.model()(-1, 0))
            [-1, 0, 1]
            sage: P, = Gamma_ns_plus(13).heegner_points(-20)
            sage: Gamma_ns_plus(13).holomorphic_differentials()._coordinates(P)
            [a - 1, a - 1, 1]

        TESTS::

            sage: for P in ([1, 2], [0, 0, 0], [0, 1, 0], [GF(37)(0), 0]):
            ....:     try:
            ....:         D._coordinates(P)
            ....:     except ValueError as error:
            ....:         print(error)
            the point is not on the model of the modular curve
            the point is not on the model of the modular curve
            the point is not on the model of the modular curve
            the characteristic of the field must not divide the level 37
        """
        A = self.ambient()
        P = vector(P.coordinates() if isinstance(P, ClosedPoint) else list(P))
        K = P.base_ring().fraction_field()
        p = K.characteristic()
        N = A._group.level()
        if p and N % p == 0:
            raise ValueError(f"the characteristic of the field must not divide the level {N}")
        P = [K(x) for x in P]
        equations, weights, _ = A._local_model()
        if A._hyperelliptic and len(P) == 2:
            P.append(K.one())
        if (len(P) != len(weights) or not any(x for x, w in zip(P, weights) if w == 1)
                or any(f(*P) for f in equations)):
            raise ValueError("the point is not on the model of the modular curve")
        return P

    def _chart(self, P):
        r"""
        Return a chart of the model at a point.

        INPUT:

        - ``P`` -- a list of elements of a field, where exact computations are possible: the
          coordinates of a point

        OUTPUT: a tuple ``(constant, free, rows, dependent)`` of two integers and two lists
        of integers. In the chart, the coordinate number ``constant`` is `1`, and the local
        parameter is the coordinate number ``free`` minus its value at `P`. The other
        coordinates (number ``dependent``) are determined by the equations number ``rows``,
        by the implicit function theorem.

        The constant coordinate is the last coordinate of weight one that is not zero at `P`.
        Coordinates of weight one are preferred as local parameters.

        EXAMPLES:

        At a point of the model `y^2 + h(x) y = f(x)` of `X_0(37)`, the local parameter is `x`
        if `2y + h(x) \ne 0`, and `y` otherwise::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: D._chart(D._coordinates([0, 0]))
            (2, 0, [0], [1])
            sage: F = GF(5)
            sage: D._chart([F(3), F(2), F(1)])
            (2, 1, [0], [0])
            sage: f, h = D.model().change_ring(F).hyperelliptic_polynomials()
            sage: 2*F(2) + h(F(3))
            0

        At the points at infinity, the coordinate `x` is constant::

            sage: D._chart([F(1), F(3), F(0)])
            (0, 2, [0], [1])

        TESTS::

            sage: D._chart([F(3), F(2), F(1)]) == D._chart([F(6), F(16), F(2)])
            True
        """
        equations, weights, _ = self.ambient()._local_model()
        K = P[0].parent()
        n = len(P)
        constant = max(i for i in range(n) if weights[i] == 1 and P[i])
        P = [x / P[constant]**w for x, w in zip(P, weights)]
        variables = equations[0].parent().gens()
        others = [i for i in range(n) if i != constant]
        J = matrix(K, [[f.derivative(variables[i])(*P) for i in others] for f in equations])
        for k in sorted(range(n - 1), key=lambda k: weights[others[k]]):
            columns = [j for j in range(n - 1) if j != k]
            B = J.matrix_from_columns(columns)
            if B.rank() == n - 2:
                return constant, others[k], list(B.pivot_rows()), [others[j] for j in columns]
        raise ValueError("the model of the modular curve is singular at this point")

    def _padic_reduction(self, P):
        r"""
        Return the reduction of a point with `p`-adic coordinates.

        INPUT:

        - ``P`` -- a list of elements of a `p`-adic field, the coordinates of a point

        OUTPUT: a pair of lists: the coordinates of `P`, multiplied such that they are
        integral and a coordinate of weight one is a unit, and their reductions modulo `p`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: K = Qp(5, 4)
            sage: D._padic_reduction([K(c) for c in [-2/5, 4/5, 2/5, 3/5, 6/5, 1]])
            ([3 + 4*5 + 4*5^2 + 4*5^3 + O(5^4),
              4 + O(5^4),
              2 + O(5^4),
              3 + O(5^4),
              1 + 5 + O(5^4),
              5 + O(5^5)],
             [3, 4, 2, 3, 1, 0])
        """
        _, weights, _ = self.ambient()._local_model()
        K = P[0].parent()
        v = min(x.valuation() for x, w in zip(P, weights) if w == 1)
        P = [x * K.uniformizer()**(-v*w) for x, w in zip(P, weights)]
        if any(x.valuation() < 0 for x in P):
            raise ValueError("the point is not on the model of the modular curve")
        return P, [x.residue() for x in P]

    def _local_data(self, P):
        r"""
        Return the normalized coordinates of a point, and a chart at the point.

        INPUT:

        - ``P`` -- the coordinates of a point, see :meth:`_coordinates`

        OUTPUT: a pair ``(P, chart)``, where ``chart`` is given by :meth:`_chart`, and ``P``
        is the list of the coordinates of the point that are normalized such that the constant
        coordinate of the chart is `1`

        If the coordinates are `p`-adic numbers, then the chart is a chart at the reduction
        of the point modulo `p`. Its local parameter is also a local parameter at the
        reduction, on the smooth model over `\ZZ_p`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: D._local_data(D._coordinates([-2/5, 4/5, 2/5, 3/5, 6/5, 1]))
            ([-2/5, 4/5, 2/5, 3/5, 6/5, 1], (5, 0, [0, 1, 2, 4], [1, 2, 3, 4]))
            sage: K = Qp(5, 4)
            sage: D._local_data(D._coordinates([K(c) for c in [-2/5, 4/5, 2/5, 3/5, 6/5, 1]]))
            ([3 + 5 + 3*5^2 + 5^3 + O(5^4),
              4 + 5 + 3*5^2 + 5^3 + O(5^4),
              2 + 3*5 + 5^2 + 3*5^3 + O(5^4),
              3 + 2*5 + 2*5^2 + 2*5^3 + O(5^4),
              1 + O(5^4),
              5 + 4*5^2 + 4*5^4 + O(5^5)],
             (4, 0, [0, 1, 2, 4], [1, 2, 3, 5]))
        """
        A = self.ambient()
        K = P[0].parent()
        if isinstance(K, pAdicGeneric):
            A._check_prime(K.prime())
            P, R = A._padic_reduction(P)
            chart = A._chart(R)
        else:
            if K.characteristic():
                A._check_prime(K.characteristic())
            chart = A._chart(P)
        weights = A._local_model()[1]
        c = P[chart[0]]
        return [x / c**w for x, w in zip(P, weights)], chart

    def _local_coordinates(self, P, chart, prec):
        r"""
        Return the coordinates of the points near a point, as power series in the local
        parameter.

        INPUT:

        - ``P``, ``chart`` -- the normalized coordinates of a point, and a chart, see
          :meth:`_local_data`

        - ``prec`` -- positive integer

        OUTPUT: a list of polynomials in `t` of degree less than ``prec``; the coordinates of
        the point with the local parameter `t`, modulo `t^n`, where `n` is ``prec``

        ALGORITHM:

        Newton's method, as in
        :meth:`~modsym_gl2.jacobian.JacobianModP._canonical_series`. The precision doubles
        in each step.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials()
            sage: P, chart = D._local_data(D._coordinates([1, 1, 0])); P, chart
            ([1, 1, 0], (1, 0, [0], [2]))
            sage: x = D._local_coordinates(P, chart, 5); x
            [t + 1, 1, 3*t^4 - t^3 + t^2 - 2*t]
            sage: F, = D._local_model()[0]
            sage: F(*x).truncate(5)
            0
        """
        _, free, rows, dependent = chart
        equations = self.ambient()._local_model()[0]
        K = P[0].parent()
        S = PolynomialRing(K, 't')
        equations = [equations[i] for i in rows]
        variables = equations[0].parent().gens()
        derivatives = [[f.derivative(variables[j]) for j in dependent] for f in equations]
        x = [S(c) for c in P]
        x[free] += S.gen()
        # B is the inverse of the matrix of derivatives
        B = matrix(K, [[d(*P) for d in row] for row in derivatives]).inverse().change_ring(S)
        n = 1
        while n < prec:
            n = min(2*n, prec)
            J = matrix(S, [[d(*x).truncate(n) for d in row] for row in derivatives])
            B = (B * (2 - J * B)).apply_map(lambda a: a.truncate(n))
            y = B * vector(S, [f(*x).truncate(n) for f in equations])
            for j, a in zip(dependent, y):
                x[j] = (x[j] - a).truncate(n)
        return [a.truncate(prec) for a in x]

    def _local_denominator(self, chart, p=0):
        r"""
        Return the denominator of the differentials in a chart.

        INPUT:

        - ``chart`` -- a chart, see :meth:`_chart`

        - ``p`` -- integer (default: `0`); zero, or a prime number at which the model has good
          reduction

        OUTPUT: a pair `(\kappa, D)` of a rational number and a polynomial with integral
        coefficients. In the chart, the differentials of the basis are `\kappa m_i \, dt/D`,
        where `m_i` are the polynomials of :meth:`_local_model`, and `t` is the local
        parameter. If `p` is not zero, then `D` does not vanish identically on the reduction
        of the model modulo `p`.

        ALGORITHM:

        For a canonical model, let `a` be the constant coordinate of the chart and `b` the
        free one. Then `x_a dx_b - x_b dx_a = dt`, and `D` is the cubic form `C_{ab}` of
        :meth:`_cubic`.

        For a hyperelliptic model `F = y^2 + h(x, z) y - f(x, z) = 0`, the differentials are
        `m_i (z dx - x dz)/F_y`. Since `F_x dx + F_y dy + F_z dz = 0`, they are `m_i dt/D`,
        up to the sign, where `D` is the derivative of `F` by the dependent coordinate.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: D._local_denominator(D._chart(D._coordinates([0, 0])))
            (1, z^3 + 2*y)
            sage: D._local_denominator(D._chart(D._coordinates([GF(5)(3), 2])))
            (-1, 6*x^5 + 15*x^4*z + 24*x^3*z^2 + 21*x^2*z^3 + 10*x*z^4 + 2*z^5)
        """
        A = self.ambient()
        constant, free, _, dependent = chart
        if A._hyperelliptic:
            F, = A._local_model()[0]
            d, = dependent
            sign = 1 if (constant, free) in [(2, 0), (0, 1)] else -1
            return QQ(sign), F.derivative(F.parent().gen(d))
        c, C = A._reduced_cubic(constant, free, p) if p else A._cubic(constant, free)
        return ~c, C

    def _expansions(self, P, prec, chart=None):
        r"""
        Return the local expansions of the differentials of the basis of the space of all
        differentials at a point.

        INPUT:

        - ``P`` -- the coordinates of a point, see :meth:`_coordinates`

        - ``prec`` -- positive integer

        - ``chart`` -- (optional) a chart; if it is given, then ``P`` must be normalized as
          in :meth:`_local_data`

        OUTPUT: a list of power series `a_i(t)` modulo `t^n`, where `n` is ``prec``, such that
        the `i`-th differential is `a_i(t) \, dt`; see :meth:`local_parameter`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: D._expansions(D._coordinates([0, 0]), 4)
            [1 + 4*t + 34*t^2 + 294*t^3 + O(t^4), t + 4*t^2 + 34*t^3 + O(t^4)]
        """
        A = self.ambient()
        if chart is None:
            P, chart = A._local_data(P)
        K = P[0].parent()
        p = K.characteristic()
        kappa, denominator = A._local_denominator(chart, p)
        if p and kappa.valuation(p):
            raise NotImplementedError(f"the differentials of the model do not reduce to a basis modulo {p}")
        x = A._local_coordinates(P, chart, prec)
        S = PowerSeriesRing(K, 't')
        u = K(kappa) / S(denominator(*x), prec)
        return [S(m(*x), prec) * u for m in A._local_model()[2]]

    def local_parameter(self, P):
        r"""
        Return the local parameter at a point.

        INPUT:

        - ``P`` -- a point of the model: a closed point, a point of the model over a field, or
          a list of coordinates. The field may be a number field, a finite field whose
          characteristic does not divide the level, or a `p`-adic field. If the model is
          hyperelliptic, then the coordinates are `x, y, z` with the weights `1, g + 1, 1`,
          or `x, y` for an affine point.

        OUTPUT: a rational function `t` of the coordinates, with `t(P) = 0`. It is the
        quotient of two coordinates, minus its value at `P`. The local expansions of
        :meth:`HolomorphicDifferential.expansion` are power series in `t`.

        If the coordinates of `P` are `p`-adic numbers, then `t` is also a local parameter
        at the reduction of `P` modulo `p`, on the smooth model over `\ZZ_p`. So the points
        of the residue disc of `P` are the points where `t` is divisible by `p`.

        EXAMPLES:

        A local parameter at a quadratic point of `X_{D_{10}}(11)`::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: D = G.holomorphic_differentials()
            sage: P, = G.heegner_points(-7); P
            {(0 : -a - 3 : -1 : 0 : a + 4 : 1) | a^2 - a - 19 = 0}
            sage: D.local_parameter(P)
            x0/x5

        On a hyperelliptic model, the local parameter at a Weierstrass point is `y` minus a
        constant::

            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: F = GF(5)
            sage: D.local_parameter([0, 0]), D.local_parameter([F(3), F(2)])
            (x, y - 2)

        At the points at infinity, the local parameter is `z/x = 1/x`::

            sage: D.local_parameter([F(1), F(3), F(0)])
            1/x
        """
        A = self.ambient()
        P, (constant, free, _, _) = A._local_data(A._coordinates(P))
        K = P[0].parent()
        weights = A._local_model()[1]
        if A._hyperelliptic:
            S = PolynomialRing(K, 'x,y').fraction_field()
            x = list(S.gens()) + [S.one()]
        else:
            x = PolynomialRing(K, A._ring.variable_names()).fraction_field().gens()
        return x[free] / x[constant]**weights[free] - P[free]

    def local_coordinates(self, P, prec=10):
        r"""
        Return the coordinates of the points near a point, as power series in the local
        parameter.

        INPUT:

        - ``P`` -- a point of the model, see :meth:`local_parameter`

        - ``prec`` -- positive integer (default: `10`)

        OUTPUT: a list of power series in the local parameter `t` of :meth:`local_parameter`.
        Their values at `t` are the coordinates of a point. If the model is hyperelliptic,
        then they are the weighted coordinates `x, y, z`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(13).holomorphic_differentials('x,y,z')
            sage: x = D.local_coordinates([1, 1, 0], 6); x
            [1 + t + O(t^6), 1 + O(t^6), -2*t + t^2 - t^3 + 3*t^4 - 2*t^5 + O(t^6)]
            sage: D.local_parameter([1, 1, 0])
            (x - y)/y
            sage: F, = D.model().defining_polynomials()
            sage: F(*x)
            O(t^6)
        """
        A = self.ambient()
        P, chart = A._local_data(A._coordinates(P))
        S = PowerSeriesRing(P[0].parent(), 't')
        return [S(x, prec) for x in A._local_coordinates(P, chart, prec)]

    def expansion_matrix(self, P, n):
        r"""
        Return the matrix of the first coefficients of the local expansions of the basis at
        a point.

        INPUT:

        - ``P`` -- a point of the model, see :meth:`local_parameter`

        - ``n`` -- nonnegative integer

        OUTPUT: a matrix with `n` columns. Its `i`-th row contains the coefficients of `1,
        t, \ldots, t^{n - 1}` of the local expansion of the `i`-th differential of the basis,
        see :meth:`HolomorphicDifferential.expansion`.

        If the coordinates of `P` are in a finite field of characteristic `p`, then the
        expansions are those of the reductions of the differentials modulo `p`. The basis of
        a subspace of :meth:`decomposition` is a basis of its integral differentials. Let `Q`
        be a point of degree `d` of the curve, whose reduction modulo `p` is `\sum_j m_j
        \bar P_j`. The matrix whose blocks are the expansion matrices of `\bar P_j` with
        `m_j` columns occurs in the criterion of Siksek [Sik2009]_ for symmetric powers of
        curves: if the differentials annihilate `J(\QQ)` and this matrix has rank `d`, then,
        under the conditions of the paper, `Q` is the only point of degree `d` in its residue
        class.

        EXAMPLES:

        The quadratic point of discriminant `-7` on `X_{D_{10}}(11)` is defined over
        `\QQ(\sqrt{77})`. Modulo `3`, it reduces to two conjugate points over `\GF{9}`::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: V = G.holomorphic_differentials().rank_zero_subspace()
            sage: P, = G.heegner_points(-7)
            sage: K = P.field(); K
            Number Field in a with defining polynomial x^2 - x - 19
            sage: F = K.residue_field(K.prime_above(3)); F
            Residue field in abar of Fractional ideal (3)
            sage: Q = [F(c) for c in P.coordinates()]
            sage: Qbar = [c^3 for c in Q]
            sage: A = V.expansion_matrix(Q, 1).augment(V.expansion_matrix(Qbar, 1)); A
            [  abar + 1 2*abar + 2]
            [      abar 2*abar + 1]
            [  abar + 2     2*abar]
            [         2          2]
            [    2*abar   abar + 2]
            sage: A.rank()
            2
        """
        A = self.ambient()
        P = A._coordinates(P)
        K = P[0].parent()
        M = matrix(K, A._genus, n, [a.padded_list(n) for a in A._expansions(P, max(n, 1))])
        return self.basis_matrix().change_ring(K) * M

    def reduction(self, P, p):
        r"""
        Return the reduction of a point modulo a prime number.

        INPUT:

        - ``P`` -- a point of the model whose coordinates are rational numbers or `p`-adic
          numbers, see :meth:`local_parameter`

        - ``p`` -- an odd prime number that does not divide the level; the model must have
          good reduction at `p`

        OUTPUT: a tuple of elements of `\GF{p}`, the coordinates of the reduction, normalized
        as the points of :meth:`vanishing_orders`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: P = [-2/5, 4/5, 2/5, 3/5, 6/5, 1]
            sage: D.reduction(P, 5), D.reduction(P, 3)
            ((3, 4, 2, 3, 1, 0), (2, 2, 1, 0, 0, 1))
        """
        A = self.ambient()
        p = A._check_prime(p)
        K = Qp(p)
        P = A._coordinates([K(x) for x in A._coordinates(P)])
        P, _ = A._local_data(A._padic_reduction(P)[1])
        return tuple(P)

    def tiny_integrals(self, P, Q, p=None, prec=20):
        r"""
        Return the integrals of the differentials of the basis between two points in the same
        residue disc.

        INPUT:

        - ``P``, ``Q`` -- points of the model whose coordinates are rational numbers or
          `p`-adic numbers, see :meth:`local_parameter`; their reductions modulo `p` must be
          equal

        - ``p`` -- an odd prime number that does not divide the level (default: the prime
          number of the `p`-adic numbers); the model must have good reduction at `p`

        - ``prec`` -- positive integer (default: `20`); the absolute precision of the result

        OUTPUT: a vector of `p`-adic numbers; its entries are the integrals `\int_P^Q \omega`
        of the differentials `\omega` of the basis, modulo `p^n`, where `n` is ``prec``.
        If the coordinates of the points are `p`-adic numbers with smaller precision, then
        the precision of the result may be smaller.

        ALGORITHM:

        Let `t` be the local parameter at `P` of :meth:`local_parameter`. It is a local
        parameter at the reduction of `P` on the smooth model over `\ZZ_p`, so the
        coordinates of the points near `P` are power series in `\ZZ_p[[t]]`, and the residue
        disc of `P` consists of the points with `t \in p\ZZ_p`. A differential of the basis
        is `a(t) \, dt = \kappa m(x(t)) dt/D(x(t))`, see :meth:`_local_denominator`. Let
        `\tau = t(Q)`. Then

        .. MATH::

            \int_P^Q a(t) \, dt = \sum_{k \ge 0} a_k \frac{\tau^{k + 1}}{k + 1}.

        The differential `dt/D(x(t))` is a constant `\mu` times a generator of the
        differentials on the smooth model near the reduction of `P`, and `\mu D(x(0))` is a
        unit; see :meth:`_reduced_cubic`. So the coefficients `a_k` are divisible by
        `\kappa/D(x(0))`, and we can bound the terms that we leave out.

        EXAMPLES:

        The integrals of the differentials `f \, dq/q` of `X_0(43)` from the cusp at infinity
        `q = 0` to the `3`-adic point `q = 3` are `\sum_{n \ge 1} a_n(f) 3^n/n`::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(Gamma0(43))
            sage: D = G.holomorphic_differentials()
            sage: X, T = G.canonical_model(transformation=True)
            sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(40))
            sage: P = [h[1] for h in f]; P
            [0, 1, 0]
            sage: K = Qp(3, 30)
            sage: Q = [h.polynomial()(K(3)) for h in f]
            sage: D.tiny_integrals(P, Q, prec=10)
            (3^2 + 3^3 + 3^4 + 2*3^5 + 3^7 + 2*3^8 + O(3^10), 3 + 3^3 + 2*3^4 + O(3^10), 2*3^3 + 2*3^5 + 2*3^7 + 3^8 + 2*3^9 + O(3^10))
            sage: vector(sum(h[n] * K(3)^n / n for n in range(1, 40)) for h in f).change_ring(Qp(3, 10))
            (3^2 + 3^3 + 3^4 + 2*3^5 + 3^7 + 2*3^8 + 3^10 + 3^11 + O(3^12), 3 + 3^3 + 2*3^4 + 3^10 + O(3^11), 2*3^3 + 2*3^5 + 2*3^7 + 3^8 + 2*3^9 + 2*3^10 + 3^11 + O(3^13))

        The integrals between rational points::

            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: P = [-2/5, 4/5, 2/5, 3/5, 6/5, 1]
            sage: Q = [-1, -1, 1, 0, 0, 1]
            sage: D.reduction(P, 3) == D.reduction(Q, 3)
            True
            sage: D.tiny_integrals(P, Q, 3, 5)
            (2*3 + 3^2 + O(3^5), 2*3 + 3^2 + 3^3 + 2*3^4 + O(3^5), 3 + 2*3^2 + 3^4 + O(3^5), 3^2 + 2*3^4 + O(3^5), 3^2 + O(3^5), 3 + 2*3^3 + 2*3^4 + O(3^5))

        TESTS::

            sage: D.tiny_integrals(P, P, 3, 5)
            (O(3^5), O(3^5), O(3^5), O(3^5), O(3^5), O(3^5))
            sage: D.tiny_integrals(P, Q, 5)
            Traceback (most recent call last):
            ...
            ValueError: the points are not in the same residue disc
            sage: D.tiny_integrals(P, Q)
            Traceback (most recent call last):
            ...
            ValueError: the prime number p must be given, or the coordinates must be p-adic numbers
        """
        A = self.ambient()
        P, Q = A._coordinates(P), A._coordinates(Q)
        if p is None:
            K = next((x[0].parent() for x in (P, Q) if isinstance(x[0].parent(), pAdicGeneric)), None)
            if K is None:
                raise ValueError("the prime number p must be given, or the coordinates must be p-adic numbers")
            p = K.prime()
        p = A._check_prime(p)
        prec = ZZ(prec)

        def normalize(P, K):
            P, chart = A._local_data(A._coordinates([K(x) for x in P]))
            return P, chart

        # find the chart, the number of terms, and the precision that is needed
        K = Qp(p, prec + 10)
        P1, chart = normalize(P, K)
        Q1, _ = normalize(Q, K)
        if any((x - y).valuation() < 1 for x, y in zip(P1, Q1)):
            raise ValueError("the points are not in the same residue disc")
        free = chart[1]
        kappa, denominator = A._local_denominator(chart)
        # the coefficients of the expansions are divisible by p^beta
        beta = kappa.valuation(p) - denominator(*P1).valuation()
        v = min((Q1[free] - P1[free]).valuation(), max(prec - beta, 0) + 1)
        m = ZZ(1)
        while beta + (m + 1)*v - (m + 1).exact_log(p) < prec:
            m += 1
        K = Qp(p, prec + max(0, -beta) + 2 * (m + 1).exact_log(p) + 10)
        P1, _ = normalize(P, K)
        Q1, _ = normalize(Q, K)
        tau = Q1[free] - P1[free]
        integrals = [a.integral().polynomial()(tau) for a in A._expansions(P1, m, chart)]
        L = Qp(p, prec)
        return self.basis_matrix().change_ring(L) * vector(L, [L(c).add_bigoh(prec) for c in integrals])

    def vanishing_orders(self, p):
        r"""
        Return the orders of vanishing of the reductions of the differentials modulo `p` at
        the points with coordinates in `\GF{p}`.

        INPUT:

        - ``p`` -- an odd prime number that does not divide the level; the model must have
          good reduction at `p`

        OUTPUT: a dictionary. Its keys are the points `\bar P` of the reduction of the model
        modulo `p` whose coordinates are in `\GF{p}`, normalized such that the last
        coordinate of weight one that is not zero is `1`. Its values are the numbers

        .. MATH::

            n(\bar P) = \min_{\omega} \mathrm{ord}_{\bar P}(\bar \omega),

        where `\omega` runs over the differentials in this space whose coefficients are
        `p`-adic integers and whose reductions `\bar \omega` are not zero.

        ALGORITHM:

        The minimum is attained at a differential of the integral basis of this space. The
        reductions of the differentials of the model are `m_i \eta`, where `\eta` is a
        differential without zeros near `\bar P`, see :meth:`_check_prime`. So the order of
        `\sum_i c_i \bar \omega_i` is the order of `\sum_i c_i m_i`, which is computed with
        the local coordinates.

        EXAMPLES:

        A differential of a newform of rank zero on `X_{D_{10}}(11)`. Its reduction modulo `5`
        vanishes to the order five at two points::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: D = G.holomorphic_differentials()
            sage: W = D.decomposition()[3]; [w.polynomial() for w in W.basis()]
            [3*x0 + 4*x1 + 6*x2 - 8*x3 - 2*x5]
            sage: W.vanishing_orders(5)
            {(1, 0, 0, 2, 2, 1): 5,
             (2, 0, 0, 3, 3, 1): 5,
             (3, 3, 3, 1, 0, 0): 0,
             (4, 4, 2, 1, 0, 0): 0}

        The space of all differentials has no common zeros::

            sage: set(D.vanishing_orders(5).values())
            {0}

        The differential `dx/(2y + h(x))` of the newform of rank zero of `X_0(37)` vanishes at
        the points at infinity::

            sage: V = GammaG(Gamma0(37)).holomorphic_differentials().rank_zero_subspace()
            sage: V.basis()
            [(1/(2*y + 1)) d(x)]
            sage: V.vanishing_orders(5)
            {(0, 0, 1): 0,
             (0, 4, 1): 0,
             (1, 2, 0): 1,
             (1, 2, 1): 0,
             (1, 3, 0): 1,
             (3, 2, 1): 0,
             (4, 0, 1): 0,
             (4, 4, 1): 0}

        TESTS::

            sage: V.span([]).vanishing_orders(5)
            Traceback (most recent call last):
            ...
            ValueError: the space must not be zero
        """
        A = self.ambient()
        p = A._check_prime(p)
        F = GF(p)
        g = A._genus
        monomials = A._local_model()[2]
        B = self.basis_matrix()
        if not B.nrows():
            raise ValueError("the space must not be zero")
        B = _integral_basis(B).change_ring(F)
        tm = verbose(f"computing the orders of vanishing at the points modulo {p}")
        result = {}
        for _, P in closed_points(A._curve, g, p, 1):
            P, chart = A._local_data([F(x) for x in P])
            x = A._local_coordinates(P, chart, 2*g - 1)
            sections = [m(*x).truncate(2*g - 1) for m in monomials]
            result[tuple(P)] = min(sum(c * s for c, s in zip(row, sections)).valuation() for row in B)
        verbose(f"computed the orders of vanishing at the {len(result)} points modulo {p}", tm)
        return result

    def chabauty_bounds(self, p):
        r"""
        Return upper bounds for the numbers of rational points in the residue discs modulo
        `p`, by the method of Chabauty and Coleman.

        The differentials of this space must annihilate `J(\QQ)`, where `J` is the Jacobian of
        the modular curve, for example those of :meth:`rank_zero_subspace`.

        INPUT:

        - ``p`` -- an odd prime number that does not divide the level; the model must have
          good reduction at `p`

        OUTPUT: a dictionary. Its keys are the points `\bar P` of the reduction of the model
        modulo `p` with coordinates in `\GF{p}`, as in :meth:`vanishing_orders`. Its values
        are upper bounds for the numbers of rational points of the curve whose reduction is
        `\bar P`: if the number `n = n(\bar P)` of :meth:`vanishing_orders` satisfies `n < p -
        2`, then the bound is `n + 1`, otherwise it is infinite.

        ALGORITHM:

        This is the bound of Coleman [Col1985]_, see also [MP2012]_. Let `\omega` be a
        differential in this space with integral coefficients, whose reduction has the order
        `n` at `\bar P`. Suppose that a rational point `P` reduces to `\bar P`, and let `t`
        be the local parameter at `P`, see :meth:`local_parameter`. Then `\omega = a(t) \,
        dt`, where the coefficients `a_k` of `a(t)` are `p`-adic integers, and `a_n` is a
        unit. The rational points in the residue disc are zeros of

        .. MATH::

            \lambda(pz) = \int_P^{t = pz} \omega = \sum_{k \ge 0} a_k \frac{p^{k + 1} z^{k
            + 1}}{k + 1}, \qquad z \in \ZZ_p.

        The coefficient of `z^{n + 1}` has the valuation `n + 1`. If `n < p - 2`, then the
        coefficients of `z^{k + 1}` with `k > n` have larger valuations, and the theorem of
        Strassmann shows that `\lambda(pz)` has at most `n + 1` zeros.

        EXAMPLES:

        The differentials of the newforms of rank zero on `X_{D_{10}}(11)`. Every residue disc
        modulo `7` contains at most one rational point::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: D = G.holomorphic_differentials()
            sage: D.rank_zero_subspace().chabauty_bounds(7)
            {(0, 0, 6, 0, 1, 1): 1,
             (0, 0, 6, 0, 4, 1): 1,
             (2, 0, 1, 0, 0, 1): 1,
             (2, 1, 4, 2, 1, 1): 1,
             (2, 2, 2, 1, 0, 0): 1,
             (2, 2, 3, 1, 0, 0): 1,
             (2, 3, 5, 4, 5, 1): 1,
             (2, 3, 6, 5, 1, 0): 1,
             (4, 0, 5, 4, 4, 1): 1,
             (6, 3, 6, 0, 0, 1): 1}

        A single differential gives weaker bounds. Its reduction modulo `5` vanishes to the
        order five at two points, so it gives no bound for these residue discs::

            sage: W = D.decomposition()[3]
            sage: W.chabauty_bounds(5)
            {(1, 0, 0, 2, 2, 1): +Infinity,
             (2, 0, 0, 3, 3, 1): +Infinity,
             (3, 3, 3, 1, 0, 0): 1,
             (4, 4, 2, 1, 0, 0): 1}
            sage: W.chabauty_bounds(7)
            {(0, 0, 6, 0, 1, 1): 1,
             (0, 0, 6, 0, 4, 1): 1,
             (2, 0, 1, 0, 0, 1): 1,
             (2, 1, 4, 2, 1, 1): 1,
             (2, 2, 2, 1, 0, 0): 1,
             (2, 2, 3, 1, 0, 0): 1,
             (2, 3, 5, 4, 5, 1): 2,
             (2, 3, 6, 5, 1, 0): 2,
             (4, 0, 5, 4, 4, 1): 1,
             (6, 3, 6, 0, 0, 1): 1}
        """
        return {P: n + 1 if n < p - 2 else infinity for P, n in self.vanishing_orders(p).items()}

    ###########################################################################
    # residue discs
    ###########################################################################

    def _points_mod_p(self, p):
        r"""
        Return the points of the reduction of the model modulo `p` with coordinates in
        `\GF{p}`.

        OUTPUT: a list of tuples, normalized as the points of :meth:`vanishing_orders`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(37)).holomorphic_differentials()._points_mod_p(3)
            [(0, 0, 1), (0, 2, 1), (2, 0, 1), (2, 2, 1), (1, 0, 1), (1, 2, 1)]
        """
        A = self.ambient()
        p = A._check_prime(p)
        F = GF(p)
        return [tuple(A._local_data([F(x) for x in P])[0]) for _, P in closed_points(A._curve, A._genus, p, 1)]

    def _lift(self, P, prec):
        r"""
        Return a point with `p`-adic coordinates whose reduction modulo `p` is a given point.

        INPUT:

        - ``P`` -- a list of elements of `\GF{p}`, the coordinates of a point of the
          reduction of the model modulo `p`

        - ``prec`` -- positive integer; the precision of the result

        OUTPUT: a list of elements of `\QQ_p`, the coordinates of a point of the model whose
        reduction is `P`. In the chart at `P`, see :meth:`_chart`, the free coordinate is an
        integer, and the dependent coordinates are computed with Newton's method.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: F = GF(5)
            sage: P = D._lift([F(3), F(2), F(1)], 6); P
            [3 + 5 + 5^2 + 3*5^3 + 4*5^4 + 4*5^5 + O(5^6), 2 + O(5^6), 1 + O(5^6)]
            sage: D.reduction(P, 5)
            (3, 2, 1)
            sage: F, = D._local_model()[0]
            sage: F(*P)
            O(5^6)
        """
        A = self.ambient()
        P, (_, free, rows, dependent) = A._local_data(A._coordinates(P))
        p = P[0].parent().characteristic()
        equations = A._local_model()[0]
        variables = equations[0].parent().gens()
        equations = [equations[i] for i in rows]
        derivatives = [[f.derivative(variables[j]) for j in dependent] for f in equations]
        K = Qp(p, prec)
        x = [K(ZZ(c)) for c in P]
        # Newton's method; the precision doubles in each step
        for _ in range(ZZ(prec).nbits() + 1):
            M = matrix(K, [[d(*x) for d in row] for row in derivatives])
            e = M.solve_right(vector(K, [f(*x) for f in equations]))
            for j, c in zip(dependent, e):
                x[j] -= c
        return x

    def _disc_point(self, P, p, prec):
        r"""
        Return the prime number and a point with rational or `p`-adic coordinates in a
        residue disc.

        INPUT:

        - ``P`` -- a point whose coordinates are rational numbers, `p`-adic numbers or
          elements of `\GF{p}`; in the last case, the result is a point of its residue disc,
          see :meth:`_lift`

        - ``p`` -- a prime number or ``None``; the default is the prime number of the
          coordinates

        - ``prec`` -- positive integer; the precision of the lift

        OUTPUT: a pair ``(p, P)``

        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: D._disc_point([0, 0], 5, 10)
            (5, [0, 0, 1])
            sage: D._disc_point([Qp(5)(0), 0], None, 10)[0]
            5
            sage: for P, p in [([0, 0], None), ([Qp(5)(0), 0], 3), ([GF(3)(0), 0], 5)]:
            ....:     try:
            ....:         D._disc_point(P, p, 10)
            ....:     except ValueError as error:
            ....:         print(error)
            the prime number p must be given, or the coordinates must be p-adic numbers or elements of GF(p)
            the coordinates do not belong to the prime number 3
            the coordinates do not belong to the prime number 5
        """
        A = self.ambient()
        P = A._coordinates(P)
        K = P[0].parent()
        if isinstance(K, pAdicGeneric):
            q = K.prime()
        elif K is QQ:
            q = None
        elif K.is_finite() and K.degree() == 1:
            q = K.characteristic()
        else:
            raise ValueError("the coordinates must be rational numbers, p-adic numbers or elements of GF(p)")
        if p is None:
            if q is None:
                raise ValueError("the prime number p must be given, or the coordinates must be p-adic numbers or "
                                 "elements of GF(p)")
            p = q
        p = A._check_prime(p)
        if q is not None and q != p:
            raise ValueError(f"the coordinates do not belong to the prime number {p}")
        if K.is_finite():
            P = A._lift(P, prec)
        return p, P

    def _disc_integrals(self, P, p, prec):
        r"""
        Return the integrals of the differentials of the basis of the space of all
        differentials, from a point to the points of its residue disc.

        INPUT:

        - ``P`` -- a point whose coordinates are rational numbers or `p`-adic numbers

        - ``p`` -- the prime number

        - ``prec`` -- positive integer

        OUTPUT: a tuple ``(P, chart, series)``. ``P`` is the point with normalized `p`-adic
        coordinates, and ``chart`` is the chart at its reduction, see :meth:`_local_data`.
        ``series`` is a list of power series `\lambda_i(t)` modulo `t^{m + 1}`, where `t` is
        the local parameter of :meth:`local_parameter`. If `t \in p\ZZ_p`, then the integral
        of the `i`-th differential from `P` to the point with the local parameter `t` is
        `\lambda_i(t)`, modulo `p^n`, where `n` is ``prec``.

        ALGORITHM:

        As in :meth:`tiny_integrals`, the coefficient of `t^j` in `\lambda_i` has a valuation
        of at least `\beta - v_p(j)`, so the terms with `j > m` are divisible by `p^n` if
        `\beta + m + 1 - \log_p(m + 1) \ge n`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: P, chart, series = D._disc_integrals([0, 0], 5, 5)
            sage: P, chart
            ([0, 0, 1 + O(5^17)], (2, 0, [0], [1]))
            sage: series[0]
            (1 + O(5^17))*t + (2 + O(5^17))*t^2 + (3 + 2*5^2 + 3*5^3 + 5^4 + 3*5^5 + 5^6 + 3*5^7 + 5^8 + 3*5^9 + 5^10 + 3*5^11 + 5^12 + 3*5^13 + 5^14 + 3*5^15 + 5^16 + O(5^17))*t^3 + (1 + 2*5 + 3*5^3 + 2*5^4 + 2*5^5 + 2*5^6 + 2*5^7 + 2*5^8 + 2*5^9 + 2*5^10 + 2*5^11 + 2*5^12 + 2*5^13 + 2*5^14 + 2*5^15 + 2*5^16 + O(5^17))*t^4 + (5 + 5^2 + 4*5^3 + O(5^16))*t^5 + O(t^6)
        """
        A = self.ambient()
        prec = ZZ(prec)
        # find the chart, and the number of terms
        K = Qp(p, prec + 10)
        Q, chart = A._local_data(A._coordinates([K(x) for x in P]))
        kappa, denominator = A._local_denominator(chart)
        beta = kappa.valuation(p) - denominator(*Q).valuation()
        m = ZZ(1)
        while beta + m + 1 - (m + 1).exact_log(p) < prec:
            m += 1
        K = Qp(p, prec + max(0, -beta) + 2 * (m + 1).exact_log(p) + 10)
        Q, _ = A._local_data(A._coordinates([K(x) for x in P]))
        return Q, chart, [a.integral() for a in A._expansions(Q, m, chart)]

    def integrals_in_disc(self, P, p=None, prec=20):
        r"""
        Return the integrals of the differentials of the basis, from a point to the points
        of its residue disc, as power series in the local parameter.

        INPUT:

        - ``P`` -- a point of the model whose coordinates are rational numbers or `p`-adic
          numbers, see :meth:`local_parameter`

        - ``p`` -- an odd prime number that does not divide the level (default: the prime
          number of the `p`-adic numbers); the model must have good reduction at `p`

        - ``prec`` -- positive integer (default: `20`)

        OUTPUT: a list of power series `\lambda(t)` with `p`-adic coefficients, one for each
        differential `\omega` of the basis. Let `t` be the local parameter of
        :meth:`local_parameter` at the point with the `p`-adic coordinates of `P`. Then the
        residue disc of `P` consists of the points where `t \in p\ZZ_p`, and the integral
        `\int_P^Q \omega` is `\lambda(t(Q))` modulo `p^n`, where `n` is ``prec``.

        EXAMPLES:

        The rational point `(0, 0)` of `X_0(37)`, and the integral of the differential of
        the newform of analytic rank zero, which annihilates `J(\QQ)`::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(37)).holomorphic_differentials()
            sage: V = D.rank_zero_subspace(); V.basis()
            [(1/(2*y + 1)) d(x)]
            sage: D.local_parameter([Qp(5)(0), 0])
            x
            sage: f, = V.integrals_in_disc([0, 0], 5, 6); f
            (1 + O(5^6))*t + (2 + O(5^6))*t^2 + (3 + 2*5^2 + 3*5^3 + 5^4 + 3*5^5 + O(5^6))*t^3 + (1 + 2*5 + 3*5^3 + 2*5^4 + 2*5^5 + O(5^6))*t^4 + (5 + 5^2 + 4*5^3 + O(5^7))*t^5 + (4 + 3*5 + 5^2 + 4*5^3 + 4*5^4 + 2*5^5 + O(5^6))*t^6 + O(t^7)

        The point `Q` of the residue disc with `x = 5`, and the tiny integral from `(0, 0)` to
        `Q`::

            sage: F, H = GammaG(Gamma0(37)).hyperelliptic_model().hyperelliptic_polynomials()
            sage: K = Qp(5, 6)
            sage: Y = polygen(K)
            sage: y, = [y for y in (Y^2 + H(5)*Y - F(5)).roots(multiplicities=False) if y.valuation() > 0]
            sage: V.tiny_integrals([0, 0], [K(5), y], prec=6)[0] == f(K(5))
            True
        """
        A = self.ambient()
        p, P = A._disc_point(P, p, 2*prec + 20)
        _, _, series = A._disc_integrals(P, p, prec)
        L = series[0].base_ring()
        S = PowerSeriesRing(Qp(p, prec), 't')
        result = []
        for row in self.basis_matrix().rows():
            f = sum((L(c) * s for c, s in zip(row, series) if c), series[0].parent()(0))
            result.append(S(f.list(), series[0].prec()))
        return result

    def _disc_minimum(self, P, p, prec):
        r"""
        Return the smallest number of zeros in a residue disc of the integrals of the
        differentials in this space, and a function where it is attained.

        OUTPUT: a tuple ``(n, f, P, chart)``. ``P`` is the normalized `p`-adic point, and
        ``chart`` the chart at its reduction. ``f`` is a list `f_1, \ldots, f_m` of
        `p`-adic integers, not all divisible by `p`, such that `\sum_j f_j z^j` is a multiple
        of `\int_P^{t = pz} \omega` for a differential `\omega` in this space, modulo
        `p^k` for some `k \ge 1`. Its reduction modulo `p` has the degree `n`, which is the
        smallest possible. See :meth:`disc_bound`.
        """
        A = self.ambient()
        p, P = A._disc_point(P, p, 2*prec + 20)
        P, chart, series = A._disc_integrals(P, p, prec)
        L = series[0].base_ring()
        m = series[0].prec() - 1
        rows = []
        errors = []
        for row in self.basis_matrix().rows():
            f = sum((L(c) * s for c, s in zip(row, series) if c), series[0].parent()(0))
            rows.append([f[j] * L(p)**j for j in range(1, m + 1)])
            # the terms of degree more than m of the series have valuations of at least prec
            errors.append(prec + min(c.valuation(p) for c in row if c))
        n, f = _strassmann(rows, errors)
        return n, f, P, chart

    def disc_bound(self, P, p=None, prec=20):
        r"""
        Return an upper bound for the number of rational points in a residue disc, by the
        theorem of Strassmann.

        The differentials of this space must annihilate `J(\QQ)`, where `J` is the Jacobian of
        the modular curve, for example those of :meth:`rank_zero_subspace`.

        INPUT:

        - ``P`` -- a point of the model whose coordinates are rational numbers, `p`-adic
          numbers or elements of `\GF{p}`; it need not be a rational point

        - ``p`` -- an odd prime number that does not divide the level (default: the prime
          number of the coordinates); the model must have good reduction at `p`

        - ``prec`` -- positive integer (default: `20`); the `p`-adic precision of the
          computation. An error is raised if it is too small.

        OUTPUT: a positive integer `n`; the number of rational points of the model in the
        residue disc of `P` is at most `n`

        ALGORITHM:

        Let `t` be the local parameter at `P`, see :meth:`integrals_in_disc`, and let `t =
        pz`. For a differential `\omega` in this space, the integral `\lambda_\omega(z) =
        \int_P^{t = pz} \omega` is a power series in `z`. Let `M` be the `\ZZ_p`-module of
        these power series that have `p`-adic integral coefficients. The coefficients of the
        series in `M` tend to zero, so the reductions modulo `p` are polynomials. Let `n`
        be the smallest degree of a nonzero reduction, and let `f \in M` be a series whose
        reduction has the degree `n`. By the theorem of Strassmann, `f(z) = c` has at most
        `n` solutions `z \in \ZZ_p`, for every constant `c`; this is clear if `v_p(c) < 0`.

        Suppose that `Q_0` is a rational point, and let `c = -\int_{Q_0}^P \omega`. If `Q`
        is a rational point in the disc of `P`, then `\lambda_\omega(z(Q)) = \int_{Q_0}^Q
        \omega + c = c`, because `\omega` annihilates `J(\QQ)`. So there are at most `n`
        rational points in the disc.

        We compute a basis of `M` whose reductions are linearly independent with Gaussian
        elimination, choosing unit pivots, and then the smallest degree with linear algebra
        modulo `p`. The bound `n` is at most the bound of :meth:`chabauty_bounds`, and it is
        also finite if the order of vanishing of the reductions is at least `p - 2`.

        EXAMPLES:

        The differentials of the newforms of rank zero on `X_{D_{10}}(11)`. The bound is one
        in every residue disc modulo `7`, as with :meth:`chabauty_bounds`::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: D = G.holomorphic_differentials()
            sage: V = D.rank_zero_subspace()
            sage: {P: V.disc_bound(P) for P in V.vanishing_orders(7)}
            {(0, 0, 6, 0, 1, 1): 1,
             (0, 0, 6, 0, 4, 1): 1,
             (2, 0, 1, 0, 0, 1): 1,
             (2, 1, 4, 2, 1, 1): 1,
             (2, 2, 2, 1, 0, 0): 1,
             (2, 2, 3, 1, 0, 0): 1,
             (2, 3, 5, 4, 5, 1): 1,
             (2, 3, 6, 5, 1, 0): 1,
             (4, 0, 5, 4, 4, 1): 1,
             (6, 3, 6, 0, 0, 1): 1}

        The reduction of a single differential modulo `5` vanishes to the order five at
        two points. The bound of Coleman is infinite, but the bound of Strassmann is not::

            sage: W = D.decomposition()[3]
            sage: P = (1, 0, 0, 2, 2, 1)
            sage: W.vanishing_orders(5)[P], W.chabauty_bounds(5)[P]
            (5, +Infinity)
            sage: W.disc_bound([GF(5)(c) for c in P])
            1

        TESTS::

            sage: V.span([]).disc_bound([GF(7)(c) for c in P])
            Traceback (most recent call last):
            ...
            ValueError: the space must not be zero
        """
        if not self.dimension():
            raise ValueError("the space must not be zero")
        return self._disc_minimum(P, p, prec)[0]

    def zeros_in_disc(self, P, p=None, prec=20):
        r"""
        Return the zeros of an integral in the residue disc of a rational point.

        The differentials of this space must annihilate `J(\QQ)`, where `J` is the Jacobian of
        the modular curve, for example those of :meth:`rank_zero_subspace`.

        INPUT:

        - ``P`` -- a point of the model whose coordinates are rational numbers or `p`-adic
          numbers

        - ``p`` -- an odd prime number that does not divide the level (default: the prime
          number of the `p`-adic numbers); the model must have good reduction at `p`

        - ``prec`` -- positive integer (default: `20`)

        OUTPUT: a list of points of the residue disc of `P`, with `p`-adic coordinates. They
        are the zeros of `Q \mapsto \int_P^Q \omega` for a differential `\omega` in this
        space, which is chosen as in :meth:`disc_bound`. Their number is at most the
        result of :meth:`disc_bound`. If `P` is a rational point, then every rational point
        in the residue disc of `P` is one of them. The point `P` is the first one.

        The zeros are computed with the method ``roots`` of polynomials over `\QQ_p`, and
        their precision may be smaller than ``prec``.

        EXAMPLES:

        The rational point `(0, 0)` of `X_0(37)` is the only rational point in its residue
        disc modulo `5`::

            sage: from modsym_gl2.all import *
            sage: V = GammaG(Gamma0(37)).holomorphic_differentials().rank_zero_subspace()
            sage: V.zeros_in_disc([0, 0], 5, 10)
            [[0, 0, 1 + O(5^10)]]

        TESTS::

            sage: V.span([]).zeros_in_disc([0, 0], 5)
            Traceback (most recent call last):
            ...
            ValueError: the space must not be zero
        """
        if not self.dimension():
            raise ValueError("the space must not be zero")
        A = self.ambient()
        n, f, P, chart = self._disc_minimum(P, p, prec)
        K = f[0].parent()
        p = K.prime()
        R = PolynomialRing(K, 'z')
        # z = 0 is a zero; the other ones are the zeros of f/z in Z_p
        roots = [K(0)] + [z for z in R(f).roots(multiplicities=False) if z.valuation() >= 0]
        x = A._local_coordinates(P, chart, prec)
        L = Qp(p, prec)
        return [[L(c(p * z)) for c in x] for z in roots]

    def chabauty(self, p, points=(), prec=20, sieve=True):
        r"""
        Return upper bounds for the numbers of rational points in the residue discs modulo
        `p`.

        The differentials of this space must annihilate `J(\QQ)`, where `J` is the Jacobian of
        the modular curve, for example those of :meth:`rank_zero_subspace`.

        INPUT:

        - ``p`` -- an odd prime number that does not divide the level; the model must have
          good reduction at `p`

        - ``points`` -- (default: no points) a list of known rational points of the model:
          lists of rational coordinates, or closed points of degree one

        - ``prec`` -- positive integer (default: `20`); the `p`-adic precision of the
          computation

        - ``sieve`` -- boolean (default: ``True``); whether to use the Mordell-Weil sieve
          for the residue discs that contain none of the known points, see
          :meth:`~modsym_gl2.group.GammaG_class.mordell_weil_sieve`

        OUTPUT: a dictionary. Its keys are the points of the reduction of the model modulo
        `p` with coordinates in `\GF{p}`, as for :meth:`vanishing_orders`. The value of a
        point `\bar P` is a pair `(k, n)`: `k` of the known points reduce to `\bar P`, and at
        most `n` rational points reduce to `\bar P`. So if `k = n` for all points, then the
        known points are all rational points of the model.

        ALGORITHM:

        The bound `n` is the one of :meth:`disc_bound`, at a known point of the disc, or at
        a point with `p`-adic coordinates whose reduction is `\bar P`. If the disc contains
        none of the known points and ``sieve`` is ``True``, then the Mordell-Weil sieve
        checks whether a rational point can reduce to `\bar P`; if it proves that this is
        not the case, then `n = 0`.

        EXAMPLES:

        The six known rational points of `X_{\mathrm{sp}}^+(11)`. Modulo `3`, each residue disc
        contains one of them, and at most one rational point. So they are all rational
        points::

            sage: from modsym_gl2.all import *
            sage: G = Gamma_sp_plus(11)
            sage: V = G.holomorphic_differentials().rank_zero_subspace()
            sage: points = [[1, 0, 0], [1, -1, 0], [0, 0], [0, -1], [1, -1], [1, -3]]
            sage: V.chabauty(3, points, sieve=False)
            {(0, 0, 1): (1, 1),
             (0, 2, 1): (1, 1),
             (1, 0, 0): (1, 1),
             (1, 0, 1): (1, 1),
             (1, 2, 0): (1, 1),
             (1, 2, 1): (1, 1)}

        Modulo `5`, two residue discs contain none of the known points, and the bound for
        them is two. The sieve proves that they contain no rational points::

            sage: V.chabauty(5, points, sieve=False)
            {(0, 0, 1): (1, 1),
             (0, 4, 1): (1, 1),
             (1, 0, 0): (1, 1),
             (1, 2, 1): (1, 1),
             (1, 4, 0): (1, 1),
             (1, 4, 1): (1, 1),
             (4, 1, 1): (0, 2),
             (4, 4, 1): (0, 2)}
            sage: bounds = V.chabauty(5, points); bounds
            {(0, 0, 1): (1, 1),
             (0, 4, 1): (1, 1),
             (1, 0, 0): (1, 1),
             (1, 2, 1): (1, 1),
             (1, 4, 0): (1, 1),
             (1, 4, 1): (1, 1),
             (4, 1, 1): (0, 0),
             (4, 4, 1): (0, 0)}
            sage: all(k == n for k, n in bounds.values())
            True

        TESTS::

            sage: V.chabauty(5, [[0, 0], [0, 1]])
            Traceback (most recent call last):
            ...
            ValueError: the point is not on the model of the modular curve
            sage: V.chabauty(3, [[0, 0], [0, 0, 1]], sieve=False)[(0, 0, 1)]
            (1, 1)
            sage: from modsym_gl2.heegner import ClosedPoint
            sage: K.<a> = QuadraticField(17)
            sage: P = ClosedPoint(G.hyperelliptic_model(), [2, (a - 15)/2, 1], None, K)
            sage: P.degree()
            2
            sage: V.chabauty(5, [P])
            Traceback (most recent call last):
            ...
            ValueError: the closed points must have degree one
        """
        A = self.ambient()
        p = A._check_prime(p)
        unique = {}
        for P in points:
            if isinstance(P, ClosedPoint):
                if P.degree() != 1:
                    raise ValueError("the closed points must have degree one")
                P = P.coordinates()
            # a point that is given twice is counted once
            unique.setdefault(tuple(A._local_data(A._coordinates(P))[0]), P)
        points = list(unique.values())
        known = {}
        for P in points:
            known.setdefault(A.reduction(P, p), []).append(P)
        discs = A._points_mod_p(p)
        unknown = [P for P in discs if P not in known]
        tm = verbose(f"bounding the numbers of rational points in the {len(discs)} residue discs modulo {p}, "
                     f"{len(unknown)} of them without known points")
        excluded = []
        if sieve and unknown:
            excluded = A._group._mordell_weil_sieve().excluded_points(p, unknown)
        result = {}
        tm_disc = cputime()
        for P in discs:
            Q = known.get(P, [])
            result[P] = (len(Q), 0 if P in excluded else self.disc_bound(Q[0] if Q else list(P), p, prec))
            tm_disc = verbose(f"the residue disc of {P}: {plural(len(Q), 'known rational point')}, at most "
                              f"{result[P][1]}", tm_disc, level=2)
        verbose(f"the bound is the number of known points in {sum(k == n for k, n in result.values())} of the "
                f"{len(discs)} residue discs modulo {p}", tm)
        return result


class HolomorphicDifferentialsSubspace(HolomorphicDifferentials):
    r"""
    A subspace of the space of holomorphic differentials on a modular curve.

    This class should not be used directly, use the methods
    :meth:`HolomorphicDifferentials.decomposition` and :meth:`HolomorphicDifferentials.span`.

    INPUT:

    - ``ambient`` -- the space of all holomorphic differentials

    - ``basis`` -- a rational matrix; its rows are a basis of the subspace, with respect to
      the basis of ``ambient``

    - ``symbols`` -- the isotypic subspace of the cuspidal modular symbols of sign one that has
      the same eigenvalues, or ``None`` if the subspace is not isotypic

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: V = GammaG(Gamma0(43)).holomorphic_differentials().decomposition()[1]; V
        Subspace of dimension 2 of the space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma0(43)

    TESTS::

        sage: TestSuite(V).run()
    """
    def __init__(self, ambient, basis, symbols):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.differentials import HolomorphicDifferentialsSubspace
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: S = D.group()._cuspidal_symbols()
            sage: HolomorphicDifferentialsSubspace(D, matrix(QQ, [[1, 0, 0]]), S)
            Subspace of dimension 1 of the space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma0(43)
        """
        self._ambient = ambient
        self._basis_matrix = basis
        self._symbols = symbols

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: V = GammaG(Gamma0(43)).holomorphic_differentials().decomposition()[1]
            sage: loads(dumps(V)) == V
            True
        """
        return HolomorphicDifferentialsSubspace, (self._ambient, self._basis_matrix, self._symbols)

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(43)).holomorphic_differentials().decomposition()[0]  # indirect doctest
            Subspace of dimension 1 of the space of holomorphic differentials on the modular curve of Congruence Subgroup Gamma0(43)
        """
        return (f"Subspace of dimension {self.dimension()} of the space of holomorphic "
                f"differentials on the modular curve of {self._ambient._group}")

    def __eq__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: V, W = GammaG(Gamma0(43)).holomorphic_differentials().decomposition()
            sage: V == V, V == W, V == loads(dumps(V))
            (True, False, True)
        """
        return (type(other) is type(self) and self._ambient == other._ambient
                and self._basis_matrix.row_space() == other._basis_matrix.row_space())

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: V = GammaG(Gamma0(43)).holomorphic_differentials().decomposition()[1]
            sage: hash(V) == hash(loads(dumps(V)))
            True
        """
        return hash((self._ambient, self._basis_matrix.row_space()))

    def ambient(self):
        r"""
        Return the space of all holomorphic differentials.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: D.decomposition()[1].ambient() is D
            True
        """
        return self._ambient

    def basis_matrix(self):
        r"""
        Return the matrix whose rows contain the coordinates of the basis.

        The coordinates are given with respect to the basis of the space of all holomorphic
        differentials.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(43)).holomorphic_differentials().decomposition()[1].basis_matrix()
            [1 0 0]
            [0 1 1]
        """
        return self._basis_matrix

    def newform(self, names='a', proof=True):
        r"""
        Return the newform that has the same Hecke eigenvalues as this space.

        See :meth:`~modsym_gl2.space.ModularSymbolsSpace_gammaG.newform`.

        INPUT:

        - ``names`` -- string (default: ``'a'``); the name of the generator of the field of
          coefficients

        - ``proof`` -- boolean (default: ``True``); if it is ``False``, then only a few
          eigenvalues are compared

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: [V.newform() for V in GammaG(Gamma0(43)).holomorphic_differentials().decomposition()]
            [q - 2*q^2 - 2*q^3 + 2*q^4 - 4*q^5 + O(q^6),
             q + a*q^2 - a*q^3 + (-a + 2)*q^5 + O(q^6)]
        """
        if self._symbols is None:
            raise ValueError("this space is not one of the spaces of the decomposition")
        return self._symbols.newform(names, proof)


class HolomorphicDifferential(SageObject):
    r"""
    A holomorphic differential on a modular curve.

    This class should not be used directly, use the methods of
    :class:`HolomorphicDifferentials`.

    INPUT:

    - ``parent`` -- the space of all holomorphic differentials

    - ``v`` -- a vector of rational numbers, the coordinates with respect to the basis of the
      space

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: D = GammaG(Gamma0(43)).holomorphic_differentials('x,y,z')
        sage: v, w = D.basis()[:2]
        sage: v + 2*w
        ((x^3 + 2*x^2*y)/(3*x^3 + x*y^2 - y^3 + 4*x^2*z + 2*x*y*z - 2*y^2*z + 3*x*z^2 - 3*y*z^2)) d(y/x)
        sage: (v - w).vector(), -v == D([-1, 0, 0]), sum([v, w]) == v + w
        ((1, -1, 0), True, True)
        sage: v - v == 0, bool(v), bool(v - v)
        (True, True, False)
    """
    def __init__(self, parent, v):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.differentials import HolomorphicDifferential
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: HolomorphicDifferential(D, [1, 1/2, 0])
            ((x0^3 + 1/2*x0^2*x1)/(3*x0^3 + x0*x1^2 - x1^3 + 4*x0^2*x2 + 2*x0*x1*x2 - 2*x1^2*x2 + 3*x0*x2^2 - 3*x1*x2^2)) d(x1/x0)
            sage: HolomorphicDifferential(D, [1, 1/2])
            Traceback (most recent call last):
            ...
            ValueError: the differential must have 3 coordinates
        """
        v = vector(QQ, v)
        if len(v) != parent._genus:
            raise ValueError(f"the differential must have {parent._genus} coordinates")
        v.set_immutable()
        self._parent = parent
        self._vector = v

    def __reduce__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[1]
            sage: loads(dumps(w)) == w
            True
        """
        return HolomorphicDifferential, (self._parent, self._vector)

    def parent(self):
        r"""
        Return the space of all holomorphic differentials on the modular curve.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(16).holomorphic_differentials()
            sage: D.basis()[0].parent() is D
            True
        """
        return self._parent

    def vector(self):
        r"""
        Return the coordinates of this differential.

        They are given with respect to the basis of the space of all holomorphic
        differentials, see :meth:`HolomorphicDifferentials.basis`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(16).holomorphic_differentials()
            sage: (D.basis()[0] - 3*D.basis()[1]).vector()
            (1, -3)
        """
        return self._vector

    def polynomial(self):
        r"""
        Return the polynomial in the coordinates that belongs to this differential.

        OUTPUT:

        - if the model is canonical: the linear form `L` such that this differential is `L
          x_0^2 d(x_1/x_0) / C`, see :meth:`HolomorphicDifferentials.basis`. The zeros of the
          differential are the intersection of the model with the hyperplane `L = 0`.

        - if the model is hyperelliptic: the polynomial `P(x)` such that this differential is
          `P(x) dx/(2y + h(x))`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials('x,y,z')
            sage: D([1, 2, -1]).polynomial()
            x + 2*y - z
            sage: D = Gamma_ns_plus(16).holomorphic_differentials()
            sage: D([1, 2]).polynomial()
            2*x + 1
        """
        A = self._parent
        return A._ring.sum(c * m for c, m in zip(self._vector, A._monomials))

    def coefficient(self):
        r"""
        Return the function `R` such that this differential is `R \, dt`.

        Here `t` is the function returned by :meth:`variable`.

        OUTPUT: a quotient of polynomials in the coordinates of the model; if the model is
        canonical, then they are homogeneous of the same degree

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: w = GammaG(Gamma0(43)).holomorphic_differentials('x,y,z').basis()[0]
            sage: R = w.coefficient(); R
            x^3/(3*x^3 + x*y^2 - y^3 + 4*x^2*z + 2*x*y*z - 2*y^2*z + 3*x*z^2 - 3*y*z^2)
            sage: R.numerator().degree(), R.denominator().degree()
            (3, 3)
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[1]
            sage: w.coefficient()
            x/(2*y)
        """
        A = self._parent
        return FractionFieldElement(A._ring.fraction_field(), A._factor * self.polynomial(),
                                    A._denominator, coerce=False, reduce=False)

    def variable(self):
        r"""
        Return the function `t` such that this differential is `R \, dt`.

        Here `R` is the function returned by :meth:`coefficient`. If the model is canonical,
        then `t = x_1/x_0`. If it is hyperelliptic, then `t = x`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: GammaG(Gamma0(43)).holomorphic_differentials('x,y,z').basis()[0].variable()
            y/x
            sage: Gamma_ns_plus(16).holomorphic_differentials().basis()[0].variable()
            x
        """
        return self._parent._variable

    def q_expansion(self, prec=6):
        r"""
        Return the cusp form `f` such that this differential is `f \, dq/q`.

        INPUT:

        - ``prec`` -- positive integer (default: `6`)

        OUTPUT: a power series in `q = q_h`, see
        :meth:`~modsym_gl2.modular_forms.ModularFormsSpace_gammaG.q_expansion_basis`

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: D = GammaG(Gamma0(43)).holomorphic_differentials()
            sage: D.basis()[0].q_expansion(12)
            q^2 - q^3 - q^5 + q^7 - 2*q^8 + 2*q^10 + 2*q^11 + O(q^12)
            sage: (D.basis()[0] + D.basis()[1]).q_expansion(12)
            q - 2*q^3 + q^4 - 2*q^5 + q^6 - 2*q^8 + 5*q^10 + 3*q^11 + O(q^12)
        """
        A = self._parent
        f = A._transformation * vector(CuspForms(A._group, 2).q_expansion_basis(prec))
        return self._vector * f

    def expansion(self, P, prec=10):
        r"""
        Return the local expansion of this differential at a point.

        INPUT:

        - ``P`` -- a point of the model, see :meth:`HolomorphicDifferentials.local_parameter`

        - ``prec`` -- positive integer (default: `10`)

        OUTPUT: a power series `a(t)` modulo `t^n`, where `n` is ``prec``, such that this
        differential is `a(t) \, dt`, where `t` is the local parameter of
        :meth:`HolomorphicDifferentials.local_parameter`

        If the coordinates of `P` are in a finite field of characteristic `p`, then this is the
        expansion of the reduction of the differential modulo `p`; the coordinates of the
        differential must be `p`-adic integers.

        EXAMPLES:

        At the cusp at infinity of `X_0(43)`, the local expansion agrees with the Fourier
        expansion::

            sage: from modsym_gl2.all import *
            sage: G = GammaG(Gamma0(43))
            sage: D = G.holomorphic_differentials()
            sage: w = D.basis()[1]
            sage: P = [0, 1, 0]
            sage: t = D.local_parameter(P); t
            x0/x1
            sage: a = w.expansion(P, 8); a
            1 - t - 4*t^2 + 9*t^3 + 9*t^4 - 62*t^5 + 34*t^6 + 336*t^7 + O(t^8)
            sage: X, T = G.canonical_model(transformation=True)
            sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(10))
            sage: q = f[0].parent().gen()
            sage: s = t(*f); s
            q + q^3 - q^4 + q^5 - q^6 + q^7 - 3*q^8 + O(q^9)
            sage: a(s) * q * s.derivative() - w.q_expansion(10)
            O(q^9)

        The expansion at a quadratic point, and the expansion modulo `3` at a point over
        `\GF{3}`::

            sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
            sage: D = G.holomorphic_differentials()
            sage: w = D.decomposition()[1].basis()[0]; w.polynomial()
            x0
            sage: P, = G.heegner_points(-7)
            sage: w.expansion(P, 4)
            (-1/14*a + 5/14)*t + (-12/343*a + 213/1372)*t^2 + (-8667/38416*a + 10805/9604)*t^3 + O(t^4)
            sage: P = list(D.vanishing_orders(3))[0]; P
            (2, 2, 0, 1, 0, 0)
            sage: w.expansion(P, 4)
            1 + 2*t^2 + O(t^4)

        TESTS::

            sage: (w / 3).expansion(P, 4)
            Traceback (most recent call last):
            ...
            ValueError: the coordinates of the differential must be 3-adic integers
        """
        A = self._parent
        E = A._expansions(A._coordinates(P), prec)
        K = E[0].base_ring()
        p = K.characteristic()
        if p and any(c.valuation(p) < 0 for c in self._vector):
            raise ValueError(f"the coordinates of the differential must be {p}-adic integers")
        return sum((K(c) * a for c, a in zip(self._vector, E) if c), E[0].parent()(0, prec))

    def tiny_integral(self, P, Q, p=None, prec=20):
        r"""
        Return the integral of this differential between two points in the same residue disc.

        See :meth:`HolomorphicDifferentials.tiny_integrals`.

        INPUT:

        - ``P``, ``Q`` -- points of the model whose coordinates are rational numbers or
          `p`-adic numbers; their reductions modulo `p` must be equal

        - ``p`` -- an odd prime number that does not divide the level (default: the prime
          number of the `p`-adic numbers); the model must have good reduction at `p`

        - ``prec`` -- positive integer (default: `20`); the absolute precision of the result

        OUTPUT: the `p`-adic number `\int_P^Q \omega`, where `\omega` is this differential

        EXAMPLES:

        Two rational points of `X_{\mathrm{ns}}^+(17)` that are congruent modulo `3`::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(17).holomorphic_differentials()
            sage: P = [-2/5, 4/5, 2/5, 3/5, 6/5, 1]
            sage: Q = [-1, -1, 1, 0, 0, 1]
            sage: w = D.basis()[0]
            sage: w.tiny_integral(P, Q, 3, 10)
            2*3 + 3^2 + 3^5 + 3^6 + 2*3^7 + 2*3^8 + 2*3^9 + O(3^10)
            sage: w.tiny_integral(Q, P, 3, 10) + w.tiny_integral(P, Q, 3, 10)
            O(3^10)
        """
        return (self._vector * self._parent.tiny_integrals(P, Q, p, prec)).add_bigoh(prec)

    def is_zero(self):
        r"""
        Return whether this differential is zero.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[0]
            sage: w.is_zero(), (w - w).is_zero()
            (False, True)
        """
        return self._vector.is_zero()

    def __bool__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[0]
            sage: bool(w), bool(0*w)
            (True, False)
        """
        return not self.is_zero()

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(16).holomorphic_differentials()
            sage: D([0, 1]), D(0)  # indirect doctest
            ((x/(2*y)) d(x), 0)
        """
        if self.is_zero():
            return '0'
        return f'({self.coefficient()}) d({self.variable()})'

    def _latex_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: D = Gamma_ns_plus(16).holomorphic_differentials()
            sage: latex(D.basis()[1]), latex(D(0))
            (\left( \frac{x}{2 y} \right) \, d\left( x \right), 0)
        """
        if self.is_zero():
            return '0'
        return (r'\left(' + latex(self.coefficient()) + r'\right) \, d\left('
                + latex(self.variable()) + r'\right)')

    def _check(self, other):
        r"""
        Raise an error if ``other`` is a differential on another modular curve.

        TESTS::

            sage: from modsym_gl2.all import *
            sage: v = Gamma_ns_plus(16).holomorphic_differentials().basis()[0]
            sage: w = GammaG(Gamma0(37)).holomorphic_differentials().basis()[0]
            sage: v + w
            Traceback (most recent call last):
            ...
            TypeError: the differentials belong to different modular curves
        """
        if other._parent != self._parent:
            raise TypeError("the differentials belong to different modular curves")

    def __add__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: v, w = Gamma_ns_plus(16).holomorphic_differentials().basis()
            sage: (v + w).vector(), (0 + v).vector(), (v + 0).vector()
            ((1, 1), (1, 0), (1, 0))
        """
        if isinstance(other, HolomorphicDifferential):
            self._check(other)
            return HolomorphicDifferential(self._parent, self._vector + other._vector)
        if other == 0:
            return self
        return NotImplemented

    __radd__ = __add__

    def __neg__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[1]
            sage: (-w).vector()
            (0, -1)
        """
        return HolomorphicDifferential(self._parent, -self._vector)

    def __sub__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: v, w = Gamma_ns_plus(16).holomorphic_differentials().basis()
            sage: (v - w).vector(), (v - 0).vector()
            ((1, -1), (1, 0))
        """
        if isinstance(other, HolomorphicDifferential):
            self._check(other)
            return HolomorphicDifferential(self._parent, self._vector - other._vector)
        if other == 0:
            return self
        return NotImplemented

    def __rsub__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[1]
            sage: (0 - w).vector()
            (0, -1)
        """
        if other == 0:
            return -self
        return NotImplemented

    def __mul__(self, c):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[1]
            sage: (w * 2).vector(), (-1/3 * w).vector()
            ((0, 2), (0, -1/3))
        """
        try:
            c = QQ(c)
        except (TypeError, ValueError):
            return NotImplemented
        return HolomorphicDifferential(self._parent, c * self._vector)

    __rmul__ = __mul__

    def __truediv__(self, c):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: w = Gamma_ns_plus(16).holomorphic_differentials().basis()[1]
            sage: (w / 2).vector()
            (0, 1/2)
        """
        return self * (1 / QQ(c))

    def __eq__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: v, w = Gamma_ns_plus(16).holomorphic_differentials().basis()
            sage: v == w, v == v + 0*w, v - v == 0, v == 0
            (False, True, True, False)
        """
        if isinstance(other, HolomorphicDifferential):
            return self._parent == other._parent and self._vector == other._vector
        return self.is_zero() and other == 0

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: v, w = Gamma_ns_plus(16).holomorphic_differentials().basis()
            sage: v != w, v != v
            (True, False)
        """
        return not self == other

    def __hash__(self):
        r"""
        The zero differential is equal to `0`, so it has the same hash.

        TESTS::

            sage: from modsym_gl2.all import *
            sage: v, w = Gamma_ns_plus(16).holomorphic_differentials().basis()
            sage: hash(v) == hash(loads(dumps(v))), hash(v - v) == hash(0)
            (True, True)
        """
        if self.is_zero():
            return hash(0)
        return hash((self._parent, self._vector))


@quiet
def _integral_basis(B):
    r"""
    Return a reduced basis of the integral vectors in the space that is spanned by the rows of
    a matrix.

    INPUT:

    - ``B`` -- a rational matrix of full rank

    OUTPUT: a rational matrix with integral entries; its rows are an LLL-reduced basis of the
    lattice of integral vectors in the row space of ``B``, and the first entry that is not zero
    is positive in each row

    EXAMPLES::

        sage: from modsym_gl2.differentials import _integral_basis
        sage: _integral_basis(matrix(QQ, [[1, 0, 2/3], [0, 1, -1/3]]))
        [ 1 -1  1]
        [ 1  2  0]
    """
    B = (B.denominator() * B).change_ring(ZZ).saturation().LLL()
    return matrix(QQ, [v if next(a for a in v if a) > 0 else -v for v in B.rows()])


def _strassmann(rows, errors):
    r"""
    Return the smallest Strassmann number of the nonzero linear combinations of some power
    series with `p`-adic coefficients.

    INPUT:

    - ``rows`` -- a nonempty list of lists of the same length `m`; the entries are elements
      of `\QQ_p`, the coefficients of `z, z^2, \ldots, z^m` in power series `f_i`, which are
      linearly independent

    - ``errors`` -- a list of integers `e_i`; the coefficients of `z^j` in `f_i` for `j > m`
      have valuations of at least `e_i`

    OUTPUT: a pair ``(n, f)``. Let `M` be the `\ZZ_p`-module of the linear combinations of
    the series `f_i` whose coefficients are `p`-adic integers. Then `n` is the smallest
    degree of the reduction of a series in `M` modulo `p`, and ``f`` is the list of the
    coefficients of `z, \ldots, z^m` of a series in `M` where it is attained. An error is
    raised if the precision is too small to compute `n`.

    ALGORITHM:

    Gaussian elimination: we divide each series by a power of `p`, such that its
    coefficients are integral and one of them is a unit, choose such a coefficient as the
    pivot, and remove this coefficient from the other series. The reductions of the
    resulting series are linearly independent, so they are a basis of the reduction of `M`.

    EXAMPLES:

    The series `z + z^3` and `z + 3z^2 + z^3` have the same reduction modulo `3`, of degree
    three. Their difference, divided by `3`, is `z^2`; so the smallest degree is two::

        sage: from modsym_gl2.differentials import _strassmann
        sage: K = Qp(3, 10)
        sage: n, f = _strassmann([[K(1), K(0), K(1)], [K(1), K(3), K(1)]], [10, 10]); n
        2
        sage: [c.residue() for c in f]
        [0, 1, 0]

    TESTS::

        sage: _strassmann([[K(3), K(9), K(0)]], [1])
        Traceback (most recent call last):
        ...
        PrecisionError: the precision is too small, use a larger value of prec
    """
    K = rows[0][0].parent()
    p = K.prime()
    precision_error = PrecisionError("the precision is too small, use a larger value of prec")
    rows = [(list(row), ZZ(e)) for row, e in zip(rows, errors)]
    basis = []
    while rows:
        normalized = []
        for row, e in rows:
            valuations = [c.valuation() for c in row if not c.is_zero()]
            if not valuations:
                raise precision_error
            v = min(valuations)
            row = [c / K(p)**v for c in row]
            e -= v
            if e < 1 or any(c.precision_absolute() < 1 for c in row):
                raise precision_error
            normalized.append((row, e))
        (row, e), rows = normalized[0], normalized[1:]
        j = next(j for j, c in enumerate(row) if c.valuation() == 0)
        u = row[j]
        row = [c / u for c in row]
        basis.append((row, e))
        rows = [([c - s[j] * d for c, d in zip(s, row)], min(es, e + s[j].valuation())) for s, es in rows]
    m = len(basis[0][0])
    B = matrix(GF(p), [[c.residue() for c in row] for row, _ in basis])
    # the smallest degree is the largest pivot in the reversed order of the columns
    E = B.matrix_from_columns(range(m - 1, -1, -1)).echelon_form()
    k = max(E.pivots())
    u = B.solve_left(vector(GF(p), list(reversed(E.row(E.pivots().index(k))))))
    f = [sum(K(ZZ(a)) * row[i] for a, (row, _) in zip(u, basis)) for i in range(m)]
    return m - k, f


def _theta(P, f):
    r"""
    Return the derivative `q \frac{d}{dq}` of a power series.

    INPUT:

    - ``P`` -- an instance of :class:`~modsym_gl2.curve.PowerSeriesProducts`

    - ``f`` -- a polynomial that represents a power series, see
      :class:`~modsym_gl2.curve.PowerSeriesProducts`

    EXAMPLES::

        sage: from modsym_gl2.curve import PowerSeriesProducts
        sage: from modsym_gl2.differentials import _theta
        sage: P = PowerSeriesProducts(matrix(ZZ, [[1, 2, 3, 4, 5, 6]]), 3)
        sage: P._unpack(_theta(P, P._pack([1, 2, 3, 4, 5, 6])))
        [0, 0, 3, 4, 10, 12]
    """
    phi = P._phi
    return P._pack([(i // phi) * c for i, c in enumerate(P._unpack(f))])

