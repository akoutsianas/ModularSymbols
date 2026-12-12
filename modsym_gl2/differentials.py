r"""
Holomorphic differentials on modular curves

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` whose determinants are all units modulo `N`, such
that the modular curve `X_G` has genus `g \ge 2`. The holomorphic differentials on `X_G` are
the forms `f \, dq/q`, where `f` is a cusp form of weight two on `\Gamma_G`, and `q = q_h` is
the variable of the Fourier expansions, see
:meth:`~modsym_gl2.modular_forms.ModularFormsSpace_gammaG.q_expansion_basis`. This file writes
them as differential forms in the coordinates of the models of :mod:`modsym_gl2.curve`, and it
decomposes them under the Hecke operators.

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
from sage.modules.free_module import VectorSpace
from sage.modules.free_module_element import vector
from sage.rings.fast_arith import prime_range
from sage.rings.fraction_field_element import FractionFieldElement
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.schemes.projective.projective_space import ProjectiveSpace
from sage.structure.sage_object import SageObject

from .j_map import CanonicalCoordinates
from .modular_forms import CuspForms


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
            C = _cubic(group, R)
            # write C = c*D, where c > 0 and D has coprime integral coefficients
            c = gcd(C.coefficients())
            self._variable = x[1] / x[0]
            self._denominator = ~c * C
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
            H = A._hecke_matrix(p)
            for i, S in enumerate(symbols):
                if spaces[i].dimension() > S.dimension():
                    P = S.hecke_polynomial(p).radical()
                    spaces[i] = spaces[i].intersection(P(H).left_kernel())
        return [HolomorphicDifferentialsSubspace(A, _integral_basis(V.basis_matrix()), S)
                for V, S in zip(spaces, symbols)]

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


class HolomorphicDifferentialsSubspace(HolomorphicDifferentials):
    r"""
    A subspace of the space of holomorphic differentials on a modular curve that belongs to a
    system of Hecke eigenvalues.

    This class should not be used directly, use
    :meth:`HolomorphicDifferentials.decomposition`.

    INPUT:

    - ``ambient`` -- the space of all holomorphic differentials

    - ``basis`` -- a rational matrix; its rows are a basis of the subspace, with respect to
      the basis of ``ambient``

    - ``symbols`` -- the isotypic subspace of the cuspidal modular symbols of sign one that has
      the same eigenvalues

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


def _cubic(group, R):
    r"""
    Return the cubic form `C` of the differentials on a canonical model.

    The differentials are `x_i x_0^2 d(x_1/x_0) / C(x_0, \ldots, x_{g - 1})`, see
    :mod:`modsym_gl2.differentials`.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`; the modular curve must not be
      hyperelliptic

    - ``R`` -- a polynomial ring over `\QQ` with `g` variables

    OUTPUT: a homogeneous polynomial of degree three in ``R``

    EXAMPLES:

    The modular curve `X_{\mathrm{ns}}^+(13)` is a plane quartic `F = 0`, and `C` is a
    multiple of `\partial F/\partial z`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.differentials import _cubic
        sage: G = Gamma_ns_plus(13)
        sage: R.<x,y,z> = QQ[]
        sage: C = _cubic(G, R); C
        -2/13*x^3 + 2/13*x^2*y - 2/13*x*y^2 + 1/13*y^3 - 2/13*y^2*z + 3/13*x*z^2
        sage: F, = G.canonical_model('x,y,z').defining_polynomials()
        sage: C / R(F).derivative(z)
        -1/13

    The formula `W = C(f_0, \ldots, f_{g - 1})`::

        sage: G = Gamma_ns(11)
        sage: R = PolynomialRing(QQ, 'x', 4)
        sage: C = _cubic(G, R)
        sage: X, T = G.canonical_model(transformation=True)
        sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(50))
        sage: q = f[0].parent().gen()
        sage: W = f[0] * q * f[1].derivative() - f[1] * q * f[0].derivative()
        sage: C(*f) == W
        True
    """
    g = R.ngens()
    # the first 6*g - 2 Fourier coefficients prove the formula
    coordinates = CanonicalCoordinates(group, 6*g - 2)
    P = coordinates._series
    f0, f1 = coordinates._forms[:2]
    W = P._multiply(f0, _theta(P, f1)) - P._multiply(f1, _theta(P, f0))
    monomials = coordinates.basis(3)
    M = matrix(QQ, [P._unpack(f) for _, f in monomials])
    try:
        c = M.solve_left(vector(QQ, P._unpack(W)))
    except ValueError:
        raise RuntimeError("the differentials could not be computed")
    # The cusp forms were multiplied by a constant s, so W was multiplied by s^2, and the
    # monomials by s^3.
    return coordinates._scale * R.sum(a * R.monomial(*m) for a, (m, _) in zip(c, monomials))
