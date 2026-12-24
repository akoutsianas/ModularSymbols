r"""
Jacobi inversion on modular curves

Let `G` be a subgroup of `\GL_2(\ZZ/N\ZZ)` such that the modular curve `X_G` has a canonical or
hyperelliptic model over `\QQ`, and let `g \geq 2` be its genus. Let `A` be the Abel-Jacobi map
of :mod:`modsym_gl2.abel_jacobi`, whose base point is the cusp `\infty`. By the theorem of Jacobi,
for every point `z` of the Jacobian `J(\CC) = \CC^g/\Lambda` and every effective divisor `B` of
degree `g` there is an effective divisor `D` of degree `g` such that `A(D) - A(B) = z`. It is
unique if `D` is not special, that is, if no holomorphic differential vanishes on `D`. This is
true for all `z` outside a subset of dimension `g - 2`.

If `z` is the image of a divisor of degree zero over `\QQ`, and if `B` is defined over `\QQ`,
then so is `D`, since its conjugates have the same image. So `D` is the effective divisor of
degree `g` in the class of `B` plus this divisor. It shows, for example, whether the class
contains an effective divisor of a smaller degree.

The method :meth:`~modsym_gl2.abel_jacobi.AbelJacobiMap.jacobi_inversion` computes `D`
numerically, and :meth:`~modsym_gl2.abel_jacobi.AbelJacobiMap.effective_divisor` returns it
as a sum of closed points over `\QQ`.

EXAMPLES:

The Jacobian of `X_0(43)` has a subgroup `\ZZ \times \ZZ/7\ZZ` of finite index. The divisor
`E` has infinite order, and `T` has order seven::

    sage: from modsym_gl2.all import *
    sage: G = GammaG(Gamma0(43))
    sage: E, = G.mordell_weil_subgroup(); E
    (-3/2 : 1 : 1) - (0 : 1 : 0)
    sage: (n, T), = G.mordell_weil_torsion(); n, T
    (7, (0 : 1 : 0) - (0 : 0 : 1))

The cusp `\infty` is `(0 : 1 : 0)`. The effective divisor of degree three in the class of
`E + 3 \infty` is `(-3/2 : 1 : 1) + 2 \infty`, of course, but the classes of `T + 3 \infty`
and `E + T + 3 \infty` contain points of degree two and three::

    sage: A = G.abel_jacobi_map(100)
    sage: A.effective_divisor(E)
    (-3/2 : 1 : 1) + 2*(0 : 1 : 0)
    sage: A.effective_divisor(T)
    (-3/2 : 1 : 1) + {(1 : 1/2*a - 1 : 1) | a^2 - a + 18 = 0}
    sage: A.effective_divisor(E + T)
    {(-1/172*a^2 + 11/172*a - 19/86 : 3/215*a^2 + 2/43*a - 3/43 : 1) | a^3 - a^2 + 100*a + 380 = 0}

The method ``jacobi_inversion`` returns the divisor `D` as a list of points of the model over
`\CC`, with their multiplicities. Its argument can be any point of `\CC^g`::

    sage: z = vector(CC, [0.1, 0.2*I, 0.3])
    sage: D = A.jacobi_inversion(z); [m for m, _ in D]
    [1, 1, 1]
    sage: A.effective_divisor(z)
    Traceback (most recent call last):
    ...
    ValueError: the points of the divisor could not be recognized over QQ, it may not be defined over QQ, or a larger precision is needed

ALGORITHM:

*Charts.* Let `j` be the number of a coset of `\pm \Gamma_G` in `\SL_2(\ZZ)`, let `\gamma_j` be
an element of it, and let `h` be the width of the cusp `\gamma_j(\infty)`. Let `Q = e^{2 \pi i
(\tau + t)/h}`, where `t` is as in :meth:`~modsym_gl2.heegner.HeegnerPoints._cusps`. Then

.. MATH::

    \int_\infty^{\gamma_j \tau} \omega = \int_\infty^{\gamma_j(\infty)} \omega
    + \frac{h}{h_\infty} \sum_{n \geq 1} \frac{b_n}{n} Q^n,

as in :mod:`modsym_gl2.abel_jacobi`, where the `b_n` are the Fourier coefficients of the
differential `\omega` at the cusp. So `Q` is a coordinate near the image of `\gamma_j \tau`, and
also at the cusp itself, where `Q = 0`, and the derivatives of the integrals are power series in
`Q`. We describe each point by such a pair `(j, Q)`, with `\tau` in the fundamental domain of
`\SL_2(\ZZ)`, so that the series converge fast.

*The path.* We start with a random effective divisor `D_0` of degree `g`, whose image is `z_0`,
and replace `z` by a point `z + \lambda`, where `\lambda \in \Lambda`, such that `z + \lambda -
z_0` is small. Then we follow the effective divisors of degree `g` whose images are `z_0 + s (z
+ \lambda - z_0)`, from `s = 0` to `s = 1`, in small steps. In each step, Newton's method in
the coordinates `Q` of the `g` points corrects the divisor, with the differences of the images
reduced modulo `\Lambda`. The step becomes larger if Newton's method converges fast, and
smaller if it does not converge.

*The end of the path.* The coordinates `Q` of the points are not coordinates of the symmetric
power of `X_G` where two points coincide, and `Q` is not a coordinate of `X_G` at its elliptic
points. If `D` has such points, then Newton's method converges slowly near `s = 1`. So at the
end of the path, we replace points that are close to each other by one point with a
multiplicity, and points close to elliptic points by these points. If this is right, then the
Gauss-Newton method for the remaining coordinates converges fast, also with the precision of
the Abel-Jacobi map, to which we refine the divisor at last. Otherwise we try fewer
replacements, and then another random path.

*Uniqueness.* The divisor `D = \sum_P m_P P` is not special if and only if the conditions
that a differential vanishes to the order `m_P` at the points `P` are independent. These
conditions are given by the values of the differentials and of their derivatives at the
points, and we check that their matrix has rank `g`.

*Recognition.* Let `D` be defined over `\QQ`. The points with the same multiplicity form a
divisor over `\QQ`. Let `x` be a quotient of two linear forms in the coordinates, with small
random coefficients, that takes different values at its points `P_1, \ldots, P_n`. Then the
polynomial `\prod_i (T - x(P_i))` has rational coefficients, and so have the polynomials `v` of
degree at most `n - 1` such that `v(x(P_i))` is a given coordinate of `P_i`, divided by the
denominator of `x`. We recognize the coefficients as rational numbers with continued
fractions, factor the first polynomial, and get the closed points over `\QQ`. They are checked
exactly: their coordinates must satisfy the equations of the model. We also check that their
conjugates are the points of `D`.

The divisor `D` is computed numerically, as the Abel-Jacobi map, so the equation `A(D) - A(B) =
z` is not proved. If the divisor is recognized over `\QQ`, then its points are proved to be on
the model.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from math import floor
from random import Random

from sage.matrix.constructor import matrix
from sage.misc.verbose import verbose
from sage.modules.free_module_element import vector
from sage.rings.complex_double import CDF
from sage.rings.complex_mpfr import ComplexField
from sage.rings.number_field.number_field import NumberField
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from .abel_jacobi import _reduce
from .elliptic_curve_map import _rational
from .heegner import MAX_MEMORY, _number_of_terms

# the precision in bits of the computations along the path
TRACKING_BITS = 64

# the series are evaluated at points tau of the fundamental domain, whose imaginary part is at
# least sqrt(3)/2; this is the bound that is used for the number of terms
MIN_IMAGINARY_PART = 0.8

# the number of random paths that are tried
ATTEMPTS = 4

# the largest distance of points that are replaced by one point with a multiplicity, see
# AbelJacobiMap._distance, and the largest distance of tau from an elliptic point that is
# replaced by this point
CLUSTER_DISTANCE = 1e-2
ELLIPTIC_DISTANCE = 0.05


def _multiply(x, y):
    r"""
    Return the product of two matrices that are given as 4-tuples.

    EXAMPLES::

        sage: from modsym_gl2.jacobi_inversion import _multiply
        sage: _multiply((1, 2, 3, 4), (0, -1, 1, 0))
        (2, -1, 4, -3)
    """
    a, b, c, d = x
    e, f, g, h = y
    return (a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h)


class Charts:
    r"""
    The Abel-Jacobi map near the points of a modular curve.

    See :mod:`modsym_gl2.jacobi_inversion`. A point of the modular curve is given by a pair
    `(j, Q)`. Here `j` is the number of a coset of `\pm \Gamma_G` in `\SL_2(\ZZ)`, and the point
    is the image of `\gamma_j \tau`, where `\gamma_j` is the lift of the coset in the Abel-Jacobi
    map, and `Q = e^{2 \pi i (\tau + t)/h}`. A divisor is a list of tuples `(j, Q, m, n)`; here
    `m` is the multiplicity of the point, and `n = 0` if the point can move, otherwise `n` is
    the order of the point as an elliptic point, or `1`.

    INPUT:

    - ``A`` -- an Abel-Jacobi map, see :class:`~modsym_gl2.abel_jacobi.AbelJacobiMap`

    - ``bits`` -- integer; the precision in bits, at most that of the internal computations of
      ``A``

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.jacobi_inversion import Charts
        sage: A = GammaG(Gamma0(43)).abel_jacobi_map()
        sage: X = Charts(A, 64)

    The integral from `\infty` to the image of `\tau`, computed with the chart, is the image of
    `\tau`::

        sage: tau = CC(0.1, 0.02)
        sage: gamma, tau0 = X._reduce_tau(tau)
        sage: j = A._coset(gamma); Q = X.parameter(j, tau0)
        sage: max(abs(x) for x in X._reduce_vector(X.integral(j, Q) - A(tau).change_ring(X._C))) < 1e-14
        True
    """
    def __init__(self, A, bits):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(Gamma_sp_plus(11).abel_jacobi_map(), 64)
            sage: X._bits, X._genus, X._scale > 0
            (64, 2, True)
        """
        self._A = A
        self._bits = bits
        self._genus = A._genus
        C = self._C = ComplexField(bits)
        H = A._heegner
        self._level = int(H._space._eisenstein().level())
        self._two_pi_i = 2 * C.pi() * C.gen()
        P = A._group.period_matrix(A._bits)
        self._periods = P.change_ring(C)
        self._inverse = A._inverse_period_matrix().change_ring(RealField(bits))
        self._scale = max(abs(z) for z in self._periods.list())
        # the polynomials of the integrals for the pairs (k, d), and the integrals from infinity
        # to the cusps of the cosets
        self._series = {}
        self._derivatives = {}
        self._cusp = {}
        self._elliptic = {n: H._elliptic_action(D) for n, D in ((2, -4), (3, -3))}

    ###########################################################################
    # the coordinates
    ###########################################################################

    def _width(self, j):
        r"""
        Return the width of the cusp of a coset, and the number ``t``.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(GammaG(Gamma0(43)).abel_jacobi_map(), 64)
            sage: X._width(0), X._width(1)
            ((1, 0), (43, 0))
        """
        k, _, t = self._A._cosets[j]
        return self._A._cusps[k][1], t

    def parameter(self, j, tau):
        r"""
        Return the coordinate `Q` of the image of `\gamma_j \tau`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(GammaG(Gamma0(43)).abel_jacobi_map(), 64)
            sage: Q = X.parameter(1, CC(0.3, 1)); abs(X.tau(1, Q) - CC(0.3, 1)) < 1e-15
            True
        """
        h, t = self._width(j)
        return (self._two_pi_i * (self._C(tau) + t) / h).exp()

    def tau(self, j, Q):
        r"""
        Return a point `\tau` such that `Q` is the coordinate of the image of `\gamma_j \tau`.

        The point is unique up to a multiple of the width of the cusp.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(Gamma_sp_plus(11).abel_jacobi_map(), 64)
            sage: X.tau(5, X.parameter(5, CC(0.2, 0.9)))  # abs tol 1e-15
            0.2 + 0.9*I
        """
        h, t = self._width(j)
        return self._C(Q).log() * h / self._two_pi_i - t

    def _reduce_tau(self, tau):
        r"""
        Return `\gamma \in \SL_2(\ZZ)` and the point `\tau_0 = \gamma^{-1} \tau` of the
        fundamental domain, see :func:`~modsym_gl2.abel_jacobi._reduce`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(Gamma_sp_plus(11).abel_jacobi_map(), 64)
            sage: X._reduce_tau(CC(0.5, 0.1))  # abs tol 1e-15
            ((1, 0, 2, 1), -0.5 + 2.5*I)
        """
        return _reduce(self._C(tau))

    def move(self, j, Q):
        r"""
        Return the pair `(j', Q')` of the same point whose `\tau` is in the fundamental domain.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: A = Gamma_sp_plus(11).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: tau = CC(0.4, 0.3); j, R = X.move(5, X.parameter(5, tau))
            sage: abs(R) <= X.radius(j)
            True

        The integral from `\infty` to the point, in the new chart, is its image::

            sage: a, b, c, d = A._lifts[5]
            sage: z = X.integral(j, R) - A((a*tau + b) / (c*tau + d)).change_ring(X._C)
            sage: max(abs(x) for x in X._reduce_vector(z)) < 1e-14
            True
        """
        if not Q:
            return j, Q
        gamma, tau0 = self._reduce_tau(self.tau(j, Q))
        k = self._A._coset(_multiply(self._A._lifts[j], gamma))
        return k, self.parameter(k, tau0)

    def radius(self, j):
        r"""
        Return the largest absolute value of `Q` for points `\tau` of the fundamental domain.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(GammaG(Gamma0(43)).abel_jacobi_map(), 64)
            sage: X.radius(0), X.radius(1)  # abs tol 1e-15
            (0.00433342050998313, 0.881135253885168)
        """
        h, _ = self._width(j)
        R = RealField(self._bits)
        return (-R.pi() * R(3).sqrt() / h).exp()

    def random_point(self, rng):
        r"""
        Return a random point.

        INPUT:

        - ``rng`` -- a random number generator of the module ``random``

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: from random import Random
            sage: X = Charts(Gamma_sp_plus(11).abel_jacobi_map(), 64)
            sage: j, Q = X.random_point(Random(int(1))); abs(Q) <= X.radius(j)
            True
        """
        j = rng.randrange(len(self._A._lifts))
        tau = self._C(rng.uniform(-0.5, 0.5), rng.uniform(1, 2))
        return self.move(j, self.parameter(j, tau))

    ###########################################################################
    # the integrals
    ###########################################################################

    def _polynomials(self, j):
        r"""
        Return the polynomials in `Q` of the integrals from the cusp of a coset, see
        :mod:`modsym_gl2.jacobi_inversion`.

        OUTPUT: a list of polynomials over a complex field, one for each differential

        EXAMPLES:

        The first coefficients of the integrals at the cusp `\infty` of `X_0(37)` are those of
        the differentials `f \, dq/q` of the model, divided by `n`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: G = GammaG(Gamma0(37))
            sage: X = Charts(G.abel_jacobi_map(), 64)
            sage: [p.list()[:4] for p in X._polynomials(0)]  # abs tol 1e-15
            [[0.0, 1.0, 0.0, 0.333333333333333], [0.0, -1.0, 0.5, 0.333333333333333]]
            sage: [w.q_expansion(4) for w in G.holomorphic_differentials().basis()]
            [q + q^3 + O(q^4), -q + q^2 + q^3 + O(q^4)]
        """
        k, d, _ = self._A._cosets[j]
        key = (k, d)
        if key not in self._series:
            A = self._A
            H = A._heegner
            C = self._C
            h = A._cusps[k][1]
            # the expansions are computed only once, for the internal precision of the map and with
            # room for the size of the coefficients; each chart uses the terms that it needs
            total = _number_of_terms(max(self._bits, A._bits) + 40, h, MIN_IMAGINARY_PART)
            while True:
                if H._memory(total) > MAX_MEMORY:
                    raise ArithmeticError("too many Fourier coefficients are needed")
                M, denominator, exponents = H._fourier_coefficients(k, total + 1)
                e = len(exponents)
                zeta = [(self._two_pi_i * (d*m % self._level) / self._level).exp() for m in exponents]
                factor = C(h) / (A._width * denominator)
                coefficients = [[factor * sum(row[r*e + i] * z for i, z in enumerate(zeta)) for r in range(total + 1)]
                                for row in M.rows()]
                size = max(abs(c) for row in coefficients for c in row)
                extra = int(RealField(53)(size * total / self._scale + 1).log2()) + 10
                n = _number_of_terms(self._bits + extra, h, MIN_IMAGINARY_PART)
                if n <= total:
                    break
                total = n
            R = PolynomialRing(C, 'Q')
            self._series[key] = [R([0] + [row[r] / r for r in range(1, n + 1)]) for row in coefficients]
        return self._series[key]

    def _cusp_integral(self, j):
        r"""
        Return the integral from `\infty` to the cusp `\gamma_j(\infty)`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(GammaG(Gamma0(43)).abel_jacobi_map(), 64)
            sage: X._cusp_integral(0)
            (0.000000000000000000, 0.000000000000000000, 0.000000000000000000)
        """
        if j not in self._cusp:
            a, _, c, _ = self._A._lifts[j]
            z, = self._A._cusp_integrals([(a, c)])
            self._cusp[j] = z.change_ring(self._C)
        return self._cusp[j]

    def integral(self, j, Q):
        r"""
        Return the integral from `\infty` to the point `(j, Q)`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: A = Gamma_sp_plus(11).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: j = 7; a, b, c, d = A._lifts[j]; tau = CC(0.1, 1.2)
            sage: z = X.integral(j, X.parameter(j, tau)) - A((a*tau + b) / (c*tau + d)).change_ring(X._C)
            sage: max(abs(x) for x in X._reduce_vector(z)) < 1e-14
            True
        """
        Q = self._C(Q)
        return self._cusp_integral(j) + vector(self._C, [p(Q) for p in self._polynomials(j)])

    def derivative(self, j, Q, r=0):
        r"""
        Return the `r`-th derivative of the derivative of the integrals with respect to `Q`.

        For `r = 0`, these are the differentials at the point, divided by `dQ`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(Gamma_sp_plus(11).abel_jacobi_map(), 64)
            sage: Q = X.parameter(3, CC(0, 1)); eps = 1e-8
            sage: abs((X.integral(3, Q + eps) - X.integral(3, Q)) / eps - X.derivative(3, Q)) < 1e-6
            True
        """
        key = (self._A._cosets[j][:2], r)
        if key not in self._derivatives:
            self._derivatives[key] = [p.derivative(r + 1) for p in self._polynomials(j)]
        Q = self._C(Q)
        return vector(self._C, [p(Q) for p in self._derivatives[key]])

    def coordinates(self, j, Q, n=1):
        r"""
        Return the homogeneous coordinates of a point of the model.

        INPUT:

        - ``j``, ``Q`` -- a point

        - ``n`` -- integer (default: `1`); the order of the point as an elliptic point

        EXAMPLES:

        The cusps `\infty` and `0` of `X_0(43)`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: X = Charts(GammaG(Gamma0(43)).abel_jacobi_map(), 64)
            sage: X.coordinates(0, 0), X.coordinates(1, 0)  # abs tol 1e-15
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        """
        H = self._A._heegner
        if n > 1:
            (u, v), = H._differentials_at([(self.tau(j, Q), j, n)], self._bits)
            u, v = u.change_ring(self._C), v.change_ring(self._C)
        else:
            u, v = self.derivative(j, Q), self.derivative(j, Q, 1)
        P = H._homogeneous_coordinates(u, v)
        # normalize with a coordinate that is not small
        if H._hyperelliptic:
            c = P[2] if abs(P[2]) >= abs(P[0]) * 2.0**(-self._bits // 2) else P[0]
            return [P[0] / c, P[1] / c**(self._genus + 1), P[2] / c]
        c = next(x for x in reversed(P) if abs(x) >= max(abs(y) for y in P) * 2.0**(-self._bits // 2))
        return [x / c for x in P]

    ###########################################################################
    # Newton's method
    ###########################################################################

    def residual(self, divisor, target):
        r"""
        Return the difference of the image of a divisor and a point, reduced modulo the lattice.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: A = Gamma_sp_plus(11).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: D = [(3, X.parameter(3, CC(0, 1)), 1, 0)]
            sage: z = X.integral(3, D[0][1]) + X._periods.column(1)
            sage: max(abs(x) for x in X.residual(D, z)) < 1e-15
            True
        """
        r = sum((m * self.integral(j, Q) for j, Q, m, _ in divisor), vector(self._C, self._genus)) - target
        return self._reduce_vector(r)

    def _reduce_vector(self, r):
        r"""
        Return a vector minus the nearest point of the lattice.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: A = Gamma_sp_plus(11).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: P = X._periods
            sage: z = vector(X._C, [0.01, 0.02*I]); w = z + 2*P.column(0) - P.column(3)
            sage: max(abs(a) for a in X._reduce_vector(w) - z) < 1e-15
            True
        """
        x = self._inverse * vector(self._inverse.base_ring(), [w.real() for w in r] + [w.imag() for w in r])
        return r - self._periods * vector(self._C, [a.round() for a in x])

    def newton(self, divisor, target, iterations, tolerance, bounded=False):
        r"""
        Return a divisor whose image is the target, with Newton's method.

        If some points are fixed or have multiplicities, then this is the Gauss-Newton method
        for the coordinates of the other points.

        INPUT:

        - ``divisor`` -- a divisor, see :class:`Charts`

        - ``target`` -- a vector

        - ``iterations`` -- the largest number of iterations

        - ``tolerance`` -- a positive real number; the method stops if the residual is smaller

        - ``bounded`` -- boolean (default: ``False``); whether to stop if a step is larger than
          half of the radius of the chart, see :meth:`radius`

        OUTPUT: a pair: the last divisor, and the number of iterations, or ``None`` if the
        method did not converge

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: A = Gamma_sp_plus(11).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: D = [X.move(j, X.parameter(j, tau)) + (1, 0) for j, tau in [(3, CC(0.1, 1.1)), (8, CC(-0.2, 1.3))]]
            sage: z = X.residual(D, vector(X._C, 2))
            sage: E = [(j, Q * 1.001, m, n) for j, Q, m, n in D]
            sage: F, k = X.newton(E, z, 10, 1e-15); k < 6
            True
            sage: max(abs(Q - R) for (_, Q, _, _), (_, R, _, _) in zip(D, F)) < 1e-12
            True
            sage: X.newton(E, z, 1, 1e-15)[1] is None
            True
        """
        free = [i for i, (_, _, _, n) in enumerate(divisor) if not n]
        for k in range(iterations + 1):
            r = self.residual(divisor, target)
            if max(abs(x) for x in r) < tolerance:
                return divisor, k
            if k == iterations or not free:
                break
            J = matrix(self._C, [divisor[i][2] * self.derivative(*divisor[i][:2]) for i in free]).transpose()
            try:
                if len(free) == self._genus:
                    delta = J.solve_right(-r)
                else:
                    H = J.conjugate_transpose()
                    delta = (H * J).solve_right(-(H * r))
            except (ValueError, ZeroDivisionError):
                break
            new = list(divisor)
            for i, dQ in zip(free, delta):
                j, Q, m, n = divisor[i]
                # |Q| < 1 in the upper half plane
                if abs(Q + dQ) >= 1 or (bounded and abs(dQ) > self.radius(j) / 2):
                    return divisor, None
                new[i] = self.move(j, Q + dQ) + (m, n)
            divisor = new
        return divisor, None

    def track(self, divisor, target):
        r"""
        Return a divisor whose image is the target, by following a path from a divisor.

        See :mod:`modsym_gl2.jacobi_inversion`.

        OUTPUT: a pair: a divisor, and the number `s` up to which the path was followed

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: from random import Random
            sage: A = Gamma_sp_plus(11).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: rng = Random(int(1))
            sage: D = [X.random_point(rng) + (1, 0) for _ in range(2)]
            sage: E = [X.random_point(rng) + (1, 0) for _ in range(2)]
            sage: F, s = X.track(E, X.residual(D, vector(X._C, 2))); s
            1
            sage: [min(A._distance(X.coordinates(*P[:2]), X.coordinates(*R[:2])) for R in F) < 1e-8 for P in D]
            [True, True]
        """
        z0 = self.residual(divisor, vector(self._C, self._genus))
        dz = self._reduce_vector(target - z0)
        tolerance = self._scale * 2.0**(-self._bits // 2)
        s, ds = 0, 0.2
        while s < 1:
            t = min(1, s + ds)
            result, k = self.newton(divisor, z0 + t * dz, 6, tolerance, bounded=True)
            if k is None:
                ds /= 2
                if ds < 2.0**-20:
                    break
                continue
            divisor, s = result, t
            if k <= 2:
                ds = min(2 * ds, 0.5)
        verbose(f"followed the path up to s = {float(s)}", level=2)
        return divisor, s

    def _elliptic_point(self, j, Q):
        r"""
        Return the elliptic point near a point, or ``None``.

        OUTPUT: a tuple `(k, R, n)`; the point `(k, R)` is an elliptic point of order `n`

        EXAMPLES:

        The two elliptic points of order two of `X_0(37)`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: G = GammaG(Gamma0(37))
            sage: A = G.abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: E = [X._elliptic_point(j, X.parameter(j, CC(0.001, 1.002))) for j in range(38)]
            sage: sorted(set((k, n) for k, _, n in filter(None, E)))  # random
            [(17, 2), (21, 2)]
            sage: len(set(k for k, _, _ in filter(None, E))), G.nu2()
            (2, 2)
        """
        if not Q:
            return None
        C = self._C
        tau = self.tau(j, Q)
        m = floor(float(tau.real()) + 0.5)
        tau -= m
        k = self._A._coset(_multiply(self._A._lifts[j], (1, int(m), 0, 1)))
        rho = (C(-1) + C(-3).sqrt()) / 2
        for n, point, shift in ((2, C.gen(), 0), (3, rho, 0), (3, rho + 1, 1)):
            if abs(tau - point) < ELLIPTIC_DISTANCE:
                # the point is the image of gamma_k T^shift (point - shift)
                c = self._A._coset(_multiply(self._A._lifts[k], (1, shift, 0, 1)))
                if self._elliptic[n][c] == c:
                    return c, self.parameter(c, point - shift), n
        return None

    def structures(self, divisor, target, tolerance):
        r"""
        Return the divisors with multiplicities and elliptic points that a divisor at the end of
        a path may tend to.

        See :mod:`modsym_gl2.jacobi_inversion`. We apply Newton's method to the divisor, and
        replace points that are close to each other by one point with a multiplicity, and the
        points close to elliptic points by these points.

        OUTPUT: a list of divisors: the divisor with the points replaced by points with
        multiplicities and by elliptic points, then the divisor with only the multiplicities,
        and then the divisor itself; the same divisors are left out

        EXAMPLES:

        On `X_0(43)`, the class of `E = (-3/2 : 1 : 1) - \infty` plus `3 \infty` is `(-3/2 : 1 :
        1) + 2 \infty`. So two points of the path tend to the cusp `\infty`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.jacobi_inversion import Charts
            sage: from random import Random
            sage: A = GammaG(Gamma0(43)).abel_jacobi_map()
            sage: X = Charts(A, 64)
            sage: z = A._images([[(1, [-3/2, 1, 1]), (-1, [0, 1, 0])]])[0].change_ring(X._C)
            sage: rng = Random(int(0))
            sage: D, s = X.track([X.random_point(rng) + (1, 0) for _ in range(3)], z)
            sage: S = X.structures(D, z, 1e-14)
            sage: [sorted(m for _, _, m, _ in E) for E in S]
            [[1, 2], [1, 1, 1]]
        """
        divisor, _ = self.newton(divisor, target, 10, tolerance)
        points = [self.coordinates(j, Q) for j, Q, _, _ in divisor]

        def is_close(P, R):
            return min(self._A._distance(P, R), self._A._distance(R, P)) < CLUSTER_DISTANCE
        groups = []
        for i, P in enumerate(points):
            close = [group for group in groups if any(is_close(P, points[k]) for k in group)]
            groups = [group for group in groups if group not in close] + [sum(close, []) + [i]]
        merged = []
        for group in groups:
            # the point that is farthest from the boundary of its chart
            j, Q, _, _ = divisor[min(group, key=lambda i: abs(divisor[i][1]) / self.radius(divisor[i][0]))]
            merged.append((j, Q, sum(divisor[i][2] for i in group), 0))
        elliptic = []
        for j, Q, m, n in merged:
            e = self._elliptic_point(j, Q)
            elliptic.append((j, Q, m, n) if e is None else (e[0], e[1], m, e[2]))
        result = []
        for candidate in (elliptic, merged, list(divisor)):
            if candidate not in result:
                result.append(candidate)
        return result


def _invert(A, target):
    r"""
    Return an effective divisor of degree `g` whose image is a point.

    INPUT:

    - ``A`` -- an Abel-Jacobi map

    - ``target`` -- a vector of length `g` over a complex field

    OUTPUT: a pair: the object of :class:`Charts` with the internal precision of ``A``, and a
    divisor, see :class:`Charts`

    EXAMPLES:

    The image of a random divisor::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.jacobi_inversion import _invert
        sage: A = Gamma_ns_plus(13).abel_jacobi_map(100)
        sage: tau = [CC(0.1, 1.3), CC(-0.3, 0.7), CC(0.25, 0.05)]
        sage: z, = A._images([[(1, t) for t in tau]])
        sage: X, D = _invert(A, z)
        sage: sorted(m for _, _, m, _ in D)
        [1, 1, 1]
        sage: max(abs(x) for x in X.residual(D, z)) < 1e-30
        True
    """
    low = A._charts(min(TRACKING_BITS, A._bits))
    high = A._charts(A._bits)
    g = A._genus
    z = target.change_ring(low._C)
    C = high._C
    target = target.change_ring(C)
    rho = (C(-1) + C(-3).sqrt()) / 2
    low_tolerance = low._scale * 2.0**(20 - low._bits)
    tolerance = high._scale * 2.0**(-A._prec - 15)
    rng = Random(0)
    tm = verbose(f"inverting the Abel-Jacobi map with {A._prec} bits")
    for attempt in range(ATTEMPTS):
        start = [low.random_point(rng) + (1, 0) for _ in range(g)]
        divisor, s = low.track(start, z)
        for candidate in low.structures(divisor, z, low_tolerance):
            result, k = low.newton(candidate, z, 20, low_tolerance)
            multiplicities = [(m, n) for _, _, m, n in candidate]
            if k is None:
                verbose(f"the multiplicities and orders {multiplicities} do not fit", level=2)
                continue
            # the elliptic points with the precision of the map
            result = [(j, high.parameter(j, rho if n == 3 else C.gen()) if n > 1 else C(Q), m, n)
                      for j, Q, m, n in result]
            result, k = high.newton(result, target, 15, tolerance)
            if k is None:
                verbose(f"the refinement with the multiplicities and orders {multiplicities} did not converge", level=2)
                continue
            # points at cusps
            divisor = [(j, Q if abs(Q) > high.radius(j) * 2.0**(-A._prec // 2) else C(0), m, n)
                       for j, Q, m, n in result]
            if max(abs(x) for x in high.residual(divisor, target)) > tolerance:
                divisor = result
            verbose(f"inverted the Abel-Jacobi map in attempt {attempt + 1}", tm)
            return high, divisor
    raise ArithmeticError("the Jacobi inversion did not converge")


def _is_special(X, divisor):
    r"""
    Return whether a divisor seems to be special.

    See :mod:`modsym_gl2.jacobi_inversion`.

    EXAMPLES:

    On a hyperelliptic curve, the sum of a point and its image under the hyperelliptic
    involution is special. The two points at infinity of `X_{\mathrm{sp}}^+(11)` are the cusp
    `\infty`, of the coset `0`, and a point with complex multiplication by the order of
    discriminant `-8`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.jacobi_inversion import Charts, _is_special
        sage: A = Gamma_sp_plus(11).abel_jacobi_map()
        sage: X = Charts(A, 64)
        sage: X.coordinates(0, 0)  # abs tol 1e-15
        [1.0, -1.0, 0.0]
        sage: j, tau = A._match([1, 0, 0], QQbar(8000), None)
        sage: P = (j, X.parameter(j, tau), 1, 0)
        sage: _is_special(X, [(0, 0, 1, 1), P]), _is_special(X, [(0, 0, 2, 1)])
        (True, False)
    """
    columns = []
    for j, Q, m, n in divisor:
        orders = range(m) if n <= 1 else [n*k + n - 1 for k in range(m)]
        columns += [X.derivative(j, Q, r).change_ring(CDF) for r in orders]
    columns = [c / c.norm() for c in columns if c.norm() > 0]
    if len(columns) < X._genus:
        return True
    s = matrix(CDF, columns).transpose().singular_values()
    return min(s) < max(s) * 1e-10


def _recognize(X, divisor, prec):
    r"""
    Return a divisor over `\QQ` that is given numerically.

    See :mod:`modsym_gl2.jacobi_inversion`.

    INPUT:

    - ``X`` -- an object of :class:`Charts`

    - ``divisor`` -- a divisor, see :class:`Charts`

    - ``prec`` -- integer; the precision in bits that is used for the recognition of rational
      numbers

    OUTPUT: a list of pairs `(m, P)` of a positive integer and a closed point, or ``None`` if
    the divisor is not recognized

    EXAMPLES:

    The rational point of `X_0(43)` with complex multiplication by the order of discriminant
    `-43` and twice the cusp `\infty`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.jacobi_inversion import Charts, _recognize
        sage: A = GammaG(Gamma0(43)).abel_jacobi_map(100)
        sage: X = Charts(A, A._bits)
        sage: j, tau = A._match([-3/2, 1, 1], QQbar(-884736000), None)
        sage: _recognize(X, [(j, X.parameter(j, tau), 1, 0), (0, 0, 2, 0)], 100)
        [(1, (-3/2 : 1 : 1)), (2, (0 : 1 : 0))]

    A point that is not defined over `\QQ`::

        sage: _recognize(X, [(j, X.parameter(j, tau + 0.01), 1, 0), (0, 0, 2, 0)], 100) is None
        True
    """
    J = X._A._group._mordell_weil()
    hyperelliptic = X._A._heegner._hyperelliptic
    C = ComplexField(prec)
    rng = Random(1)
    result = []
    for m in sorted(set(m for _, _, m, _ in divisor)):
        points = [X.coordinates(j, Q, max(n, 1)) for j, Q, k, n in divisor if k == m]
        r = len(points[0])
        size = max(max(abs(x) for x in P) for P in points)
        # a coordinate x = a/b with linear forms a and b that separates the points
        best = None
        for _ in range(30):
            if hyperelliptic:
                a, b, c, d = [rng.randint(-3, 3) for _ in range(4)]
                if a*d == b*c:
                    continue
                forms = ([a, 0, b], [c, 0, d])
            else:
                forms = tuple([rng.randint(-3, 3) for _ in range(r)] for _ in range(2))
            denominators = [sum(c * x for c, x in zip(forms[0], P)) for P in points]
            if min(abs(w) for w in denominators) < size * 2.0**(-prec // 4):
                continue
            values = [sum(c * x for c, x in zip(forms[1], P)) / w for P, w in zip(points, denominators)]
            quality = min([abs(w) / size for w in denominators]
                          + [abs(x - y) / (1 + abs(x) + abs(y)) for i, x in enumerate(values) for y in values[:i]])
            if best is None or quality > best[0]:
                best = (quality, denominators, values)
        if best is None:
            return None
        _, denominators, values = best
        R = PolynomialRing(X._C, 'T')
        T = R.gen()
        u = R.prod(T - x for x in values)
        weights = [1, X._genus + 1, 1] if hyperelliptic else [1] * r
        interpolations = [R.lagrange_polynomial([(x, P[i] / w**weights[i])
                                                 for x, P, w in zip(values, points, denominators)])
                          for i in range(r)]
        coefficients = []
        for p in [u] + interpolations:
            c = [_rational(x, prec) for x in p.list()]
            if any(x is None for x in c):
                return None
            coefficients.append(c)
        S = PolynomialRing(QQ, 'T')
        u, interpolations = S(coefficients[0]), [S(c) for c in coefficients[1:]]
        if u.degree() != len(points) or not u.is_squarefree():
            return None
        embeddings = []
        for f, _ in u.factor():
            K = NumberField(f, 'a') if f.degree() > 1 else QQ
            root = K.gen() if f.degree() > 1 else -f[0] / f[1]
            try:
                P = J._closed_point([p(root) for p in interpolations])
            except (ValueError, ArithmeticError, ZeroDivisionError):
                return None
            result.append((m, P))
            K = P.field()
            if K is QQ:
                embeddings.append([C(x) for x in P.coordinates()])
            else:
                embeddings += [[phi(x) for x in P.coordinates()] for phi in K.embeddings(C)]
        # the conjugates of the points must be the points of the divisor
        error = 2.0**(-prec // 2)
        for P in points:
            if not any(min(X._A._distance(P, E), X._A._distance(E, P)) < error for E in embeddings):
                return None
    return result
