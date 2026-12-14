r"""
Rational points of bounded height

This module finds all rational points of bounded height on curves over `\QQ`: on the models of
modular curves, see :meth:`~modsym_gl2.group.GammaG_class.rational_points`, and on any
hyperelliptic curve `y^2 + h(x) y = f(x)` or curve in a projective space.

The height of a point `(x_0 : \cdots : x_n)` of a projective space, where `x_0, \ldots, x_n` are
coprime integers, is `\max_i |x_i|`. The height of a point of a hyperelliptic curve is the
height of its `x`-coordinate: if `x = a/b` with coprime integers `a` and `b > 0`, then it is
`\max(|a|, b)`, and the points at infinity have the height `1`. This is the convention of the
program ratpoints [Sto2008]_ and of Magma.

There are three algorithms. They return all rational points whose height is at most the given
bound, and the results are proven: the first two use only exact arithmetic, and the third one
uses also interval arithmetic for the real points:

- ``'ratpoints'``, for hyperelliptic curves: the program ratpoints of Stoll [Sto2008]_, which is
  a part of PARI (``hyperellratpoints``). It runs through the `x`-coordinates `a/b` and sieves
  out those for which `4f(x) + h(x)^2` is not a square modulo small prime numbers, with bit
  arrays. The running time is about `B^2` for the bound `B`, with a small constant.

- ``'padic'``, for curves in a projective space `\mathbb{P}^n` with `n \ge 2`: the `p`-adic
  lattice method, see :func:`padic_points`. This is the `p`-adic version of the method of
  Elkies [Elk2000]_; versions of it were developed by Heath-Brown, Watkins (the function
  ``PointSearch`` of Magma), Cremona and Roberts, and Turner [Tur2013]_. The running time is
  about `B^{2/n}`.

- ``'elkies'``, for curves in a projective space `\mathbb{P}^n` with `n \ge 2`: the method of
  Elkies [Elk2000]_ with the real place, see :func:`elkies_points`. The running time is about
  `B^{2/n}`, too; Elkies proved that the exponent `2/n` is the best possible. It is slower than
  the `p`-adic method by a constant factor, and it serves as an independent check.

The curve can be reducible. The `p`-adic method needs a curve that has no component in a
hyperplane `x_1 = a x_0`, and the method of Elkies needs a reduced curve whose real points are
smooth, except for isolated points: two real branches that cross are not allowed. Otherwise, they
raise an error, and a change of coordinates, or the algorithm ``'sieve'`` that has no conditions,
helps.

The function ``sieve`` of Sage [Hut2015]_, which ``X.rational_points(bound=B)`` uses for
subschemes of a projective space, reduces the points modulo prime numbers whose product is about
`B^2`, so its running time is about `B^2`. It is available as the algorithm ``'sieve'``.

EXAMPLES:

The curve `X_{\mathrm{sp}}^+(11)` is hyperelliptic. It has six rational points of small height,
and no others up to the height `10^4`::

    sage: from modsym_gl2.all import *
    sage: from modsym_gl2.points import rational_points
    sage: C = Gamma_sp_plus(11).hyperelliptic_model()
    sage: rational_points(C, 10^4)
    [(1 : -1 : 0),
     (1 : 0 : 0),
     (0 : -1 : 1),
     (0 : 0 : 1),
     (1 : -3 : 1),
     (1 : -1 : 1)]

The canonical model of `X_{\mathrm{ns}}^+(17)` is a curve of genus six in `\mathbb{P}^5`. It has
seven rational points up to the height `10^4`::

    sage: X = Gamma_ns_plus(17).canonical_model()
    sage: rational_points(X, 10^4)
    [(-1 : -1 : 1 : 0 : 0 : 1),
     (-1 : 0 : 1 : 0 : 0 : 0),
     (-2/3 : -1 : 4/3 : -1/3 : 1/3 : 1),
     (-1/2 : 0 : -1/2 : 1 : 0 : 0),
     (-2/5 : 4/5 : 2/5 : 3/5 : 6/5 : 1),
     (0 : 0 : 0 : 1 : 0 : 0),
     (0 : 0 : 0 : 1 : 0 : 1)]

The function ``sieve`` of Sage finds five of them with the height at most `3`::

    sage: rational_points(X, 3, algorithm='sieve')
    [(-1 : -1 : 1 : 0 : 0 : 1),
     (-1 : 0 : 1 : 0 : 0 : 0),
     (-1/2 : 0 : -1/2 : 1 : 0 : 0),
     (0 : 0 : 0 : 1 : 0 : 0),
     (0 : 0 : 0 : 1 : 0 : 1)]

REFERENCES:

.. [Elk2000] N. D. Elkies, *Rational points near curves and small nonzero* `|x^3 - y^2|` *via
   lattice reduction*, Algorithmic Number Theory (ANTS-IV), Lecture Notes in Computer Science
   1838 (2000), 33--63, :arxiv:`math/0005139`.

.. [Hut2015] B. Hutz, *Determination of all rational preperiodic points for morphisms of*
   `\mathbb{P}^N`, Math. Comp. 84 (2015), no. 291, 289--308, :arxiv:`1210.6246`.

.. [Sto2008] M. Stoll, *Documentation for the ratpoints program*, :arxiv:`0803.3165`.

.. [Tur2013] C. L. Turner, *Lattice methods for finding rational points on varieties over number
   fields*, PhD thesis, University of Warwick, 2013.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from itertools import combinations, product
from math import comb, exp, factorial, floor, gamma, lgamma, log, log2, pi, sqrt
from random import Random

import gmpy2
import numpy
from fpylll import LLL, IntegerMatrix
from gmpy2 import mpfr, mpq, mpz
from sage.arith.misc import next_prime
from sage.ext.fast_callable import fast_callable
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.misc.verbose import verbose
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA
from sage.rings.rational_field import QQ
from sage.rings.real_double import RDF
from sage.rings.real_mpfi import RealIntervalField
from sage.schemes.projective.projective_space import ProjectiveSpace, ProjectiveSpace_ring

from .jacobian import closed_points
from .verbose import plural, quiet

# If the parameter of a line runs through more values than this, then its points on the curve
# are computed as the zeros of polynomials.
LINE_LIMIT = 6

# If the lattice vectors in a linear subspace are expected to be more than this, then the points
# of the curve in the subspace are computed with a Groebner basis.
SUBSPACE_LIMIT = 3000

# The number of prime numbers that are tried before prime numbers modulo which the curve has
# singular points are used.
PRIME_TRIES = 3

# The number of prime numbers that are skipped, because the intersections of the curve with the
# hyperplanes x_1 = a x_0 are not finite modulo them, before the search gives up.
PRIME_FAILURES = 10

# The degree of the polynomials that approximate the real points of a curve in a tube.
TUBE_DEGREE = 40

# The largest number of tubes around the real points of a curve.
TUBE_LIMIT = 20000

# The number of random projections that are tried, after the first pairs of coordinates.
PROJECTION_TRIES = 200

# The number of times that the critical points are computed with other random combinations of the
# equations if they are not finite.
CRITICAL_TRIES = 4

# If the curve in `\mathbb{P}^n` has more equations than this, then the critical points of the
# projection are computed with random combinations of the equations, instead of all subsets of
# n - 1 of them.
CRITICAL_SUBSETS = 300


def rational_points(X, bound, algorithm=None, **kwds):
    r"""
    Return the rational points of a curve whose height is at most a bound.

    INPUT:

    - ``X`` -- a hyperelliptic curve over `\QQ`, or a curve in a projective space over `\QQ`
      of dimension at least two

    - ``bound`` -- integer; the bound for the height, see :mod:`~modsym_gl2.points`

    - ``algorithm`` -- string (default: ``'ratpoints'`` for hyperelliptic curves and
      ``'padic'`` otherwise); one of ``'ratpoints'``, ``'padic'``, ``'elkies'`` and
      ``'sieve'``, see :mod:`~modsym_gl2.points`

    - ``kwds`` -- options of the algorithm, see :func:`padic_points` and
      :func:`elkies_points`

    OUTPUT: the sorted list of the rational points of ``X`` whose height is at most ``bound``

    EXAMPLES:

    The canonical model of `X_0(38)` is a curve of genus four in `\mathbb{P}^3`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import rational_points
        sage: X = GammaG(Gamma0(38)).canonical_model()
        sage: rational_points(X, 1000)
        [(-1 : -1 : 1 : 0), (1 : 0 : 0 : 0), (1 : 0 : 1 : 0), (1 : 1 : 1 : 0)]

    TESTS::

        sage: rational_points(X, 10, algorithm='ratpoints')
        Traceback (most recent call last):
        ...
        ValueError: the algorithm must be 'padic', 'elkies' or 'sieve' for curves in a projective space
        sage: C = GammaG(Gamma0(37)).hyperelliptic_model()
        sage: rational_points(C, 10, algorithm='padic')
        Traceback (most recent call last):
        ...
        ValueError: the algorithm must be 'ratpoints' for hyperelliptic curves
    """
    if hasattr(X, 'hyperelliptic_polynomials'):
        if algorithm not in (None, 'ratpoints'):
            raise ValueError("the algorithm must be 'ratpoints' for hyperelliptic curves")
        return ratpoints(X, bound, **kwds)
    if algorithm in (None, 'padic'):
        return padic_points(X, bound, **kwds)
    if algorithm == 'elkies':
        return elkies_points(X, bound, **kwds)
    if algorithm == 'sieve':
        from sage.schemes.projective.projective_rational_point import sieve
        return sieve(X, bound, **kwds)
    raise ValueError("the algorithm must be 'padic', 'elkies' or 'sieve' for curves in a projective space")


def ratpoints(C, bound):
    r"""
    Return the rational points of a hyperelliptic curve whose `x`-coordinates have height at
    most a bound.

    This is the program ratpoints of Stoll [Sto2008]_, as a part of PARI
    (``hyperellratpoints``). PARI finds the affine points; the points at infinity have height
    `1`.

    INPUT:

    - ``C`` -- a hyperelliptic curve `y^2 + h(x) y = f(x)` over `\QQ`

    - ``bound`` -- integer

    OUTPUT: a list of points of ``C``: the points at infinity, and then the points `(x, y)`
    with `x = a/b` such that `|a| \le` ``bound`` and `0 < b \le` ``bound``, sorted by `x` and
    `y`

    EXAMPLES:

    The curve `X_{\mathrm{ns}}^+(16)` has two rational points that do not belong to elliptic
    curves with complex multiplication, see :meth:`~modsym_gl2.group.GammaG_class.j_map`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import ratpoints
        sage: G = Gamma_ns_plus(16)
        sage: C = G.hyperelliptic_model(); C
        Hyperelliptic Curve over Rational Field defined by y^2 = x^6 - 3*x^4 + x^2 + 1
        sage: points = ratpoints(C, 1000); points
        [(1 : -1 : 0),
         (1 : 1 : 0),
         (-1 : 0 : 1),
         (-1/3 : -28/27 : 1),
         (-1/3 : 28/27 : 1),
         (0 : -1 : 1),
         (0 : 1 : 1),
         (1/3 : -28/27 : 1),
         (1/3 : 28/27 : 1),
         (1 : 0 : 1)]
        sage: j = G.j_map()
        sage: [P for P in points if j(P) not in cm_j_invariants(QQ)]
        [(-1/3 : -28/27 : 1), (1/3 : -28/27 : 1)]

    The function ``rational_points`` of Sage bounds also the `y`-coordinate, on a plane model::

        sage: len(C.rational_points(bound=27)), len(C.rational_points(bound=28))
        (6, 10)

    TESTS::

        sage: ratpoints(C, 0), ratpoints(C, 1)
        ([],
         [(1 : -1 : 0),
          (1 : 1 : 0),
          (-1 : 0 : 1),
          (0 : -1 : 1),
          (0 : 1 : 1),
          (1 : 0 : 1)])

    The coefficients can be rational numbers, and the curve must be defined over `\QQ`::

        sage: R.<t> = QQ[]
        sage: D = HyperellipticCurve((t^6 - 3*t^4 + t^2 + 1)/4)
        sage: len(ratpoints(D, 1000)), len(ratpoints(C, 1000))
        (10, 10)
        sage: S.<u> = GF(7)[]
        sage: ratpoints(HyperellipticCurve(u^6 + u^3 + 1), 10)
        Traceback (most recent call last):
        ...
        ValueError: the curve must be defined over QQ
    """
    if C.base_ring() not in (QQ, ZZ):
        raise ValueError("the curve must be defined over QQ")
    B = ZZ(bound)
    if B < 1:
        return []
    tm = verbose(f"searching for the rational points with x-coordinates of height at most {B} with ratpoints")
    f, h = C.hyperelliptic_polynomials()
    points = sorted((QQ(x), QQ(y)) for x, y in pari.hyperellratpoints([f, h], [B, B]))
    points = sorted(C.points_at_infinity()) + [C(x, y) for x, y in points]
    verbose(f"found {plural(len(points), 'point')}", tm)
    return points


def padic_points(X, bound, primes=None, precision=None):
    r"""
    Return the rational points of a curve in a projective space whose height is at most a bound,
    with the `p`-adic lattice method.

    INPUT:

    - ``X`` -- a curve in a projective space `\mathbb{P}^n` over `\QQ`, with `n \ge 2`, that has no
      component in a hyperplane `x_1 = a x_0`

    - ``bound`` -- integer

    - ``primes`` -- list of prime numbers (default: chosen such that the lattices below have
      about one point in the ball of radius `\sqrt{n + 1} B`, see ALGORITHM)

    - ``precision`` -- positive integer (default: `n + 1`); the number `e` below

    OUTPUT: the sorted list of the rational points of ``X`` whose height is at most ``bound``

    ALGORITHM:

    The method is the `p`-adic version of the method of Elkies [Elk2000]_, as in Chapters 5,
    6 and 8 of [Tur2013]_. Let `B` be the bound. A rational point of height at most `B` has
    coordinates `x \in \ZZ^{n + 1}` with `\gcd(x) = 1`, `\|x\|_\infty \le B`, and so `\|x\|_2
    \le R = \sqrt{n + 1} B`.

    Let `p` be a prime number. We enumerate the points `\bar P` of the reduction of the
    equations modulo `p` with coordinates in `\GF{p}`. If the matrix of the derivatives of the
    equations has rank `n - 1` at `\bar P`, then there is a chart: a coordinate `x_k` with
    `\bar P_k \ne 0`, a coordinate `x_f`, and `n - 1` equations whose derivatives by the other
    coordinates are linearly independent modulo `p`. The points of `X(\QQ_p)` whose reduction
    is `\bar P` are then among the points

    .. MATH::

        P(t) = \sum_{j \ge 0} s_j t^j, \qquad t \in p\ZZ_p,

    where `x_k = 1` and `x_f = \bar P_f + t` and `s_j \in \ZZ_p^{n + 1}`, by Hensel's lemma. So
    the coordinates of all rational points that reduce to `\bar P` are in the lattice of lifts

    .. MATH::

        L = \ZZ s_0 + \ZZ p s_1 + \cdots + \ZZ p^{e - 1} s_{e - 1} + p^e \ZZ^{n + 1},

    where the vectors `s_j` are taken modulo `p^e`. If `s_0, \ldots, s_n` are linearly
    independent modulo `p` and `e > n`, then the index of `L` is `p^{n(n + 1)/2}`; at the
    other points it is larger. If there is no chart, then we use the lattice of the vectors
    that are congruent to a multiple of `\bar P` modulo `p`.

    For several prime numbers `p_1, \ldots, p_r` and points `\bar P_i` modulo `p_i`, the
    coordinates of the rational points that reduce to all of them are in the intersection of
    the lattices of lifts. Its index is about `N^{n(n + 1)/2}`, where `N = p_1 \cdots p_r`, and
    there are about `N` such residue classes. If the index is about the volume of the ball of
    radius `R`, then each class contains about one vector of norm at most `R`. So `N` is about
    `B^{2/n}`, and the running time is about `B^{2/n}`.

    For each class we reduce the lattice with LLL, and enumerate its vectors of norm at most
    `R` with the algorithm of Fincke and Pohst, with exact rational arithmetic. The vectors on
    a line `c b_0 + y`, where `b_0` is the first vector of the reduced basis, are found as the
    common zeros of the equations, which are polynomials in `c`. If all vectors of norm at most
    `R` are in a linear subspace and there are many of them, then the points of the curve in
    this subspace are found with a Groebner basis.

    By default we use one prime number if `N` is less than `30`, and two or three of about the
    same size otherwise; we skip the prime numbers modulo which the curve has a singular point
    with coordinates in `\GF{p}`, or modulo which the hyperplane sections `x_1 = a x_0` are not
    finite. If there is no point modulo some prime number, then there is no rational point.

    EXAMPLES:

    The curve `X_{\mathrm{ns}}^+(13)` is a plane quartic with seven rational points::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import padic_points
        sage: X = Gamma_ns_plus(13).canonical_model()
        sage: padic_points(X, 1000)
        [(-1 : 1 : 0), (0 : 0 : 1), (0 : 1 : 0), (0 : 1 : 1), (2/3 : 1 : 1), (1 : 0 : 0), (1 : 1 : 0)]

    The curve `X_{D_{10}}(11)` of genus six has no rational points, see
    :mod:`~modsym_gl2.sieve`. There are none of height at most `10^4`::

        sage: X = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]]).canonical_model()
        sage: padic_points(X, 10^4)
        []

    The prime numbers can be given; then all residue classes modulo their product are
    used::

        sage: padic_points(X, 100, primes=[3, 7])
        []

    TESTS:

    The result is the same as that of the function ``sieve`` of Sage::

        sage: from sage.schemes.projective.projective_rational_point import sieve
        sage: X = GammaG(Gamma0(43)).canonical_model()
        sage: padic_points(X, 30) == sieve(X, 30)
        True
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: X = P.subscheme(x^4 + y^4 - 17*z^4)
        sage: all(padic_points(X, B) == sieve(X, B) for B in (1, 2, 3))
        True
        sage: padic_points(X, 2)
        [(-2 : -1 : 1), (-2 : 1 : 1), (-1 : -2 : 1), (-1 : 2 : 1), (1 : -2 : 1), (1 : 2 : 1), (2 : -1 : 1), (2 : 1 : 1)]
        sage: padic_points(P.subscheme([x, y]), 10)
        Traceback (most recent call last):
        ...
        ValueError: the scheme must be a curve

    A curve with a component in a hyperplane `x_1 = a x_0` is not accepted, because the points
    modulo `p` cannot be enumerated; a change of the coordinates helps. The same error is raised
    if a prime number that is given has this property::

        sage: padic_points(P.subscheme((x - y)*(x^2 + y^2 - 3*z^2)), 10)
        Traceback (most recent call last):
        ...
        ValueError: the intersections of the curve with the hyperplanes x_1 = a x_0 are not finite modulo any...
        sage: Y = P.subscheme((x - z)*(x^2 + y^2 - 3*z^2))
        sage: padic_points(Y, 10) == sieve(Y, 10)
        True
        sage: padic_points(P.subscheme(x^4 + y^4 - 17*z^4), 10, primes=[17])
        Traceback (most recent call last):
        ...
        ValueError: the intersections of the curve with the hyperplanes x_1 = a x_0 are not finite modulo 17
    """
    curve = _Equations(X)
    B = ZZ(bound)
    if B < 1:
        return []
    n = curve.n
    e = n + 1 if precision is None else ZZ(precision)
    bound2 = (n + 1) * B**2
    tm = verbose(f"searching for the rational points of height at most {B} with the p-adic lattice method")
    data = _padic_discs(curve, bound2, e, primes)
    if any(not discs for discs in data.values()):
        p = min(p for p, discs in data.items() if not discs)
        verbose(f"there are no points modulo {p}", tm)
        return []
    primes = sorted(data)
    classes = 1
    for p in primes:
        classes *= len(data[p])
    verbose(f"using the prime numbers {primes}: {plural(classes, 'residue class')}")
    Q = 1
    for p in primes:
        Q *= p**e
    search = _LatticeSearch(curve, B)
    for discs in product(*[data[p] for p in primes]):
        generators = []
        for p, H in zip(primes, discs):
            s = Q // p**e
            generators += [[s * h for h in row] for row in H]
        A = IntegerMatrix.from_matrix(generators)
        LLL.reduction(A)
        basis = [row for row in ([A[i, j] for j in range(n + 1)] for i in range(A.nrows)) if any(row)]
        search.lattice(basis, [[sum(a * b for a, b in zip(u, v)) for v in basis] for u in basis], bound2)
    points = search.points()
    verbose(f"found {plural(len(points), 'point')}", tm)
    return points


def elkies_points(X, bound, volume=8):
    r"""
    Return the rational points of a curve in a projective space whose height is at most a bound,
    with the method of Elkies.

    INPUT:

    - ``X`` -- a reduced curve in a projective space `\mathbb{P}^n` over `\QQ`, with `n \ge 2`, whose
      real points are smooth, except for isolated real points

    - ``bound`` -- integer

    - ``volume`` -- positive real number (default: `8`); the expected number of lattice vectors in
      each convex body, see ALGORITHM

    OUTPUT: the sorted list of the rational points of ``X`` whose height is at most ``bound``

    ALGORITHM:

    This is the method of Elkies [Elk2000]_ with the real place. Let `B` be the bound. A rational
    point of height at most `B` has coordinates `x \in \ZZ^{n + 1}` with `\gcd(x) = 1` and
    `\|x\|_\infty \le B`, and `x/x_k` is a real point of ``X`` for every coordinate `x_k \ne 0`.

    First we find a real point on each connected component of the real locus `X(\RR)`. Let
    `\pi = (\ell_0 : \ell_1)` be the projection from a linear subspace of codimension `2` that
    does not meet ``X``. The image of a component under `\pi` is either `\mathbb{P}^1(\RR)`, or an
    arc whose ends are critical values of `\pi`, or a point if the component is an isolated point.
    So the real points over a rational number between each two consecutive real critical values
    meet every component that is not an isolated point; we compute them exactly, as algebraic
    numbers.

    Then we cover `X(\RR)` with tubes, see :class:`_Tube`. A tube consists of the points

    .. MATH::

        c + s \tau + N (q(s) + w), \qquad |s| \le \epsilon, \quad \|w\|_\infty \le \rho,

    of an affine chart `x_k = 1`, where `c` is a point near the curve, `\tau` is near the tangent
    direction, the columns of `N` span a complement, and `q` is a polynomial which approximates
    the curve; all have rational coefficients. With exact bounds of polynomials and the
    contraction mapping theorem, the real points of ``X`` in the tube are an arc `w = w(s)` with
    `\|w(s)\|_\infty \le \eta`, for a small `\eta`. Starting from the real points above, we add
    tubes at the ends of the arcs that do not lie in the interior of other tubes, which we check
    with interval arithmetic. When every end and every one of the real points above lies in the
    interior of a tube, the arcs form a subset of `X(\RR)` that is open and closed, so they cover
    all components that are not isolated points.

    For a part `|s - s_0| \le h` of an arc, let `p_0, \ldots, p_n` be the first coefficients of the
    Taylor expansion of `c + s \tau + N q(s)` at `s_0`, and let `\alpha_0, \ldots, \alpha_n` be the
    linear forms of their Gram-Schmidt orthogonalization, so that `\alpha_j` vanishes on `p_0,
    \ldots, p_{j - 1}`. The coordinates of the rational points on this part are integral vectors
    `x = \lambda z` with `|\lambda| \le B` and `z` on the arc, so `|\alpha_j(x)| \le a_j`, where
    `a_j` is about `B h^j`. This convex body has a volume of about `B^{n + 1} h^{n (n + 1)/2}`. We
    choose `h` such that the volume is about ``volume``, so there are about `B^{2/n}` parts, and
    enumerate the integral vectors in the body as in :func:`padic_points`, with exact bounds `a_j`
    that take into account the rest of the Taylor expansion and `\eta`.

    The isolated real points of ``X`` are singular points, so they are critical points of `\pi`;
    the rational ones lie over rational critical values, and we compute them exactly.

    EXAMPLES:

    The curve `X_{\mathrm{ns}}^+(13)` has seven rational points; the method of Elkies confirms the
    result of the `p`-adic method::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import elkies_points, padic_points
        sage: X = Gamma_ns_plus(13).canonical_model()
        sage: points = elkies_points(X, 100); points
        [(-1 : 1 : 0), (0 : 0 : 1), (0 : 1 : 0), (0 : 1 : 1), (2/3 : 1 : 1), (1 : 0 : 0), (1 : 1 : 0)]
        sage: points == padic_points(X, 100)
        True

    The canonical model of `X_0(38)` is a curve of genus four in `\mathbb{P}^3`::

        sage: X = GammaG(Gamma0(38)).canonical_model()
        sage: elkies_points(X, 1000) == padic_points(X, 1000)
        True

    The only real point of the curve `(x^2 + y^2) z^2 + x^4 + y^4 = 0` is an isolated singular
    point::

        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: elkies_points(P.subscheme((x^2 + y^2)*z^2 + x^4 + y^4), 10)
        [(0 : 0 : 1)]

    TESTS::

        sage: X = P.subscheme(x^4 + y^4 - 17*z^4)
        sage: from sage.schemes.projective.projective_rational_point import sieve
        sage: all(elkies_points(X, B) == sieve(X, B) for B in (1, 2, 3))
        True
        sage: elkies_points(P.subscheme(x^2 + y^2 + z^2), 100), elkies_points(X, 0)
        ([], [])
        sage: elkies_points(P.subscheme(x^2 - y^2), 10)
        Traceback (most recent call last):
        ...
        ValueError: the curve seems to be singular at a real point
        sage: elkies_points(P.subscheme((x^2 + y^2 + z^2)^2), 10)
        Traceback (most recent call last):
        ...
        ValueError: the curve must be reduced

    The real crunodes of a line and a conic are found also if the arcs of the real locus run into
    them::

        sage: elkies_points(P.subscheme((-5*x + 2*y - 4*z)*(-2*x^2 + 15*x*y + 10*y^2 - 2*x*z - 3*y*z - 4*z^2)), 10)
        Traceback (most recent call last):
        ...
        ValueError: the curve seems to be singular at a real point
    """
    curve = _Equations(X)
    B = ZZ(bound)
    if B < 1:
        return []
    tm = verbose(f"searching for the rational points of height at most {B} with the method of Elkies")
    l0, l1 = _projection(curve)
    delta, infinity = _critical_values(curve, l0, l1)
    if not delta:
        # every point of the curve is critical
        raise ValueError("the curve must be reduced")
    samples = _sample_points(curve, l0, l1, delta, infinity)
    verbose(f"using the projection ({l0} : {l1}): {plural(len(samples), 'real point')} in the fibres between "
            f"the critical values")
    real = _RealLocus(curve, B, volume)
    tubes = real.cover(samples)
    verbose(f"covered the real points with {plural(len(tubes), 'tube')}")
    search = _LatticeSearch(curve, B)
    parts = sum(tube.search(search) for tube in tubes)
    verbose(f"searched {plural(parts, 'part')} of the arcs")
    # the isolated real points lie over rational critical values
    S = l0.parent()
    values = [(-r, 1) for r in delta.roots(QQ, multiplicities=False)] + ([(1, 0)] if infinity else [])
    for a, b in values:
        ell = a * l0 + b * l1
        coefficients = [ell.monomial_coefficient(x) for x in S.gens()]
        d = ZZ.one()
        for c in coefficients:
            d = d.lcm(QQ(c).denominator())
        kernel = matrix(ZZ, [[c * d for c in coefficients]]).right_kernel_matrix()
        if not search.subspace([list(row) for row in kernel.rows()]):
            raise ValueError("a fibre of the projection is not finite")
    points = search.points()
    verbose(f"found {plural(len(points), 'point')}", tm)
    return points


class _Equations:
    r"""
    The equations of a curve in a projective space, with integral coprime coefficients.

    INPUT:

    - ``X`` -- a curve in a projective space `\mathbb{P}^n` over `\QQ`, with `n \ge 2`

    EXAMPLES::

        sage: from modsym_gl2.points import _Equations
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: E = _Equations(P.subscheme(x^4/2 + y^4 - 17/3*z^4))
        sage: E.equations, E.n
        ([3*x^4 + 6*y^4 - 34*z^4], 2)
        sage: E.contains([1, 2, 1]), E.contains([1, 1, 1])
        (False, False)

    TESTS::

        sage: _Equations(ProjectiveSpace(QQ, 1).subscheme([]))
        Traceback (most recent call last):
        ...
        ValueError: the ambient space must be a projective space over QQ of dimension at least 2
        sage: _Equations(ProjectiveSpace(GF(7), 2).subscheme([]))
        Traceback (most recent call last):
        ...
        ValueError: the ambient space must be a projective space over QQ of dimension at least 2
        sage: _Equations(AffineSpace(QQ, 2).subscheme([]))
        Traceback (most recent call last):
        ...
        ValueError: the ambient space must be a projective space over QQ of dimension at least 2
    """

    def __init__(self, X):
        A = X.ambient_space()
        if not isinstance(A, ProjectiveSpace_ring) or A.base_ring() is not QQ or A.dimension() < 2:
            raise ValueError("the ambient space must be a projective space over QQ of dimension at least 2")
        if X.dimension() != 1:
            raise ValueError("the scheme must be a curve")
        self.X = X
        self.n = A.dimension()
        R = A.coordinate_ring().change_ring(ZZ)
        equations = []
        for f in X.defining_polynomials():
            if f:
                f = R(f * f.denominator())
                equations.append(f // f.content())
        self.equations = equations
        self.ring = R
        self.scheme = A.subscheme([A.coordinate_ring()(f) for f in equations])

    def contains(self, x):
        r"""
        Return whether a vector of integers satisfies the equations.

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: _Equations(P.subscheme(x^4 + y^4 - 17*z^4)).contains([2, -1, 1])
            True
        """
        return all(not f(*x) for f in self.equations)


class _LatticeSearch:
    r"""
    The search for the points of a curve with coordinates in lattices.

    INPUT:

    - ``curve`` -- the equations of the curve, see :class:`_Equations`

    - ``bound`` -- integer; the bound `B` for the height

    The points that are found are collected; see :meth:`points`.

    EXAMPLES:

    The points of height at most `2` of the Fermat quartic `x^4 + y^4 = z^4` in the lattice
    `\ZZ^3`::

        sage: from modsym_gl2.points import _Equations, _LatticeSearch
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: S = _LatticeSearch(_Equations(P.subscheme(x^4 + y^4 - z^4)), 2)
        sage: basis = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        sage: S.lattice(basis, basis, 3 * 2^2)
        sage: S.points()
        [(-1 : 0 : 1), (0 : -1 : 1), (0 : 1 : 1), (1 : 0 : 1)]
    """

    def __init__(self, curve, bound):
        self._curve = curve
        self._bound = ZZ(bound)
        self._points = set()

    def points(self):
        r"""
        Return the points that have been found, as a sorted list of points of the curve.
        """
        X = self._curve.X
        return sorted(X(list(x)) for x in self._points)

    def record(self, x):
        r"""
        Collect a point if a vector of integers is primitive, of norm at most the bound, and on
        the curve.

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _LatticeSearch
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: S = _LatticeSearch(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 2)
            sage: for x in ([2, 1, 1], [4, 2, 2], [-2, -1, -1], [3, 1, 1]):
            ....:     S.record(x)
            sage: S.points()
            [(2 : 1 : 1)]
        """
        g = 0
        for c in x:
            g = gmpy2.gcd(g, c)
        if g != 1 or max(abs(c) for c in x) > self._bound:
            return
        x = [int(c) for c in x]
        if self._curve.contains(x):
            # the last nonzero coordinate is made positive
            if next(c for c in reversed(x) if c) < 0:
                x = [-c for c in x]
            self._points.add(tuple(x))

    def line(self, v, y, lo, hi):
        r"""
        Collect the points `c v + y` of the curve with `lo \le c \le hi`.

        INPUT:

        - ``v``, ``y`` -- lists of integers; if ``y`` is zero, then only `v` is tested

        - ``lo``, ``hi`` -- integers

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _LatticeSearch
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: S = _LatticeSearch(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 10)
            sage: S.line([1, 0, 0], [0, 1, 1], -100, 100)
            sage: S.points()
            [(-2 : 1 : 1), (2 : 1 : 1)]
        """
        B = self._bound
        # restrict c such that |c v_i + y_i| <= B for all i
        for vi, yi in zip(v, y):
            if vi > 0:
                lo, hi = max(lo, -((B + yi) // vi)), min(hi, (B - yi) // vi)
            elif vi < 0:
                lo, hi = max(lo, -((B - yi) // -vi)), min(hi, (-B - yi) // vi)
            elif abs(yi) > B:
                return
        if lo > hi:
            return
        if not any(y):
            if lo <= 1 <= hi:
                self.record(v)
            return
        if hi - lo < LINE_LIMIT:
            for c in range(lo, hi + 1):
                self.record([c * a + b for a, b in zip(v, y)])
            return
        S = PolynomialRing(ZZ, 'c')
        c = S.gen()
        arguments = [ZZ(a) * c + ZZ(b) for a, b in zip(v, y)]
        g = S.zero()
        for f in self._curve.equations:
            g = g.gcd(f(*arguments))
            if g.degree() == 0 and g:
                return
        if not g:
            # the line is contained in the curve
            for c in range(lo, hi + 1):
                self.record([c * a + b for a, b in zip(v, y)])
            return
        for c in g.roots(ZZ, multiplicities=False):
            if lo <= c <= hi:
                self.record([int(c) * a + b for a, b in zip(v, y)])

    def subspace(self, vectors):
        r"""
        Collect the points of the curve in the linear subspace that is spanned by some vectors.

        OUTPUT: ``False`` if the intersection of the curve with the subspace is not finite, and
        ``True`` otherwise

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _LatticeSearch
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: S = _LatticeSearch(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 10)
            sage: S.subspace([[1, 0, 0], [0, 1, 1]])
            True
            sage: S.points()
            [(-2 : 1 : 1), (2 : 1 : 1)]
        """
        k = len(vectors)
        P = ProjectiveSpace(QQ, k - 1, 'a')
        a = P.coordinate_ring().gens()
        arguments = [sum(v[i] * a[j] for j, v in enumerate(vectors)) for i in range(len(vectors[0]))]
        Y = P.subscheme([f(*arguments) for f in self._curve.equations])
        if Y.dimension() > 0:
            return False
        for point in quiet(Y.rational_points)():
            c = list(point)
            d = ZZ.one()
            for t in c:
                d = d.lcm(QQ(t).denominator())
            c = [ZZ(t * d) for t in c]
            x = [sum(cj * v[i] for cj, v in zip(c, vectors)) for i in range(len(vectors[0]))]
            g = ZZ.zero()
            for t in x:
                g = g.gcd(t)
            self.record([int(t // g) for t in x])
        return True

    def lattice(self, basis, gram, bound2):
        r"""
        Collect the points of the curve whose coordinates are vectors of a lattice of norm at
        most a bound.

        INPUT:

        - ``basis`` -- a list of `m` vectors of integers; a basis of the lattice, in the space of
          the coordinates `x`, preferably reduced with LLL

        - ``gram`` -- an `m \times m` symmetric matrix of integers (a list of lists); the
          matrix of a positive definite quadratic form `q` in the coordinates of the lattice with
          respect to ``basis``

        - ``bound2`` -- integer; the bound for `q`

        The points `x = \sum_j c_j b_j` with `q(c) \le` ``bound2`` are collected, see
        :meth:`record`.

        ALGORITHM:

        The algorithm of Fincke and Pohst with exact rational arithmetic, see
        :func:`_integral_gram_schmidt`. If the coefficients `c_m, c_{m - 1}, \ldots, c_1` are
        given, then the vectors `x = c_0 b_0 + y` are on a line, see :meth:`line`. If all
        vectors of norm at most the bound are in the span of `b_0, \ldots, b_{k - 1}`, where `k
        < m`, and if there are many of them, then the points in this subspace are computed with
        :meth:`subspace`.

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _LatticeSearch
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: S = _LatticeSearch(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 2)
            sage: basis = [[-1, 1, 1], [0, 3, 0], [0, 0, 3]]
            sage: S.lattice(basis, [[3, 3, 3], [3, 9, 0], [3, 0, 9]], 12)
            sage: S.points()
            [(-1 : -2 : 1), (2 : 1 : 1)]
        """
        m = len(basis)
        d, lam = _integral_gram_schmidt(gram)
        # all vectors of norm at most the bound are in the span of the first k basis vectors
        k = max([j + 1 for j in range(m) if d[j + 1] <= bound2 * d[j]], default=0)
        if k == 0:
            return
        if k == 1:
            self.record(basis[0])
            return
        if k < m:
            # the logarithm of the expected number of vectors in the subspace, which are the
            # lattice points in a ball of dimension k - 1 whose volume is divided by the
            # covolume of the lattice; the numbers are too large for floats if the lattice
            # is very skew
            log_count = _log_ball_volume(k - 1, log(int(bound2)) / 2) - sum(
                log(int(d[j + 1])) - log(int(d[j])) for j in range(1, k)) / 2
            if log_count > log(SUBSPACE_LIMIT):
                if self.subspace(basis[:k]):
                    return
        squares = [mpq(d[j + 1], d[j]) for j in range(k)]
        mu = [[mpq(lam[i][j], d[j + 1]) for j in range(k)] for i in range(k)]
        c = [0] * k
        v = basis[0]

        def enumerate_level(level, norm, positive):
            # The coefficients c_i, i > level, are fixed, and positive is True if they are all
            # zero; then c_level >= 0, since only one of x and -x is needed.
            center = mpq(0)
            for i in range(level + 1, k):
                if c[i]:
                    center -= mu[i][level] * c[i]
            lo, hi = _integer_range(center, (bound2 - norm) / squares[level])
            if positive:
                lo = max(lo, 0 if level else 1)
            if lo > hi:
                return
            if not level:
                y = [0] * len(v)
                for j in range(1, k):
                    if c[j]:
                        y = [a + c[j] * b for a, b in zip(y, basis[j])]
                self.line(v, y, int(lo), int(hi))
                return
            for cj in range(int(lo), int(hi) + 1):
                c[level] = cj
                t = cj - center
                enumerate_level(level - 1, norm + t * t * squares[level], positive and not cj)
            c[level] = 0

        enumerate_level(k - 1, mpz(0), True)


def _integral_gram_schmidt(gram):
    r"""
    Return the integral Gram-Schmidt data of a positive definite Gram matrix.

    INPUT:

    - ``gram`` -- a symmetric `m \times m` matrix of integers (a list of lists); the Gram
      matrix of vectors `b_0, \ldots, b_{m - 1}`

    OUTPUT: a pair ``(d, lam)`` of lists of integers. Let `b_i^*` be the Gram-Schmidt
    orthogonalization of the vectors, and let `b_i = b_i^* + \sum_{j < i} \mu_{ij} b_j^*`. Then
    `d_i` is the determinant of the Gram matrix of `b_0, \ldots, b_{i - 1}`, so `\|b_i^*\|^2 =
    d_{i + 1}/d_i`, and `\lambda_{ij} = d_{j + 1} \mu_{ij}`. This is Algorithm 2.6.7 of
    Cohen's *A course in computational algebraic number theory*.

    EXAMPLES::

        sage: from modsym_gl2.points import _integral_gram_schmidt
        sage: G = matrix(ZZ, [[1, 2, 3], [0, 1, 4], [5, 6, 0]])
        sage: d, lam = _integral_gram_schmidt([list(r) for r in G * G.transpose()]); d
        [mpz(1), mpz(14), mpz(42), mpz(1)]
        sage: _, mu = G.change_ring(QQ).gram_schmidt()
        sage: all(lam[i][j] == d[j + 1] * mu[i, j] for i in range(3) for j in range(i))
        True
    """
    m = len(gram)
    d = [mpz(1)] + [mpz(0)] * m
    lam = [[mpz(0)] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1):
            u = mpz(gram[i][j])
            for k in range(j):
                u = (d[k + 1] * u - lam[i][k] * lam[j][k]) // d[k]
            if j < i:
                lam[i][j] = u
            else:
                d[i + 1] = u
    return d, lam


def _integer_range(center, r2):
    r"""
    Return the smallest and the largest integer `c` with `(c - u)^2 \le r`.

    INPUT:

    - ``center``, ``r2`` -- rational numbers `u` and `r` of the type ``mpq``

    OUTPUT: a pair ``(lo, hi)`` of integers; if there is no such integer, then ``lo > hi``

    EXAMPLES::

        sage: from gmpy2 import mpq
        sage: from modsym_gl2.points import _integer_range
        sage: _integer_range(mpq(1, 2), mpq(9, 4)), _integer_range(mpq(1, 3), mpq(1, 100))
        ((mpz(-1), mpz(2)), (mpz(3), mpz(2)))
    """
    if r2 < 0:
        return mpz(1), mpz(0)
    s = gmpy2.isqrt(r2.numerator // r2.denominator)
    f = center.numerator // center.denominator
    lo, hi = f - s - 1, f + s + 2
    while lo <= hi and (lo - center)**2 > r2:
        lo += 1
    while hi >= lo and (hi - center)**2 > r2:
        hi -= 1
    return lo, hi


def _ball_volume(m, r):
    r"""
    Return the volume of the ball of radius `r` in `\RR^m`, as a float.

    EXAMPLES::

        sage: from modsym_gl2.points import _ball_volume
        sage: _ball_volume(2, 1.0), _ball_volume(3, 2.0)
        (3.141592653589793, 33.510321638291124)
    """
    m, r = int(m), float(r)
    return pi**(m / 2) / gamma(m / 2 + 1) * r**m


def _log_ball_volume(m, log_r):
    r"""
    Return the logarithm of the volume of the ball of radius `r` in `\RR^m`, if `\log r` is given.

    EXAMPLES::

        sage: from math import exp, log, pi
        sage: from modsym_gl2.points import _ball_volume, _log_ball_volume
        sage: abs(exp(_log_ball_volume(3, log(2.0))) / _ball_volume(3, 2.0) - 1) < 1e-12
        True

    The radius can be too large for a float::

        sage: abs(_log_ball_volume(2, 2000.0) - 2 * 2000.0 - log(pi)) < 1e-9
        True
    """
    m = int(m)
    return (m / 2) * log(pi) - lgamma(m / 2 + 1) + m * log_r


def _padic_discs(curve, bound2, e, primes=None):
    r"""
    Return the lattices of lifts of the points of a curve modulo some prime numbers.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``bound2`` -- integer; the square of the radius `R` of :func:`padic_points`

    - ``e`` -- positive integer; the precision

    - ``primes`` -- a list of prime numbers, or ``None``; then they are chosen as in
      :func:`padic_points`

    OUTPUT: a dictionary; it maps each prime number `p` to the list of the lattices of lifts of
    the points modulo `p`, see :func:`_disc_lattice`. The computation stops at the first prime
    number without points; then its list is empty.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import _Equations, _padic_discs
        sage: curve = _Equations(Gamma_ns_plus(13).canonical_model())
        sage: data = _padic_discs(curve, 3 * 1000^2, 3)
        sage: {p: len(discs) for p, discs in data.items()}
        {53: 53, 59: 79}
        sage: {p: len(discs) for p, discs in _padic_discs(curve, 3 * 10^2, 3, [5, 7]).items()}
        {5: 10, 7: 11}
    """
    n = curve.n
    data = {}
    if primes is not None:
        for p in primes:
            p = ZZ(p)
            if not p.is_prime():
                raise ValueError(f"{p} is not a prime number")
            try:
                data[p] = _discs(curve, p, e)[0]
            except ValueError:
                raise ValueError(f"the intersections of the curve with the hyperplanes x_1 = a x_0 are not "
                                 f"finite modulo {p}") from None
            if not data[p]:
                break
        return data
    # log of the product N of the prime numbers
    target = 2 * log(_ball_volume(n + 1, sqrt(bound2))) / (n * (n + 1))
    r = 1 if target < log(30) else 2 if target < log(10**5) else 3
    p, tries, failures, logN = ZZ(1), 0, 0, 0.0
    for i in range(r):
        size = exp((target - logN) / (r - i))
        p = next_prime(max(p, ZZ(int(size)) - 1))
        while True:
            try:
                discs, smooth = _discs(curve, p, e)
            except ValueError:
                discs, smooth = None, False
                failures += 1
                if failures > PRIME_FAILURES:
                    raise ValueError("the intersections of the curve with the hyperplanes x_1 = a x_0 are not "
                                     "finite modulo any of the prime numbers that were tried; the curve has "
                                     "probably a component in such a hyperplane, so change the coordinates") from None
            if discs is not None and (smooth or tries >= PRIME_TRIES):
                break
            tries += 1
            p = next_prime(p)
        data[p] = discs
        logN += log(p)
        if not discs:
            break
    return data


def _discs(curve, p, e):
    r"""
    Return the lattices of lifts of all points of a curve modulo a prime number.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``p`` -- prime number

    - ``e`` -- positive integer

    OUTPUT: a pair ``(lattices, smooth)``: a list of lattices, see :func:`_disc_lattice`, and
    whether the curve has a chart at all points modulo `p`. An error is raised if the
    intersections of the curve with the hyperplanes `x_1 = a x_0` are not finite modulo `p`, see
    :func:`~modsym_gl2.jacobian.closed_points`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import _Equations, _discs
        sage: curve = _Equations(GammaG(Gamma0(43)).canonical_model())
        sage: lattices, smooth = _discs(curve, 3, 3); len(lattices), smooth
        (6, True)
        sage: lattices[0]
        [[1, 1, 8], [0, 3, 6], [0, 0, 9]]
        sage: _discs(curve, 43, 3)[1]
        False
    """
    lattices = []
    smooth = True
    for _, P in closed_points(curve.scheme, None, p, 1):
        H, chart = _disc_lattice(curve, [ZZ(c) for c in P], p, e)
        lattices.append(H)
        smooth = smooth and chart
    verbose(f"p = {p}: {plural(len(lattices), 'point')} modulo p" + ("" if smooth else ", not all smooth"), level=2)
    return lattices, smooth


def _chart(curve, P, p):
    r"""
    Return a chart of a curve at a point modulo a prime number.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``P`` -- a list of integers; the coordinates of a point modulo `p`

    - ``p`` -- prime number

    OUTPUT: ``None`` if the derivatives of the equations have rank less than `n - 1` modulo `p`
    at `P`; otherwise a tuple ``(constant, free, rows, dependent)`` as in
    :meth:`~modsym_gl2.differentials.HolomorphicDifferentials._chart`: the coordinate number
    ``constant`` is a unit, the coordinate number ``free`` is the local parameter, and the
    equations number ``rows`` determine the coordinates number ``dependent``

    EXAMPLES::

        sage: from modsym_gl2.points import _Equations, _chart
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: curve = _Equations(P.subscheme(x^4 + y^4 - 17*z^4))
        sage: _chart(curve, [2, 1, 1], 3), _chart(curve, [0, 0, 1], 17)
        ((2, 0, [0], [1]), None)
    """
    F = GF(p)
    n = curve.n
    constant = max(i for i in range(n + 1) if P[i] % p)
    P = [F(c) / F(P[constant]) for c in P]
    variables = curve.ring.gens()
    others = [i for i in range(n + 1) if i != constant]
    J = matrix(F, [[f.derivative(variables[i])(*P) for i in others] for f in curve.equations])
    for free in others:
        columns = [j for j, i in enumerate(others) if i != free]
        A = J.matrix_from_columns(columns)
        if A.rank() == n - 1:
            return constant, free, list(A.pivot_rows()), [others[j] for j in columns]
    return None


def _disc_lattice(curve, P, p, e):
    r"""
    Return the lattice of lifts of a point of a curve modulo a prime number.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``P`` -- a list of integers; the coordinates of a point modulo `p`

    - ``p`` -- prime number

    - ``e`` -- positive integer

    OUTPUT: a pair ``(H, chart)``: the rows of the Hermite normal form `H` of the lattice of
    lifts `L` of :func:`padic_points`, as a list of lists of integers, and whether there is a
    chart at the point; if not, then `L` is the lattice of the vectors that are congruent to a
    multiple of `P` modulo `p`. In both cases `L` contains `p^e \ZZ^{n + 1}`, and the
    coordinates of the rational points that reduce to `P`.

    EXAMPLES:

    The index of the lattice of lifts of the reduction of the point `(2 : 1 : 1)` of `x^4 +
    y^4 = 17 z^4` modulo `5` is `5^3`, and it contains the point::

        sage: from modsym_gl2.points import _Equations, _disc_lattice
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: curve = _Equations(P.subscheme(x^4 + y^4 - 17*z^4))
        sage: H, chart = _disc_lattice(curve, [2, 1, 1], 5, 3); H, chart
        ([[1, 3, 8], [0, 5, 15], [0, 0, 25]], True)
        sage: matrix(H).solve_left(vector([2, 1, 1]))
        (2, -1, 0)

    Modulo `3` the curve is the Fermat quartic `x^4 + y^4 + z^4 = 0`, whose points are all
    flexes; then the index is larger::

        sage: _disc_lattice(curve, [2, 1, 1], 3, 3)
        ([[1, 2, 26], [0, 3, 24], [0, 0, 27]], True)

    At a singular point modulo `17`::

        sage: _disc_lattice(curve, [0, 0, 1], 17, 3)
        ([[17, 0, 0], [0, 17, 0], [0, 0, 1]], False)
    """
    n = curve.n
    q = p**e
    chart = _chart(curve, P, p)
    generators = [[q if i == j else 0 for i in range(n + 1)] for j in range(n + 1)]
    if chart is None:
        generators += [list(P)] + [[p if i == j else 0 for i in range(n + 1)] for j in range(n + 1)]
    else:
        generators += [[p**j * c % q for c in s] for j, s in enumerate(_local_expansion(curve, P, chart, p, e))]
    H = quiet(matrix(ZZ, generators).echelon_form)()
    return [list(row) for row in H.rows()[:n + 1]], chart is not None


def _local_expansion(curve, P, chart, p, e):
    r"""
    Return the coefficients `s_0, \ldots, s_{e - 1}` of the points of a residue disc.

    INPUT:

    - ``curve``, ``P``, ``p``, ``e`` -- see :func:`_disc_lattice`

    - ``chart`` -- a chart at `P` modulo `p`, see :func:`_chart`

    OUTPUT: a list of `e` lists of integers modulo `p^e`, the vectors `s_j` of
    :func:`padic_points`: the points `\sum_j s_j t^j` satisfy the equations of the chart modulo
    `(p^e, t^e)`, their constant coordinate is `1`, and their free coordinate is `P_f + t`

    ALGORITHM:

    The dependent coordinates of `s_0` are computed with Newton's method over `\ZZ/p^e\ZZ`,
    and then the power series with Newton's method, as in
    :meth:`~modsym_gl2.differentials.HolomorphicDifferentials._local_coordinates`.

    EXAMPLES::

        sage: from modsym_gl2.points import _Equations, _chart, _local_expansion
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: curve = _Equations(P.subscheme(x^4 + y^4 - 17*z^4))
        sage: chart = _chart(curve, [2, 1, 1], 3); chart
        (2, 0, [0], [1])
        sage: s = _local_expansion(curve, [2, 1, 1], chart, 3, 4); s
        [[2, 1, 1], [1, 73, 0], [0, 60, 0], [0, 6, 0]]
        sage: T.<t> = Zmod(81)[]
        sage: x = [sum(s[j][i] * t^j for j in range(4)) for i in range(3)]
        sage: curve.equations[0](*x).truncate(4)
        0
    """
    constant, free, rows, dependent = chart
    q = p**e
    K = Zmod(q)
    variables = curve.ring.gens()
    equations = [curve.equations[i] for i in rows]
    derivatives = [[f.derivative(variables[j]) for j in dependent] for f in equations]
    x = [K(c) / K(P[constant]) for c in P]
    # Newton's method for the constant terms; the precision doubles in each step
    for _ in range(ZZ(e).nbits() + 1):
        M = matrix(K, [[d(*x) for d in row] for row in derivatives])
        for j, a in zip(dependent, M.inverse() * vector(K, [f(*x) for f in equations])):
            x[j] -= a
    S = PolynomialRing(K, 't')
    B = matrix(K, [[d(*x) for d in row] for row in derivatives]).inverse().change_ring(S)
    x = [S(c) for c in x]
    x[free] += S.gen()
    m = 1
    while m < e:
        m = min(2*m, e)
        J = matrix(S, [[d(*x).truncate(m) for d in row] for row in derivatives])
        B = (B * (2 - J * B)).apply_map(lambda a: a.truncate(m))
        y = B * vector(S, [f(*x).truncate(m) for f in equations])
        for j, a in zip(dependent, y):
            x[j] = (x[j] - a).truncate(m)
    return [[ZZ(a[j]) for a in x] for j in range(e)]


def _projection(curve):
    r"""
    Return two linear forms whose common zeros do not meet a curve.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    OUTPUT: a pair ``(l0, l1)`` of linear forms in the coordinate ring of `\mathbb{P}^n` over
    `\QQ`; some pairs of coordinates are tried first, and then pairs of forms with three nonzero
    coefficients of small absolute values, which are chosen at random with a fixed seed

    EXAMPLES:

    The canonical model of `X_{\mathrm{ns}}^+(17)` meets the linear subspace `x_0 = x_1 = 0`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.points import _Equations, _projection
        sage: _projection(_Equations(Gamma_ns_plus(17).canonical_model()))
        (x2, x3)
    """
    S = curve.scheme.ambient_space().coordinate_ring()
    x = S.gens()
    n = curve.n
    ideal = curve.scheme.defining_ideal()
    rng = Random(0)

    def candidates():
        for i, j in list(combinations(range(n + 1), 2))[:12]:
            yield x[i], x[j]
        # a generic subspace of codimension two does not meet the curve; the coefficients are
        # larger if the curve meets many of the subspaces with small coefficients
        for k in range(PROJECTION_TRIES):
            coefficients = [c for c in range(-1 - k // 50, 2 + k // 50) if c]
            forms = []
            for _ in range(2):
                support = rng.sample(range(n + 1), min(n + 1, 3))
                forms.append(sum(rng.choice(coefficients) * x[i] for i in support))
            yield forms[0], forms[1]

    for l0, l1 in candidates():
        if matrix(QQ, [[form.monomial_coefficient(xi) for xi in x] for form in (l0, l1)]).rank() < 2:
            continue
        if (ideal + S.ideal([l0, l1])).dimension() == 0:
            return l0, l1
    raise ValueError("no projection was found")


def _critical_values(curve, l0, l1):
    r"""
    Return the critical values of the projection `(\ell_0 : \ell_1)` restricted to a curve.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``l0``, ``l1`` -- linear forms whose common zeros do not meet the curve, see
      :func:`_projection`

    OUTPUT: a pair ``(delta, infinity)``: a polynomial `\delta` over `\QQ` whose roots are the
    finite critical values `t = \ell_1/\ell_0`, and whether `\infty` is a critical value. The
    critical points are the points of the curve where the matrix of the derivatives of the
    equations and the coefficients of `\ell_0` and `\ell_1` has rank at most `n`; they include
    the singular points.

    EXAMPLES:

    The critical points of the projection `(x : y)` on `x^4 + y^4 = 17 z^4` are the four points
    with `z = 0`; none of them is real::

        sage: from modsym_gl2.points import _Equations, _critical_values
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: curve = _Equations(P.subscheme(x^4 + y^4 - 17*z^4))
        sage: _critical_values(curve, x, y)
        (t^4 + 1, False)

    If the curve has many equations, then the determinants are computed with random combinations
    of the equations, instead of all subsets of them. The critical values of the twisted cubic
    are the same::

        sage: import modsym_gl2.points as points
        sage: Q.<a, b, c, d> = ProjectiveSpace(QQ, 3)
        sage: curve = _Equations(Q.subscheme([a*c - b^2, b*d - c^2, a*d - b*c]))
        sage: _critical_values(curve, a, d)
        (t, True)
        sage: old, points.CRITICAL_SUBSETS = points.CRITICAL_SUBSETS, 0
        sage: _critical_values(curve, a, d)
        (t, True)
        sage: points.CRITICAL_SUBSETS = old
    """
    S = curve.scheme.ambient_space().coordinate_ring()
    x = S.gens()
    n = curve.n
    F = [S(f) for f in curve.equations]
    J = [[f.derivative(xi) for xi in x] for f in F]
    L = [[form.monomial_coefficient(xi) for xi in x] for form in (l0, l1)]
    name = 't'
    while name in S.variable_names():
        name += 't'
    T = PolynomialRing(QQ, list(S.variable_names()) + [name])
    t = T.gens()[-1]
    U = PolynomialRing(QQ, 't')
    rng = Random(0)
    for attempt in range(CRITICAL_TRIES):
        if attempt == 0 and comb(len(F), n - 1) <= CRITICAL_SUBSETS:
            families = [[J[r] for r in rows] for rows in combinations(range(len(F)), n - 1)]
        else:
            # the rows of the matrix of n - 1 generic combinations of the equations: its critical
            # points contain those of the curve, and for generic combinations there are not more
            # than a few others
            M = matrix(S, J)
            families = []
            for _ in range(2):
                A = matrix(ZZ, n - 1, len(F), [rng.randint(-3, 3) for _ in range((n - 1) * len(F))])
                families.append([list(row) for row in A * M])
        minors = [matrix(S, rows + L).det() for rows in families]
        E = T.ideal([T(f) for f in F + minors] + [T(l0) - 1, T(l1) - t]).elimination_ideal(list(T.gens()[:-1]))
        delta = U.zero()
        for g in E.gens():
            delta = delta.gcd(g.univariate_polynomial(U))
        if delta:
            break
    infinity = S.ideal(F + minors + [l0]).dimension() > 0
    return delta, infinity


def _sample_points(curve, l0, l1, delta, infinity):
    r"""
    Return real points of a curve on every connected component of its real locus that is not an
    isolated point.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``l0``, ``l1``, ``delta``, ``infinity`` -- a projection and its critical values, see
      :func:`_critical_values`

    OUTPUT: a list of lists of algebraic numbers: the real points over a rational number between
    each two consecutive real critical values, see :func:`elkies_points`

    EXAMPLES:

    The real locus of `x^4 + y^4 = 17 z^4` is one oval. The projection `(x : y)` has no real
    critical values, so only the fibre over `t = 0` is used; it has two real points::

        sage: from modsym_gl2.points import _Equations, _critical_values, _sample_points
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: curve = _Equations(P.subscheme(x^4 + y^4 - 17*z^4))
        sage: _sample_points(curve, x, y, *_critical_values(curve, x, y))
        [[1, 0, -0.4924790605054524?], [1, 0, 0.4924790605054524?]]

    The samples are rational numbers strictly between the critical values, also if these are
    rational numbers with a small denominator, since the fibre over a critical value could contain
    an isolated singular point. If the critical values are `0` and `1`, then the samples are `1/2`
    and the integer `2` above the largest critical value, and also `-1` below the smallest one if
    `\infty` is a critical value::

        sage: U.<t> = QQ[]
        sage: sorted(set(Q[1] / Q[0] for Q in _sample_points(curve, x, y, t*(t - 1), False)))
        [1/2, 2]
        sage: sorted(set(Q[1] / Q[0] for Q in _sample_points(curve, x, y, t*(t - 1), True)))
        [-1, 1/2, 2]
    """
    S = l0.parent()
    x = S.gens()
    F = [S(f) for f in curve.equations]
    roots = sorted(delta.roots(AA, multiplicities=False))
    values = []
    for a, b in zip(roots, roots[1:]):
        # a rational number t with a < t < b; the fibre over t contains no critical point, so
        # no isolated singular point
        prec = 53
        while True:
            R = RealIntervalField(prec)
            lo, hi = R(a).upper().exact_rational(), R(b).lower().exact_rational()
            if lo < hi:
                # the roots can be equal to lo and hi, so we use the middle half of the interval
                w = (hi - lo) / 4
                interval = R(lo + w, hi - w)
                if lo < interval.lower().exact_rational() and interval.upper().exact_rational() < hi:
                    values.append(interval.simplest_rational())
                    break
            prec *= 2
    if roots:
        values.append(roots[-1].floor() + 1)
        if infinity:
            values.append(roots[0].ceil() - 1)
    else:
        values.append(QQ.zero())
    points = []
    for t in values:
        for P in S.ideal(F + [l0 - 1, l1 - t]).variety(AA):
            points.append([P[xi] for xi in x])
    return points


class _RealLocus:
    r"""
    The real points of a curve in a projective space, for the method of Elkies.

    INPUT:

    - ``curve`` -- the equations of a curve in `\mathbb{P}^n`, see :class:`_Equations`

    - ``bound`` -- integer; the bound `B` for the height

    - ``volume`` -- positive real number; the expected number of lattice vectors in each convex
      body, see :func:`elkies_points`

    Let `b` be the number of bits of `B`. The tubes, see :class:`_Tube`, have the radius `\rho =
    2^{-b - 20}`, the error `\eta \le 2^{-2b - 29}`, and their data are rational numbers with the
    denominator `2^{2b + 70}`.

    EXAMPLES::

        sage: from modsym_gl2.points import _Equations, _RealLocus
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: real = _RealLocus(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 100)
        sage: real.bits, real.rho, real.target
        (84, 1/134217728, 1/17592186044416)

    The equations of the real locus are well conditioned, whatever the generators of the ideal are:
    here the three quadrics of the twisted cubic are recovered from badly scaled generators, with
    coefficients between one and two in absolute value::

        sage: Q.<a, b, c, d> = ProjectiveSpace(QQ, 3)
        sage: q1, q2, q3 = a*c - b^2, b*d - c^2, a*d - b*c
        sage: real = _RealLocus(_Equations(Q.subscheme([q1, q2 + 10^12*q3, q3])), 100)
        sage: sorted(sorted(abs(t) for t in f.coefficients()) for f in real.equations)
        [[1, 1], [1, 1], [1, 1]]
    """

    def __init__(self, curve, bound, volume=8):
        self.curve = curve
        self.n = curve.n
        S = curve.scheme.ambient_space().coordinate_ring()
        self.gens = S.gens()
        # The rank of the Jacobian matrix is tested numerically, so the equations are replaced by
        # well conditioned ones: a basis of the span of the equations of each degree that is
        # reduced with LLL, whose vectors are scaled by powers of two such that their largest
        # coefficients are between one and two.
        self.equations = []
        for degree in sorted({f.degree() for f in curve.equations}):
            fs = [f for f in curve.equations if f.degree() == degree]
            monomials = sorted({m for f in fs for m in f.monomials()})
            M = matrix(ZZ, [[f.monomial_coefficient(m) for m in monomials] for f in fs]).LLL()
            for row in M.rows():
                if row:
                    f = sum(c * S(m) for c, m in zip(row, monomials))
                    self.equations.append(f / 2**(max(abs(c) for c in row).nbits() - 1))
        self.jacobian = [[fast_callable(f.derivative(x), vars=self.gens, domain=RDF) for x in self.gens]
                         for f in self.equations]
        self.bound = ZZ(bound)
        self.volume = float(volume)
        b = self.bound.nbits()
        self.target = QQ(2)**(-2 * b - 30)
        self.rho = QQ(2)**(-b - 20)
        self.bits = 2 * b + 70
        self.RIF = RealIntervalField(self.bits + 64)
        self.ring = PolynomialRing(QQ, 's')

    def cover(self, points):
        r"""
        Return tubes whose arcs cover the components of the real locus that contain some points.

        INPUT:

        - ``points`` -- a list of real points of the curve, as lists of algebraic numbers

        OUTPUT: a list of tubes, see :class:`_Tube`, such that every point of ``points`` and
        both ends of every arc lie in the interior of one of the tubes. So the arcs cover the
        components of the real locus that contain one of ``points``, see :func:`elkies_points`.

        The components are traced one by one: a new tube is centred at half its length ahead of
        an end of an arc that is not covered yet, or at the end itself if the tube does not
        contain it.

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _RealLocus
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: real = _RealLocus(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 100)
            sage: tubes = real.cover([[AA(17)^(1/4), 0, 1]]); len(tubes)
            22
            sage: all(any(T.contains(E) for T in tubes) for U in tubes for E, _, _, _ in U.endpoints())
            True
        """
        R = self.RIF
        tubes = []
        stack = [([R(a) for a in P], [QQ(R(a).center()) for a in P], None, None) for P in reversed(points)]
        while stack:
            V, center, direction, end = stack.pop()
            if any(T.contains(V) for T in tubes if T.near(V)):
                continue
            T = _Tube(self, center, direction)
            if not T.contains(V) and end is not None:
                T = _Tube(self, end, direction)
            if not T.contains(V):
                raise RuntimeError("a tube does not contain its centre")
            tubes.append(T)
            if len(tubes) > TUBE_LIMIT:
                raise RuntimeError("too many tubes are needed to cover the real points")
            for E, end, ahead, direction in T.endpoints():
                stack.append((E, ahead, direction, end))
        return tubes


class _Tube:
    r"""
    A tube around an arc of the real locus of a curve.

    INPUT:

    - ``real`` -- the real locus, see :class:`_RealLocus`

    - ``center`` -- a list of rational numbers; the coordinates of a point near the curve

    - ``direction`` -- a list of floats, or ``None``; the tangent vector `\tau` is chosen such that
      its scalar product with ``direction`` is positive

    The tube consists of the points `c + s \tau + N (q(s) + w)` with `|s| \le \epsilon` and
    `\|w\|_\infty \le \rho` in the affine chart `x_k = 1`, where `x_k` is the largest coordinate
    of ``center``, see :func:`elkies_points`. The real points of the curve in the tube form an arc
    `w = w(s)` with `\|w(s)\|_\infty \le \eta`.

    ALGORITHM:

    Let `G = A F` be `n - 1` linear combinations of the equations `F` such that `J_G(c) N` is
    about the identity, where `J_G` is the matrix of the derivatives of `G`. Newton's method gives
    the polynomial `q` of degree :data:`TUBE_DEGREE` such that `G(c + s\tau + N q(s))` vanishes to
    this degree, and a matrix `Y(s)` of polynomials that is about the inverse of `J_G(c + s\tau +
    N q(s)) N`. Let

    .. MATH::

        \Phi_s(w) = w - Y(s) G(c + s \tau + N (q(s) + w)).

    The Taylor expansion of `G` in `w` is a polynomial in `s` and `w`, and `|h(s)| \le \sum_a |h_a|
    \epsilon^a` for a polynomial `h(s) = \sum_a h_a s^a` and `|s| \le \epsilon`. This gives rational
    numbers `T_0 \ge \|\Phi_s(0)\|_\infty` and `\kappa \ge \|I - Y(s) J_G(c + s\tau + N(q(s) + w))
    N\|_\infty` for all `|s| \le \epsilon` and `\|w\|_\infty \le \rho`. If `\kappa \le 1/2` and
    `T_0 \le (1 - \kappa) \rho/4`, then `\Phi_s` is a contraction of the ball `\|w\|_\infty \le
    \rho`, so `G` has a unique zero `w(s)` in it, and `\|w(s)\|_\infty \le \eta = T_0/(1 -
    \kappa)`. The half-length `\epsilon` is halved until this holds and `\eta` is small enough.

    EXAMPLES::

        sage: from modsym_gl2.points import _Equations, _RealLocus, _Tube
        sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
        sage: real = _RealLocus(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 100)
        sage: T = _Tube(real, [2, 1, 1])
        sage: T.k, T.eps, T.eta <= 2 * real.target
        (0, 1/4, True)
        sage: T.contains([real.RIF(2), real.RIF(1), real.RIF(1)])
        True
        sage: T.contains([real.RIF(2), real.RIF(1), real.RIF(1.001)])
        False

    TESTS::

        sage: _Tube(real, [1, 0, 0])
        Traceback (most recent call last):
        ...
        ValueError: the curve seems to be singular at a real point
    """

    def __init__(self, real, center, direction=None):
        self.real = real
        n = self.n = real.n
        S = real.ring
        s = S.gen()
        bits = real.bits
        x = real.gens
        k = self.k = max(range(n + 1), key=lambda i: abs(center[i]))
        others = self.others = [i for i in range(n + 1) if i != k]
        c = self.c = [_round(QQ(a) / QQ(center[k]), bits) for a in center]
        # the tangent vector, a complement and the combinations of the equations
        point = [float(a) for a in c]
        J = numpy.array([[f(*point) for f in row] for row in real.jacobian])[:, others]
        _, sigma, Vt = numpy.linalg.svd(J)
        if len(sigma) < n - 1 or not sigma[n - 2] > 1e-10 * sigma[0]:
            raise ValueError("the curve seems to be singular at a real point")
        t = Vt[n - 1]
        if direction is not None and sum(t[i] * direction[o] for i, o in enumerate(others)) < 0:
            t = -t
        normal = Vt[:n - 1]
        Af = numpy.linalg.pinv(J @ normal.T)
        tau = self.tau = [QQ.zero()] * (n + 1)
        N = self.N = [[QQ.zero()] * (n + 1) for _ in range(n - 1)]
        for i, o in enumerate(others):
            tau[o] = _round(QQ(float(t[i])), 40)
            for j in range(n - 1):
                N[j][o] = _round(QQ(float(normal[j][i])), 40)
        G = [sum(_round(QQ(float(Af[r][i])), 40) * f for i, f in enumerate(real.equations)) for r in range(n - 1)]
        # the derivatives of the equations in the directions of the complement
        H = []
        for g in G:
            Hl = {(0,) * (n - 1): g}
            for beta in sorted(_multi_indices(n - 1, g.degree()), key=sum)[1:]:
                j = next(i for i in range(n - 1) if beta[i])
                f = Hl[tuple(b - (i == j) for i, b in enumerate(beta))]
                Hl[beta] = sum(N[j][a] * f.derivative(x[a]) for a in range(n + 1) if N[j][a])
            H.append(Hl)
        units = [tuple(int(i == j) for i in range(n - 1)) for j in range(n - 1)]
        D1 = [Hl[u] for Hl in H for u in units]
        # Newton's method for the point
        v = [QQ.zero()] * (n - 1)
        for _ in range(100):
            z = [c[a] + sum(N[j][a] * v[j] for j in range(n - 1)) for a in range(n + 1)]
            M = matrix(QQ, n - 1, n - 1, [d(*z) for d in D1])
            dv = M.solve_right(vector(QQ, [g(*z) for g in G]))
            v = [_round(v[j] - dv[j], bits) for j in range(n - 1)]
            if max(abs(a) for a in dv) < QQ(2)**(-bits):
                break
        else:
            raise ValueError("Newton's method does not converge")
        # Newton's method for the power series and the inverse of the derivative
        D = TUBE_DEGREE
        M = M.inverse()
        Y = [[S(_round(M[i, j], bits)) for j in range(n - 1)] for i in range(n - 1)]
        V = [S(a) for a in v]
        e, done = 1, False
        while True:
            e = min(2 * e, D + 1)
            z = [c[a] + tau[a] * s + sum(N[j][a] * V[j] for j in range(n - 1)) for a in range(n + 1)]
            values = _evaluate(G + D1, z, e)
            JY = _product([values[n - 1 + (n - 1) * r:n - 1 + (n - 1) * (r + 1)] for r in range(n - 1)], Y, e)
            Y = _product(Y, [[(2 if i == j else 0) - JY[i][j] for j in range(n - 1)] for i in range(n - 1)], e)
            Y = [[_round_polynomial(f, bits) for f in row] for row in Y]
            if done:
                break
            V = [_round_polynomial(V[j] - sum(Y[j][r]._mul_trunc_(values[r], e) for r in range(n - 1)), bits)
                 for j in range(n - 1)]
            done = e == D + 1
        self.q = V
        P = self.P = [c[a] + tau[a] * s + sum(N[j][a] * V[j] for j in range(n - 1)) for a in range(n + 1)]
        # the bounds for the contraction mapping theorem
        keys = [(r, beta) for r, Hl in enumerate(H) for beta in Hl]
        h = [{} for _ in H]
        for (r, beta), f in zip(keys, _evaluate([H[r][beta] for r, beta in keys], P)):
            h[r][beta] = f

        def absolute(f):
            return S([abs(a) for a in f.list()])

        rho = real.rho
        T0 = [absolute(sum(Y[i][r] * h[r][(0,) * (n - 1)] for r in range(n - 1))) for i in range(n - 1)]
        K = [[S.zero()] * (n - 1) for _ in range(n - 1)]
        for nu in _multi_indices(n - 1, max(g.degree() for g in G) - 1):
            weight = rho**sum(nu) / _factorial(nu)
            for i in range(n - 1):
                for j in range(n - 1):
                    beta = tuple(b + (m == j) for m, b in enumerate(nu))
                    f = sum(Y[i][r] * h[r][beta] for r in range(n - 1) if beta in h[r])
                    if i == j and not any(nu):
                        f = 1 - f
                    K[i][j] += weight * absolute(S(f))
        # the half-length
        sizes = [max(abs(V[j][a]) for j in range(n - 1)) for a in range(D + 1)]
        radii = [float(sizes[a])**(-1 / a) for a in range(D // 2, D + 1) if sizes[a]]
        if min([0.5] + radii) == 0:
            # the coefficients are too large for floats, so the centre is a singular point
            raise ValueError("the curve seems to be singular at a real point")
        eps = QQ(2)**floor(log2(min([0.5] + radii) / 2))
        while True:
            eta = max(f(eps) for f in T0)
            kappa = max(sum(f(eps) for f in row) for row in K)
            if kappa <= QQ(1) / 2 and eta <= min(real.target, (1 - kappa) * rho / 4):
                break
            eps /= 2
            if eps < QQ(2)**(-30):
                raise ValueError("the curve seems to be singular at a real point")
        self.eps = eps
        self.eta = _power_of_two(eta / (1 - kappa))
        # the data for interval arithmetic
        R = real.RIF
        M = matrix(QQ, [[tau[o]] + [N[j][o] for j in range(n - 1)] for o in others]).inverse()
        self._inverse = [[R(M[i, j]) for j in range(n)] for i in range(n)]
        self._q = [[R(a) for a in f.list()] for f in V]
        self._eps, self._rho = R(eps), R(rho)
        self._radius = float(eps) + (n - 1) * (float(max(absolute(f)(eps) for f in V)) + float(rho)) + 1e-12

    def near(self, V):
        r"""
        Return whether a point may lie in the tube; if it does, then this is ``True``.

        INPUT:

        - ``V`` -- a list of real intervals; the coordinates of a point

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _RealLocus, _Tube
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: real = _RealLocus(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 100)
            sage: T = _Tube(real, [2, 1, 1])
            sage: T.near([real.RIF(4), real.RIF(2), real.RIF(2)]), T.near([real.RIF(0), real.RIF(2), real.RIF(1)])
            (True, False)
        """
        V = [float(a.center()) for a in V]
        if abs(V[self.k]) <= 1e-12 * max(abs(a) for a in V):
            return False
        return max(abs(V[o] / V[self.k] - float(self.c[o])) for o in self.others) <= self._radius

    def contains(self, V):
        r"""
        Return whether a point lies in the interior of the tube, with interval arithmetic.

        INPUT:

        - ``V`` -- a list of real intervals; the coordinates of a point

        OUTPUT: ``True`` if every point in ``V`` lies in the interior of the tube; ``False``
        otherwise. If the point lies on the curve, then it lies on the arc.

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _RealLocus, _Tube
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: real = _RealLocus(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 100)
            sage: T = _Tube(real, [2, 1, 1])
            sage: R = real.RIF
            sage: T.contains([R(4), R(2), R(2)]), T.contains([R(2), R(1), R(1, 1.1)])
            (True, False)
        """
        n = self.n
        Vk = V[self.k]
        if Vk.contains_zero():
            return False
        W = [V[o] / Vk - self.c[o] for o in self.others]
        y = [sum(a * b for a, b in zip(row, W)) for row in self._inverse]
        if not abs(y[0]) < self._eps:
            return False
        for j in range(n - 1):
            q = self.real.RIF.zero()
            for a in reversed(self._q[j]):
                q = q * y[0] + a
            if not abs(y[j + 1] - q) < self._rho:
                return False
        return True

    def endpoints(self):
        r"""
        Return the ends of the arc.

        OUTPUT: a list of two tuples ``(V, end, ahead, direction)``, for `s = \epsilon` and `s =
        -\epsilon`: the coordinates ``V`` of the end as real intervals, the point ``end`` of the
        polynomial approximation and the point ``ahead`` at `3s/2`, as lists of rational numbers,
        and the derivative of the polynomial approximation at the end, as a list of floats

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _RealLocus, _Tube
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: real = _RealLocus(_Equations(P.subscheme(x^4 + y^4 - 17*z^4)), 100)
            sage: T = _Tube(real, [2, 1, 1])
            sage: V, end, ahead, direction = T.endpoints()[0]
            sage: [a.center().n(20) for a in V]
            [1.0000, 0.74883, 0.52732]

        The box ``V`` contains a point of the curve::

            sage: (x^4 + y^4 - 17*z^4)(*V).contains_zero()
            True
        """
        R = self.real.RIF
        n = self.n
        result = []
        for e in (self.eps, -self.eps):
            end = [f(e) for f in self.P]
            radius = [self.eta * sum(abs(self.N[j][a]) for j in range(n - 1)) for a in range(n + 1)]
            V = [R(end[a] - radius[a], end[a] + radius[a]) for a in range(n + 1)]
            ahead = [f(3 * e / 2) for f in self.P]
            direction = [float(f.derivative()(e)) for f in self.P]
            result.append((V, end, ahead, direction))
        return result

    def search(self, search):
        r"""
        Collect the rational points of height at most the bound on the arc.

        INPUT:

        - ``search`` -- a lattice search, see :class:`_LatticeSearch`

        OUTPUT: the number of parts of the arc, see :func:`elkies_points`

        ALGORITHM:

        The length `2h` of the parts is chosen such that the convex body at the centre of the arc
        has about the volume ``volume`` of :class:`_RealLocus`, by bisection. The Taylor
        coefficients `p_l` at the centre `s_0` of a part are computed exactly for `l \le L`,
        where the rest of the expansion is small, and rounded to the precision of the tube. Let
        `b_j` be the integral vector of `2^K \alpha_j/a_j`, where `a_j` is an approximation of the
        bound of `\alpha_j` on the part. Then

        .. MATH::

            |b_j \cdot x| \le c_j = B \Big( \sum_{l \le L} |b_j \cdot p_l| h^l + \|b_j\|_1 \delta +
            \eta \sum_m |b_j \cdot N_m| \Big),

        where `\delta` bounds the rounding errors and the rest of the Taylor expansion, and the
        vectors `x` with `\sum_j (b_j \cdot x)^2 \le \sum_j c_j^2` are enumerated with
        :meth:`_LatticeSearch.lattice`. A part is halved if the volume of its body is more than
        `2^7` times too large.

        EXAMPLES::

            sage: from modsym_gl2.points import _Equations, _LatticeSearch, _RealLocus, _Tube
            sage: P.<x, y, z> = ProjectiveSpace(QQ, 2)
            sage: curve = _Equations(P.subscheme(x^4 + y^4 - 17*z^4))
            sage: real = _RealLocus(curve, 100)
            sage: T = _Tube(real, [2, 1, 1])
            sage: search = _LatticeSearch(curve, 100)
            sage: T.search(search)
            16
            sage: search.points()
            [(2 : 1 : 1)]
        """
        real = self.real
        n = self.n
        B = int(real.bound)
        bits = real.bits
        D = TUBE_DEGREE
        target = log2(real.volume)
        with gmpy2.context(precision=bits):
            unit, exact = mpfr(2)**bits, mpz(2)**bits
            # the length of the parts, from the volume of the body at the centre
            p = [[mpfr(_mpq(f[i])) for f in self.P] for i in range(D + 1)]
            coefficients = []
            for g, gg in _osculating(p[:2 * n + 3], n):
                alpha = [a / gg for a in g]
                coefficients.append(([float(abs(sum(a * b for a, b in zip(alpha, pl)))) for pl in p],
                                     0.5 * log2(float(gg)), float(sum(abs(a) for a in alpha))))

            def logvolume(h):
                return sum(log2(2 * B * sum(a * h**i for i, a in enumerate(cl)) + 1e-300) + lg
                           for cl, lg, _ in coefficients)

            lo, hi = -80.0, log2(float(self.eps))
            if logvolume(2.0**hi) > target:
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if logvolume(2.0**mid) <= target:
                        lo = mid
                    else:
                        hi = mid
            parts = 1
            while float(self.eps) / parts > 2.0**hi:
                parts *= 2
            h = self.eps / parts
            # the Taylor polynomials and the number L of exact terms
            Q = []
            for f in self.P:
                Qa = [f]
                for i in range(1, D + 1):
                    Qa.append(Qa[-1].derivative() / i)
                Q.append(Qa)
            tails = [QQ.zero()] * (n + 2) + [max(_bound(Qa[i], self.eps) for Qa in Q) for i in range(n + 2, D + 1)]
            hf = float(h)
            main = min(sum(a * hf**i for i, a in enumerate(cl)) / norm for cl, _, norm in coefficients)
            L = n + 1
            while L < D and sum(float(tails[i]) * hf**i for i in range(L + 1, D + 1)) > main / 1024:
                L += 1
            N = [[mpz(int(a * 2**bits)) for a in Nj] for Nj in self.N]
            Nf = [[mpfr(a) / unit for a in Nj] for Nj in N]
            eta = _mpq(self.eta)
            K = int(((n + 1) * real.bound).nbits()) + 30
            count = 0
            stack = [(-self.eps + (2 * i + 1) * h, h) for i in range(parts)]
            while stack:
                s0, h = stack.pop()
                hq = _mpq(h)
                hpow = [h**i for i in range(D + 1)]
                delta = QQ(2)**(-bits - 1) * sum(hpow[:L + 1]) + sum(tails[i] * hpow[i] for i in range(L + 1, D + 1))
                delta = _mpq(delta)
                Pt = [[mpz(int((Qa[i](s0) * 2**bits).round())) for Qa in Q] for i in range(L + 1)]
                p = [[mpfr(a) / unit for a in pl] for pl in Pt]
                rows, approximations = [], []
                for g, gg in _osculating(p, n):
                    alpha = [a / gg for a in g]
                    a = sum(abs(sum(u * v for u, v in zip(alpha, pl))) * mpfr(hq)**i for i, pl in enumerate(p))
                    # the errors delta and eta are included, since a form can vanish on the arc, for
                    # example on a line, and then the bound would be zero without them
                    a = B * (a + mpfr(eta) * sum(abs(sum(u * v for u, v in zip(alpha, Nm))) for Nm in Nf)
                             + mpfr(delta) * sum(abs(u) for u in alpha))
                    rows.append([mpz(gmpy2.rint(u / a * mpfr(2)**K)) for u in alpha])
                    approximations.append(log2(float(a)) + 0.5 * log2(float(gg)))
                # the exact bounds
                bound2, logvolume_part = mpq(0), 0.0
                for b, la in zip(rows, approximations):
                    c = sum(abs(sum(u * v for u, v in zip(b, pl))) * hq**i for i, pl in enumerate(Pt)) / exact
                    c = sum(abs(u) for u in b) * delta + c
                    c += eta * sum(abs(sum(u * v for u, v in zip(b, Nm))) for Nm in N) / exact
                    c *= B
                    bound2 += c * c
                    logvolume_part += log2(2 * float(c)) - K + la
                if logvolume_part > target + 7 and h > QQ(2)**(-60):
                    stack += [(s0 - h / 2, h / 2), (s0 + h / 2, h / 2)]
                    continue
                count += 1
                A = IntegerMatrix.from_matrix([[int(b[t]) for b in rows] for t in range(n + 1)])
                U = IntegerMatrix.identity(n + 1)
                LLL.reduction(A, U)
                basis = [[U[t, j] for j in range(n + 1)] for t in range(n + 1)]
                gram = [[sum(A[t, j] * A[u, j] for j in range(n + 1)) for u in range(n + 1)] for t in range(n + 1)]
                search.lattice(basis, gram, int(bound2.numerator // bound2.denominator))
        return count


def _osculating(p, n):
    r"""
    Return the Gram-Schmidt orthogonalization of vectors, without the vectors that depend on the
    previous ones.

    INPUT:

    - ``p`` -- a list of vectors of length `n + 1`, as lists of ``mpfr`` numbers

    - ``n`` -- positive integer

    OUTPUT: a list of `n + 1` pairs ``(g, gg)``, where `g` is orthogonal to the previous vectors
    and ``gg`` `= g \cdot g`. The vectors whose part that is orthogonal to the previous ones is
    less than `2^{-32}` times their norm are skipped; if there are fewer than `n + 1` vectors
    left, then the standard basis vectors are used.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from modsym_gl2.points import _osculating
        sage: p = [[mpfr(1), mpfr(0), mpfr(0)], [mpfr(2), mpfr(0), mpfr(0)], [mpfr(1), mpfr(1), mpfr(0)]]
        sage: [[float(a) for a in g] for g, _ in _osculating(p, 2)]
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    """
    result = []
    basis = [[mpfr(int(i == j)) for j in range(n + 1)] for i in range(n + 1)]
    for v in list(p) + basis:
        g = list(v)
        for u, uu in result:
            mu = sum(a * b for a, b in zip(g, u)) / uu
            g = [a - mu * b for a, b in zip(g, u)]
        gg = sum(a * a for a in g)
        if gg > mpfr(2)**(-64) * sum(a * a for a in v):
            result.append((g, gg))
            if len(result) == n + 1:
                return result
    raise ValueError("the vectors do not span the space")


def _evaluate(polynomials, z, e=None):
    r"""
    Return the values of polynomials at power series.

    INPUT:

    - ``polynomials`` -- a list of polynomials in `n + 1` variables over `\QQ`

    - ``z`` -- a list of `n + 1` univariate polynomials over `\QQ`

    - ``e`` -- positive integer or ``None`` (default); if given, then the values are truncated at
      the degree `e`

    The monomials are computed once for all polynomials.

    EXAMPLES::

        sage: from modsym_gl2.points import _evaluate
        sage: R.<x, y> = QQ[]
        sage: S.<s> = QQ[]
        sage: _evaluate([x^2 + y, x*y], [1 + s, s^2]), _evaluate([x^2 + y, x*y], [1 + s, s^2], 2)
        ([2*s^2 + 2*s + 1, s^3 + s^2], [2*s + 1, 0])
    """
    S = z[0].parent()
    cache = {(0,) * len(z): S.one()}

    def monomial(exponents):
        m = cache.get(exponents)
        if m is None:
            i = next(i for i, a in enumerate(exponents) if a)
            m = monomial(exponents[:i] + (exponents[i] - 1,) + exponents[i + 1:])
            m = m * z[i] if e is None else m._mul_trunc_(z[i], e)
            cache[exponents] = m
        return m

    return [sum((c * monomial(tuple(a)) for a, c in f.dict().items()), S.zero()) for f in polynomials]


def _product(A, B, e):
    r"""
    Return the product of two matrices of univariate polynomials, truncated at the degree `e`.

    EXAMPLES::

        sage: from modsym_gl2.points import _product
        sage: S.<s> = QQ[]
        sage: _product([[1 + s, s]], [[s], [S(1)]], 2)
        [[2*s]]
    """
    return [[sum((A[i][r]._mul_trunc_(B[r][j], e) for r in range(len(B))), A[0][0].parent().zero())
             for j in range(len(B[0]))] for i in range(len(A))]


def _multi_indices(k, d):
    r"""
    Return the multi-indices of length `k` and degree at most `d`.

    EXAMPLES::

        sage: from modsym_gl2.points import _multi_indices
        sage: _multi_indices(2, 2)
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)]
    """
    if k == 0:
        return [()]
    return [(i,) + b for i in range(d + 1) for b in _multi_indices(k - 1, d - i)]


def _factorial(nu):
    r"""
    Return the factorial `\nu! = \prod_i \nu_i!` of a multi-index `\nu`.

    EXAMPLES::

        sage: from modsym_gl2.points import _factorial
        sage: _factorial((2, 3))
        12
    """
    result = 1
    for a in nu:
        result *= factorial(a)
    return result


def _round(a, bits):
    r"""
    Return the largest multiple of `2^{-bits}` that is at most a rational number.

    EXAMPLES::

        sage: from modsym_gl2.points import _round
        sage: _round(1/3, 4), _round(-1/3, 4)
        (5/16, -3/8)
    """
    return QQ((QQ(a) * 2**bits).floor()) / 2**bits


def _round_polynomial(f, bits):
    r"""
    Return the polynomial whose coefficients are those of a polynomial over `\QQ`, rounded down to
    multiples of `2^{-bits}`.

    EXAMPLES::

        sage: from modsym_gl2.points import _round_polynomial
        sage: S.<s> = QQ[]
        sage: _round_polynomial(1/3 + s/5, 4)
        3/16*s + 5/16
    """
    return f.parent()((f.numerator() * 2**bits) // f.denominator()) / 2**bits


def _bound(f, eps):
    r"""
    Return the bound `\sum_a |f_a| \epsilon^a` of a polynomial `f(s) = \sum_a f_a s^a` for `|s|
    \le \epsilon`.

    EXAMPLES::

        sage: from modsym_gl2.points import _bound
        sage: S.<s> = QQ[]
        sage: _bound(1 - 2*s + s^2, 1/2)
        9/4
    """
    return f.parent()([abs(a) for a in f.list()])(eps)


def _mpq(a):
    r"""
    Return a rational number as a number of the type ``mpq``.

    EXAMPLES::

        sage: from modsym_gl2.points import _mpq
        sage: _mpq(-3/4)
        mpq(-3,4)
    """
    a = QQ(a)
    return mpq(int(a.numerator()), int(a.denominator()))


def _power_of_two(a):
    r"""
    Return the smallest power of `2` that is at least a positive rational number, or `2^{-1000}`
    if the number is `0`.

    EXAMPLES::

        sage: from modsym_gl2.points import _power_of_two
        sage: _power_of_two(3/8), _power_of_two(1/4), _power_of_two(0) == 2^-1000
        (1/2, 1/4, True)
    """
    a = QQ(a)
    if not a:
        return QQ(2)**(-1000)
    k = a.numerator().nbits() - a.denominator().nbits() - 1
    while QQ(2)**k < a:
        k += 1
    while QQ(2)**(k - 1) >= a:
        k -= 1
    return QQ(2)**k
