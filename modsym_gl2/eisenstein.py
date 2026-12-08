r"""
Traces of products of Eisenstein series

This file computes the Fourier expansions of some modular forms on the group
`\Gamma_G` of a subgroup `G` of `\GL_2(\ZZ/N\ZZ)`. It follows Section 4 of
[Zyw2022]_.

Let `N \ge 3` be an integer, let `\zeta_N = e^{2 \pi i/N}` and `q_N = e^{2 \pi i
\tau/N}`. For `v = (a, b)` in `(\ZZ/N\ZZ)^2` there is an Eisenstein series of
weight one

.. MATH::

    E_v = c_v + \sum_{\substack{m, n \ge 1 \\ m \equiv a}} \zeta_N^{bn} q_N^{mn}
    - \sum_{\substack{m, n \ge 1 \\ m \equiv -a}} \zeta_N^{-bn} q_N^{mn}

on `\Gamma(N)`. Its constant coefficient is

.. MATH::

    c_{(a, b)} = \begin{cases}
    0 & \text{if } a = b = 0, \\
    \frac{1}{2} \frac{1 + \zeta_N^b}{1 - \zeta_N^b} & \text{if } a = 0 \ne b, \\
    \frac{1}{2} - \frac{a}{N} & \text{if } 0 < a < N.
    \end{cases}

The group `\GL_2(\ZZ/N\ZZ)` acts from the right on the modular forms of weight
`k` on `\Gamma(N)` whose Fourier coefficients are in the field `\QQ(\zeta_N)`: a
matrix in `\SL_2(\ZZ)` acts in the usual way, and the diagonal matrix with
entries `1` and `d` acts on the Fourier coefficients by `\zeta_N \mapsto
\zeta_N^d`. A matrix `A` maps `E_v` to `E_{vA}`. The forms that are fixed by `G`
are a vector space `M_{k, G}` over the field

.. MATH::

    K_G = \QQ(\zeta_N)^{\det(G)},

and a basis of it is a basis of the space of modular forms on `\Gamma_G` over
the complex numbers. In particular, if the determinants of `G` are all units,
then `K_G = \QQ`, and `M_{k, G}` consists of the modular forms that are defined
over `\QQ` on the modular curve `X_G`.

By a theorem of Khuri-Makdisi [Khu2012]_, the products of `k \ge 2` Eisenstein
series of weight one generate the modular forms of weight `k` on `\Gamma(N)`. So
the vector space `M_{k, G}` is generated over `\QQ` by the traces

.. MATH::

    \sum_{A \in G} \zeta_N^{j \det(A)} E_{v_1 A} \cdots E_{v_k A}.

ALGORITHM:

We compute with polynomials modulo prime numbers `\ell` that are congruent to
`1` modulo `N`. There we can replace `\zeta_N` by an element of `\GF{\ell}`, in
`\phi(N)` different ways. The sum of products is evaluated at sufficiently many
points, so that we only need to multiply numbers. The Chinese remainder theorem
gives the Fourier coefficients in `\ZZ[\zeta_N]`.

EXAMPLES::

    sage: from modsym_gl2.eisenstein import eisenstein_series
    sage: eisenstein_series(3, (0, 1), 8)
    1/3*zeta3 + 1/6 + (2*zeta3 + 1)*q^3 + O(q^8)
    sage: eisenstein_series(5, (1, 0), 8)
    3/10 + q + q^2 + q^3 + q^5 + 2*q^6 + q^7 + O(q^8)

REFERENCES:

.. [Khu2012] K. Khuri-Makdisi, *Moduli interpretation of Eisenstein series*,
   Int. J. Number Theory 8 (2012), 715--748, :arxiv:`0903.1439`.

.. [Zyw2022] D. Zywina, *Explicit open images for elliptic curves over* `\QQ`,
   :arxiv:`2206.14959`.
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from math import gcd

import numpy as np
from scipy.sparse import csr_matrix

from sage.arith.misc import is_prime, primitive_root, sigma
from sage.matrix.constructor import matrix
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import CyclotomicField
from sage.rings.polynomial.cyclotomic import cyclotomic_coeffs
from sage.rings.power_series_ring import PowerSeriesRing
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject

from .coset_table import CosetTable
from .gl2zn import gl2_mul
from .group import _determinant_one_subgroup, _lift_generators

# An upper bound for the prime numbers. The product of two numbers below this
# bound is less than 2^52.
MAX_PRIME = 2**26


def eisenstein_series(N, v, prec):
    r"""
    Return the Fourier expansion of the Eisenstein series `E_v` of weight one.

    INPUT:

    - ``N`` -- integer, at least `3`

    - ``v`` -- pair of integers

    - ``prec`` -- positive integer

    OUTPUT: a power series in `q_N` over the cyclotomic field `\QQ(\zeta_N)`

    EXAMPLES::

        sage: from modsym_gl2.eisenstein import eisenstein_series
        sage: eisenstein_series(4, (0, 1), 10)
        1/2*zeta4 + 2*zeta4*q^4 + 2*zeta4*q^8 + O(q^10)
        sage: eisenstein_series(4, (1, 1), 5)
        1/4 + zeta4*q - q^2 + q^4 + O(q^5)

    TESTS:

    The transformation law::

        sage: def value(N, v, tau):
        ....:     return eisenstein_series(N, v, 200).polynomial().change_ring(CC)(CC(exp(2*pi*I*tau/N)))
        sage: g = SL2Z([2, 1, 5, 3])
        sage: tau = CC(-0.6, 0.2)
        sage: for N in (3, 4, 5, 6):
        ....:     for v in cartesian_product([range(N)]*2):
        ....:         x = value(N, v, g.acton(tau))
        ....:         y = value(N, vector(v)*g.matrix(), tau) * (5*tau + 3)
        ....:         assert abs(x - y) < 1e-8
    """
    N = ZZ(N)
    K = CyclotomicField(N)
    z = K.gen()
    a, b = (ZZ(x) % N for x in v)
    c = [K.zero()] * prec
    if a:
        c[0] = K(QQ(1)/2 - a/N)
    elif b:
        c[0] = (1 + z**b) / (1 - z**b) / 2
    for m in range(1, prec):
        for n in range(1, (prec - 1) // m + 1):
            if (m - a) % N == 0:
                c[m*n] += z**(b*n % N)
            if (m + a) % N == 0:
                c[m*n] -= z**(-b*n % N)
    return PowerSeriesRing(K, 'q')(c, prec)


def matmul_mod(A, B, ell):
    r"""
    Return the product of two matrices modulo a prime number.

    INPUT:

    - ``A``, ``B`` -- two-dimensional numpy arrays of integers between `0` and
      ``ell - 1``

    - ``ell`` -- prime number less than `2^{26}`

    EXAMPLES::

        sage: from modsym_gl2.eisenstein import matmul_mod
        sage: import numpy as np
        sage: ell = previous_prime(2^26)
        sage: A, B = random_matrix(GF(ell), 5, 20), random_matrix(GF(ell), 20, 7)
        sage: C = matmul_mod(*(np.array(X.lift().rows(), dtype=np.int64) for X in (A, B)), ell)
        sage: matrix(GF(ell), C.tolist()) == A * B
        True

    TESTS::

        sage: A = np.full((2, 40000), ell - 1)
        sage: matmul_mod(A, A.T, int(ell))
        array([[40000, 40000],
               [40000, 40000]])
    """
    ell = int(ell)
    # Use floating point numbers, because this is much faster. They are exact,
    # since 2^13 * 2^26 * 2^14 = 2^53.
    step = 2**14
    result = 0
    for i in range(0, A.shape[1], step):
        block = A[:, i:i + step]
        F = B[i:i + step].astype(np.float64)
        high = ((block >> 13).astype(np.float64) @ F).astype(np.int64) % ell
        low = ((block & 8191).astype(np.float64) @ F).astype(np.int64)
        result = (result + (high << 13) + low) % ell
    return result


class _EisensteinTable(SageObject):
    r"""
    Values of the Eisenstein series of weight one modulo a prime number.

    INPUT:

    - ``N`` -- integer, at least `3`

    - ``k`` -- positive integer; the number of factors of the products

    - ``h`` -- divisor of ``N``; the products are added such that the sum is a
      power series in `q_h`

    - ``prec`` -- positive integer; the number of coefficients of the power
      series in `q_h` that we want to know

    - ``bound`` -- integer; an upper bound for the prime number

    ATTRIBUTES:

    - ``ell`` -- prime number that is congruent to `1` modulo ``N``

    - ``z`` -- an element of order ``N`` modulo ``ell``

    - ``values`` -- the values of the polynomials `2N E_v` at some points,
      where `q_N = x^i` and `x` is a root of unity modulo ``ell``; the row number
      `aN + b` belongs to the vector `v = (a, b)`

    - ``interpolation`` -- matrix; the product of a vector of values and this
      matrix is the vector of coefficients

    EXAMPLES:

    The theta series of the lattice `A_2`, which is a modular form on
    `\Gamma_1(3)`, is proportional to the Eisenstein series `E_{(0, 1)}`::

        sage: from modsym_gl2.eisenstein import _EisensteinTable, matmul_mod
        sage: E = _EisensteinTable(3, 1, 1, 8, 2^26)
        sage: matmul_mod(E.values[1:2], E.interpolation, E.ell) * pow(2*E.z + 1, -1, E.ell) % E.ell
        array([[ 1,  6,  0,  6,  6,  0,  0, 12]])
    """
    def __init__(self, N, k, h, prec, bound):
        r"""
        TESTS::

            sage: from modsym_gl2.eisenstein import _EisensteinTable, eisenstein_series, matmul_mod
            sage: for N in (3, 4, 5, 12):
            ....:     for prec in (1, 2, 20):
            ....:         E = _EisensteinTable(N, 1, N, prec, 2^26)
            ....:         A = matmul_mod(E.values, E.interpolation, E.ell)
            ....:         for a, b in cartesian_product([range(N)]*2):
            ....:             f = 2*N*eisenstein_series(N, (a, b), prec)
            ....:             f = [x.polynomial().change_ring(GF(E.ell))(E.z) for x in f.padded_list(prec)]
            ....:             assert A[a*N + b].tolist() == f
            sage: _EisensteinTable(3, 2, 1, 10^7, 2^26)
            Traceback (most recent call last):
            ...
            NotImplementedError: the level or the precision is too large
        """
        N, k, h, prec = int(N), int(k), int(h), int(prec)
        m = N // h
        P = (prec - 1)*m + 1             # the number of coefficients in q_N
        # A product of k polynomials in q_N of degree P - 1 that is a polynomial
        # in q_h has degree at most k*(prec - 1) in q_h. We evaluate it at q_h =
        # 1, w, ..., w^(R - 1), where w is an element of order R.
        if prec == 1:
            L, R = N, 1
        else:
            t = -(-(k*(prec - 1) + 1) // h)
            L, R = N*t, h*t
        ell = (int(bound) - 2) // L * L + 1
        while ell > 4*L and not is_prime(ell):
            ell -= L
        if ell <= 4*L:
            raise NotImplementedError("the level or the precision is too large")
        g = int(primitive_root(ell, check=False))
        root = pow(g, (ell - 1)//L, ell)
        powers = [1]
        for _ in range(L - 1):
            powers.append(powers[-1]*root % ell)
        powers = np.array(powers, dtype=np.int64)
        zpowers = powers[::L//N]
        b = np.arange(N)
        # the constant coefficients of the polynomials 2*N*E_v
        E = np.zeros((N, N, R), dtype=np.int64)
        E[:, :, :] = N - 2*b[:, None, None]
        E[0] = [[0]] + [[N*(1 + z)*pow(1 - z, -1, ell) % ell] for z in zpowers[1:].tolist()]
        if P > 1:
            # the values of the sums of q_N^(i*n), for given i and n modulo N
            rows, columns = [], []
            for i in range(1, P):
                n = np.arange(1, (P - 1)//i + 1)
                rows.append(i % N * N + n % N)
                columns.append(i*n)
            rows, columns = np.concatenate(rows), np.concatenate(columns)
            A = csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, columns)), shape=(N*N, P))
            # E can be large. So we compute only some columns at a time.
            step = 2**22 // max(P, N*N) + 1
            for j in range(0, R, step):
                F = A @ powers[np.outer(np.arange(P), np.arange(j, min(j + step, R))) % L] % ell
                # multiply by the roots of unity
                F = F.reshape(N, N, -1).transpose(1, 0, 2).reshape(N, -1)
                F = matmul_mod(zpowers[np.outer(b, b) % N], F, ell)
                F = F.reshape(N, N, -1).transpose(1, 0, 2)
                E[:, :, j:j + step] += 2*N*(F - F[-b % N][:, -b % N])
        E %= ell
        self.ell = ell
        self.z = int(zpowers[1])
        self.values = E.reshape(N*N, R)
        # compute the rows of this matrix one after the other, for the same reason
        self.interpolation = np.empty((R, prec), dtype=np.int64)
        e = np.arange(prec) * m
        powers = powers * pow(R, -1, ell) % ell
        for i in range(R):
            self.interpolation[i] = powers[-i*e % L]


class EisensteinTraces(SageObject):
    r"""
    Traces of products of Eisenstein series of weight one.

    See :mod:`modsym_gl2.eisenstein`.

    INPUT:

    - ``group`` -- a group, see :func:`~modsym_gl2.group.GammaG`

    - ``k`` -- positive integer; the number of factors of the products

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.eisenstein import EisensteinTraces
        sage: E = EisensteinTraces(Gamma_ns_plus(7), 2); E
        Traces of products of 2 Eisenstein series of level 7 for Congruence Subgroup Gamma_ns+(7)

    For the groups of level `1` and `2` we use Eisenstein series of level `3` and
    `4`::

        sage: EisensteinTraces(GammaG(1, []), 4)
        Traces of products of 4 Eisenstein series of level 3 for Congruence Subgroup Gamma_G(1) with G generated by []
    """
    def __init__(self, group, k):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: for G in (Gamma_ns_plus(7), GammaG(Gamma0(6)), GammaG(8, [[1, 1, 0, 3], [1, 0, 4, 1]])):
            ....:     E = EisensteinTraces(G, 2)
            ....:     assert {tuple(x) for x in E._elements.transpose(0, 2, 1).reshape(4, -1).T.tolist()} == {
            ....:         tuple(x.matrix().list()) for x in G.gl2_group()}
            sage: EisensteinTraces(GammaG(1, []), 4)._elements.shape
            (4, 2, 24)
        """
        self._group = group
        self._k = int(k)
        N = int(group.level())
        if N >= 3:
            section = group._section
            table = group._table
            if table.modulus() != N:
                table = CosetTable(N, group._sl2_gens)
        else:
            gens = _lift_generators(group._gens, N, N + 2)
            N += 2
            section, sl2_gens = _determinant_one_subgroup(N, gens)
            table = CosetTable(N, sl2_gens)
        self._N = N
        self._units = [e for e in range(1, N) if gcd(e, N) == 1]
        self._dets = sorted(section)
        # an array that contains the entries of the elements of G; the three
        # indices are the entry, the determinant, and the number of the element
        # among those with the same determinant
        a, b, c, d = table.elements()
        self._elements = np.array([[a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h]
                                   for e, f, g, h in (section[x] for x in self._dets)],
                                  dtype=np.int64).transpose(1, 0, 2) % N

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: EisensteinTraces(Gamma_ns_plus(2), 2)  # indirect doctest
            Traces of products of 2 Eisenstein series of level 3 for Congruence Subgroup Gamma_ns+(2)
        """
        return f"Traces of products of {self._k} Eisenstein series of level {self._N} for {self._group}"

    def level(self):
        r"""
        Return the level `N` of the Eisenstein series.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: EisensteinTraces(Gamma_ns_plus(2), 2).level()
            3
        """
        return ZZ(self._N)

    def period(self, gamma=(1, 0, 0, 1)):
        r"""
        Return the smallest positive integer `h` such that the modular forms of
        weight `k` on `\Gamma_G`, after the action of ``gamma``, are power
        series in `q_h`.

        INPUT:

        - ``gamma`` -- 4-tuple of integers; a matrix of determinant `1`

        EXAMPLES:

        This is the width of the cusp, or twice the width if the weight is odd
        and the cusp is irregular::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: G = GammaG(Gamma1(4))
            sage: [G.cusp_width(c) for c in G.cusps()]
            [4, 1, 1]
            sage: E = EisensteinTraces(G, 2)
            sage: [E.period(x) for x in ((0, -1, 1, 0), (1, 0, 2, 1), (1, 0, 0, 1))]
            [4, 1, 1]
            sage: E = EisensteinTraces(G, 3)
            sage: [E.period(x) for x in ((0, -1, 1, 0), (1, 0, 2, 1), (1, 0, 0, 1))]
            [4, 2, 1]
        """
        c = (gamma[0], gamma[2])
        h = self._group.cusp_width(c)
        if self._k % 2 and not self._group.is_regular_cusp(c):
            h *= 2
        return ZZ(h)

    def fixing_units(self, gamma=(1, 0, 0, 1)):
        r"""
        Return the units `e` modulo `N` such that the Fourier coefficients of
        `f|\gamma` are fixed by the automorphism `\zeta_N \mapsto \zeta_N^e`, for
        all modular forms `f` of weight `k` that are fixed by `G`.

        INPUT:

        - ``gamma`` -- 4-tuple of integers; a matrix of determinant `1`

        OUTPUT: the list of the units `e` such that `\gamma \begin{pmatrix} 1 & 0
        \\ 0 & e \end{pmatrix} \gamma^{-1}` is in `G`, or also in `-G` if `k` is
        even

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: EisensteinTraces(GammaG(Gamma1(8)), 2).fixing_units()
            [1, 3, 5, 7]
            sage: EisensteinTraces(GammaG(Gamma1(8)), 2).fixing_units((0, -1, 1, 0))
            [1, 7]
            sage: EisensteinTraces(GammaG(Gamma1(8)), 3).fixing_units((0, -1, 1, 0))
            [1]
            sage: EisensteinTraces(Gamma_ns_plus(7), 2).fixing_units()
            [1, 6]
        """
        N, G = self._N, self._group
        a, b, c, d = gamma
        result = []
        for e in self._units:
            x = gl2_mul(gl2_mul(gamma, (1, 0, 0, e), N), (d, -b, -c, a), N)
            if G.gl2_contains(x) or (self._k % 2 == 0 and G.gl2_contains([-y for y in x])):
                result.append(e)
        return result

    def _coefficients(self, table, vectors, exponents, units, gamma):
        r"""
        Return the Fourier coefficients of some traces modulo a prime number.

        INPUT:

        - ``table`` -- :class:`_EisensteinTable`

        - ``vectors`` -- tuple of `k` pairs of integers

        - ``exponents`` -- list of integers `j`

        - ``units`` -- list of integers `e` that are prime to `N`

        - ``gamma`` -- 4-tuple of integers

        OUTPUT: a numpy array with three indices `e`, `j` and `n`; it contains
        the coefficients of `q_h^n` in the Fourier expansions of `f|\gamma`,
        where `f` is the trace of `(2N)^k \zeta_N^j E_{v_1} \cdots E_{v_k}`, and
        where `\zeta_N` is replaced by the `e`-th power of the element ``z`` of
        the finite field

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces, _EisensteinTable
            sage: E = EisensteinTraces(GammaG(1, []), 4)
            sage: table = _EisensteinTable(3, 4, 1, 6, 2^26)
            sage: A = E._coefficients(table, ((0, 1), (0, 1), (0, 1), (0, 1)), [0], [1], (1, 0, 0, 1))
            sage: (A[0, 0] * pow(int(A[0, 0, 0]), -1, table.ell) % table.ell).tolist()
            [1, 240, 2160, 6720, 17520, 30240]
        """
        N, ell = self._N, table.ell
        # the vectors v*A*gamma, where A is in G
        A = self._elements
        e, f, g, h = (int(x) % N for x in gamma)
        a, b, c, d = A[0]*e + A[1]*g, A[0]*f + A[1]*h, A[2]*e + A[3]*g, A[2]*f + A[3]*h
        rows = [((x*a + y*c) % N * N, (x*b + y*d) % N) for x, y in vectors]
        # the powers of z
        zpowers = [1]
        for _ in range(N - 1):
            zpowers.append(zpowers[-1] * table.z % ell)
        zpowers = np.array(zpowers, dtype=np.int64)
        jd = np.outer(np.array(exponents, dtype=np.int64) % N, self._dets) % N
        result = []
        for e in units:
            # the sums of the products, for the elements of given determinant
            indices = [X + Y*e % N for X, Y in rows]
            sums = np.array([_sum_of_products(table.values, [x[i] for x in indices], ell)
                             for i in range(len(self._dets))])
            sums = matmul_mod(sums, table.interpolation, ell)
            result.append(matmul_mod(zpowers[jd*e % N], sums, ell))
        return np.array(result)

    def _bound(self, prec, h):
        r"""
        Return an upper bound for the absolute values of the integers that are
        computed by :meth:`matrix`.

        INPUT:

        - ``prec`` -- positive integer

        - ``h`` -- positive integer; the period

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: E = EisensteinTraces(Gamma_ns_plus(7), 2)
            sage: B = E._bound(10, 7); B
            3698688
            sage: max(abs(x) for x in E.matrix([(((0, 1), (1, 1)), 0)], 10).list()) < B
            True
        """
        N = self._N
        P = (prec - 1)*(N // h) + 1
        # Write the coefficients of 2*N*E_v as linear combinations of roots of
        # unity. This is a bound for the sums of the absolute values of the
        # coefficients of these linear combinations.
        norms = [max(N, N*N // 2)]
        norms += [4*N*int(sigma(n, 0)) for n in range(1, P)]
        f = ZZ['x'](norms).power_trunc(self._k, P)
        norm = max(f[i] for i in range(0, P, N // h))
        norm *= self._elements[0].size
        # now use the basis 1, z, ..., z^(phi(N) - 1) of Z[z]
        R = ZZ['x']
        phi = R(cyclotomic_coeffs(N, sparse=False))
        x = R.gen()
        y, m = R.one(), 1
        for _ in range(N):
            y = y * x % phi
            m = max(m, *(abs(c) for c in y))
        return norm * m

    def matrix(self, traces, prec, gamma=(1, 0, 0, 1)):
        r"""
        Return the Fourier coefficients of some traces.

        INPUT:

        - ``traces`` -- list of pairs `((v_1, \ldots, v_k), j)`, where the
          `v_i` are pairs of integers and `j` is an integer

        - ``prec`` -- positive integer

        - ``gamma`` -- 4-tuple of integers; a matrix of determinant `1`

        OUTPUT: an integral matrix; for each trace it has a row that contains
        the coefficients of `q_h^0, \ldots, q_h^{\mathrm{prec} - 1}` in the
        Fourier expansion of `f|\gamma`, where `f` is the trace of `(2N)^k
        \zeta_N^j E_{v_1} \cdots E_{v_k}`; each coefficient is given by
        `\phi(N)` integers, with respect to the basis `1, \zeta_N, \zeta_N^2,
        \ldots` of `\ZZ[\zeta_N]`

        EXAMPLES:

        The modular form `E_4` on `\SL_2(\ZZ)`::

            sage: from modsym_gl2.all import *
            sage: from modsym_gl2.eisenstein import EisensteinTraces
            sage: E = EisensteinTraces(GammaG(1, []), 4)
            sage: E.matrix([(((0, 1), (0, 1), (0, 1), (0, 1)), 0)], 3) / 144
            [   1    0  240    0 2160    0]

        TESTS:

        Compare with the definition::

            sage: from modsym_gl2.eisenstein import eisenstein_series
            sage: def trace(G, vectors, j, gamma, prec):
            ....:     N = G.level()
            ....:     z = CyclotomicField(N).gen()
            ....:     f = 0
            ....:     for A in G.gl2_group():
            ....:         A = A.matrix().lift()
            ....:         f += z^(j*A.det()) * prod(2*N*eisenstein_series(N, vector(v)*A*matrix(2, gamma), N*prec) for v in vectors)
            ....:     return f
            sage: for G in (GammaG(4, [[1, 1, 2, 3], [3, 0, 0, 3]]), GammaG(5, [[0, 2, 1, 0]]),
            ....:           GammaG(Gamma0(3)), GammaG(3, [])):
            ....:     for vectors in (((0, 1), (1, 2)), ((1, 1), (1, 0), (0, 2))):
            ....:         k = len(vectors)
            ....:         E = EisensteinTraces(G, k)
            ....:         for gamma in ((1, 0, 0, 1), (0, -1, 1, 0), (1, 0, 2, 1)):
            ....:             prec, h, j = 3, E.period(gamma), 2
            ....:             f = trace(G, vectors, j, gamma, prec)
            ....:             m = G.level() // h
            ....:             assert all(f[i] == 0 or i % m == 0 for i in range(prec*m))
            ....:             row = flatten([f[i*m].list() for i in range(prec)])
            ....:             assert E.matrix([(vectors, j)], prec, gamma).list() == row
        """
        h = self.period(gamma)
        N = self._N
        phi = len(self._units)
        # collect the traces with the same vectors
        groups = {}
        for i, (vectors, j) in enumerate(traces):
            groups.setdefault(tuple(vectors), []).append((i, j))
        # it is sufficient to compute the conjugates for one unit in each coset
        # of the group of units that fix the coefficients
        fixing_units = self.fixing_units(gamma)
        units = []
        number = {}
        for e in self._units:
            if e not in number:
                for x in fixing_units:
                    number[e*x % N] = len(units)
                units.append(e)
        numbers = [number[e] for e in self._units]
        bound = 2*self._bound(prec, h) + 1
        residues, modulus, below = None, 1, MAX_PRIME
        while modulus < bound:
            table = None
            table = _EisensteinTable(N, self._k, h, prec, below)
            ell = below = table.ell
            # the matrix that gives the coefficients with respect to the basis of
            # Z[zeta] if we know their reductions for zeta = z^e
            F = GF(ell)
            z = F(table.z)
            inverse = matrix(F, [[z**(e*i) for i in range(phi)] for e in self._units]).inverse()
            inverse = np.array(inverse.lift().list(), dtype=np.int64).reshape(phi, phi)
            new = np.zeros((len(traces), prec, phi), dtype=np.int64)
            for vectors, pairs in groups.items():
                A = self._coefficients(table, vectors, [j for _, j in pairs], units, gamma)
                A = matmul_mod(inverse, A[numbers].reshape(phi, -1), ell)
                A = A.reshape(phi, len(pairs), prec).transpose(1, 2, 0)
                new[[i for i, _ in pairs]] = A
            # Chinese remainder theorem
            if residues is None:
                residues = new
            else:
                t = (new - (residues % ell).astype(np.int64)) * pow(modulus, -1, ell) % ell
                residues = residues.astype(object) + modulus * t.astype(object)
            modulus *= ell
        entries = residues.ravel().tolist()
        half = modulus // 2
        entries = [x - modulus if x > half else x for x in entries]
        return matrix(ZZ, len(traces), prec*phi, entries)


def _sum_of_products(values, indices, ell):
    r"""
    Return sums of products of rows of a matrix modulo a prime number.

    INPUT:

    - ``values`` -- two-dimensional numpy array of integers between `0` and
      ``ell - 1``

    - ``indices`` -- list of one-dimensional numpy arrays of the same length

    - ``ell`` -- prime number less than `2^{26}`

    OUTPUT: the vector `\sum_i v_{a_i} v_{b_i} \cdots`, where `v_0, v_1, \ldots`
    are the rows of ``values``, where `(a_i), (b_i), \ldots` are the arrays in
    ``indices``, and where the product of vectors is the componentwise product

    EXAMPLES::

        sage: from modsym_gl2.eisenstein import _sum_of_products
        sage: import numpy as np
        sage: values = np.array([[1, 2], [3, 4], [5, 6]])
        sage: _sum_of_products(values, [np.array([0, 1]), np.array([2, 2])], 101)
        array([20, 36])
        sage: _sum_of_products(values, [np.array([0, 1]), np.array([2, 2]), np.array([1, 1])], 101)
        array([60, 43])
        sage: _sum_of_products(values, [np.array([0, 1])], 101)
        array([4, 6])
    """
    size = values.shape[1]
    total = np.zeros(size, dtype=np.int64)
    # at most 2^10 summands, which are less than 2^52
    step = min(1024, max(16, 2**18 // size))
    for i in range(0, len(indices[0]), step):
        block = values[indices[0][i:i + step]]
        for index in indices[1:-1]:
            block = block * values[index[i:i + step]] % ell
        if len(indices) > 1:
            total += np.einsum('ij,ij->j', block, values[indices[-1][i:i + step]]) % ell
        else:
            total += block.sum(axis=0) % ell
    return total % ell
