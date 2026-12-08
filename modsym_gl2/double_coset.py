r"""
Double cosets of subgroups of `\GL_2(\ZZ/N\ZZ)`

Let `G` and `H` be subgroups of `\GL_2(\ZZ/N\ZZ)`, for possibly different `N`,
and let `U_G` and `U_H` be their inverse images in `\GL_2(\hat\ZZ)`. Let
`\alpha` be an integral matrix of determinant `D \ne 0`, and let `x` be the
element of `\GL_2(\mathbf{A}_f)` that is equal to `\alpha` at the prime numbers
that divide a given integer `m`, and equal to `1` at all others. Usually `m = D`.
The double coset `U_G x U_H` defines a linear map from the modular symbols for
`\Gamma_H` to the modular symbols for `\Gamma_G`, namely

.. MATH::

    v \mapsto \sum_g g v,

where `g` runs through representatives of the right cosets `\Gamma_G g` of the
rational matrices of positive determinant in `U_G x U_H`. Because it is defined
adelically, this map commutes with the Hecke operators `T_n` for `n` prime to the
levels and to `m`.

Many operators are of this form:

- the Hecke operator `T_p` for a prime number `p` that does not divide the
  level, with `G = H` and `\alpha = \begin{pmatrix} 1 & 0 \\ 0 & p \end{pmatrix}`,

- the operator with the same `\alpha` for a prime number `p` that divides the
  level; this is the usual operator `U_p` if `\Gamma_G` is `\Gamma_0(N)` or
  `\Gamma_1(N)`,

- the Atkin-Lehner operators of `\Gamma_0(N)`, with
  `\alpha = \begin{pmatrix} 0 & -1 \\ d & 0 \end{pmatrix}`,

- the maps that come from the map of modular curves `X_H \to X_G` if `H` is a
  subgroup of `G`, with `\alpha = 1`,

- the automorphisms that come from the normaliser of `G` in `\GL_2(\ZZ/N\ZZ)`,
  with `m = N`.

.. WARNING::

    For a prime number `p` that divides the level, it is in general not
    possible to replace the double coset `U_G x U_G` by the double coset
    `\Gamma_G \alpha \Gamma_G`, which can be smaller. The latter defines an
    operator too, but it does not always commute with the operators `T_n`.

ALGORITHM:

Suppose that `m = D > 0`. A right coset in `U_G \backslash
\GL_2(\mathbf{A}_f)` that consists of integral matrices whose determinant is `D`
times a unit is of the form `U_G k h`, where `h` is an upper triangular integral
matrix of determinant `D` in Hermite form, and `k` is in `\GL_2(\hat\ZZ)`. The matrix `h` and the coset `U_G k` are
uniquely determined. The cosets in `U_G x U_H` are the orbit of `U_G x` under
right multiplication by `U_H`, which acts through a finite quotient. So we can
find them by walking with a finite set of generators. The coset `U_G k h`
contains rational matrices if and only if `U_G k` contains a matrix in
`\SL_2(\ZZ)`.

EXAMPLES:

The operator `U_5` on `\Gamma_0(15)`::

    sage: from modsym_gl2.all import *
    sage: M = ModularSymbols(GammaG(Gamma0(15)), 2)
    sage: U = M.double_coset_operator([1, 0, 0, 5])
    sage: U.matrix().charpoly().factor()
    (x - 5) * (x - 1)^4
    sage: ModularSymbols(15, 2).hecke_polynomial(5).factor()
    (x - 5) * (x - 1)^4
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from math import gcd

import numpy as np

from sage.arith.misc import crt
from sage.modular.local_comp.liftings import lift_matrix_to_sl2z
from sage.modular.modsym.apply import apply_to_monomial
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from .gl2zn import entries_2x2, gl2_inv, gl2_mul


def hermite_form(m):
    r"""
    Return the Hermite form of an integral matrix of positive determinant.

    INPUT:

    - ``m`` -- 4-tuple of integers

    OUTPUT:

    - a 4-tuple of integers, a matrix `\gamma` in `\SL_2(\ZZ)`

    - a triple of integers `(a, b, d)`, such that `a` and `d` are positive and
      `0 \le b < d`

    such that `m = \gamma \begin{pmatrix} a & b \\ 0 & d \end{pmatrix}`

    EXAMPLES::

        sage: from modsym_gl2.double_coset import hermite_form
        sage: hermite_form((4, 7, 6, 13))
        ((2, 1, 3, 2), (2, 1, 5))
        sage: hermite_form((0, -1, 5, 0))
        ((0, -1, 1, 0), (5, 0, 1))

    TESTS::

        sage: for m in cartesian_product([range(-3, 4)]*4):
        ....:     if m[0]*m[3] - m[1]*m[2] > 0:
        ....:         gamma, (a, b, d) = hermite_form(m)
        ....:         assert matrix(2, gamma).det() == 1 and a > 0 and 0 <= b < d
        ....:         assert matrix(2, gamma) * matrix(2, [a, b, 0, d]) == matrix(2, m)
    """
    a, b, c, d = (int(x) for x in m)
    g, s, t = (int(x) for x in ZZ(a).xgcd(c))
    # multiply m from the left by the matrix (s, t; -c/g, a/g)
    x, z = a // g, c // g
    f = x*d - z*b
    q, r = divmod(s*b + t*d, f)
    return (x, q*x - t, z, q*z + s), (g, r, f)


def double_coset_representatives(G, H, alpha, support=None):
    r"""
    Return representatives of the right cosets of `\Gamma_G` in the set of
    rational matrices of positive determinant in the double coset `U_G x U_H`.

    See :mod:`modsym_gl2.double_coset`.

    INPUT:

    - ``G``, ``H`` -- two groups, see :func:`~modsym_gl2.group.GammaG`

    - ``alpha`` -- integral matrix

    - ``support`` -- positive integer (default: the determinant of ``alpha``);
      `x` is equal to ``alpha`` at the prime numbers that divide this integer

    OUTPUT: a dictionary; its keys are triples `(a, b, d)`, and its values are
    sorted lists of integers; the number `j` in the list stands for the coset
    of the matrix `\gamma \begin{pmatrix} a & b \\ 0 & d \end{pmatrix}`, where
    `\gamma` is in the coset number `j` of `\Gamma_G`

    EXAMPLES:

    The Hecke operator `T_3` for the group `\Gamma_0(7)`::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.double_coset import double_coset_representatives
        sage: G = GammaG(Gamma0(7))
        sage: double_coset_representatives(G, G, [1, 0, 0, 3])
        {(1, 0, 3): [0], (1, 1, 3): [0], (1, 2, 3): [0], (3, 0, 1): [0]}

    For a prime number that divides the level, the number of cosets depends on
    the group::

        sage: double_coset_representatives(G, G, [1, 0, 0, 7])
        {(1, 0, 7): [0],
         (1, 1, 7): [0],
         (1, 2, 7): [0],
         (1, 3, 7): [0],
         (1, 4, 7): [0],
         (1, 5, 7): [0],
         (1, 6, 7): [0]}
        sage: G = Gamma_ns_plus(7)
        sage: sum(len(x) for x in double_coset_representatives(G, G, [1, 0, 0, 7]).values())
        56

    The inclusion of `\Gamma_0(6)` in `\Gamma_0(2)`::

        sage: G, H = GammaG(Gamma0(2)), GammaG(Gamma0(6))
        sage: double_coset_representatives(G, H, [1, 0, 0, 1])
        {(1, 0, 1): [0]}
        sage: double_coset_representatives(H, G, [1, 0, 0, 1])
        {(1, 0, 1): [0, 7, 8, 9]}

    The normaliser of a non-split Cartan subgroup::

        sage: G = Gamma_ns(5)
        sage: w = Gamma_ns_plus(5).gl2_gens()[-1]
        sage: G.gl2_contains(w)
        False
        sage: double_coset_representatives(G, G, w, support=5)
        {(1, 0, 1): [19]}

    TESTS::

        sage: double_coset_representatives(G, H, [1, 1, 1, 1])
        Traceback (most recent call last):
        ...
        ValueError: the matrix [1, 1, 1, 1] is not invertible
        sage: double_coset_representatives(G, H, [0, 1, 1, 0])
        Traceback (most recent call last):
        ...
        ValueError: the determinant of [0, 1, 1, 0] is not positive
    """
    entries = entries_2x2(alpha)
    alpha = tuple(int(ZZ(x)) for x in entries)
    D = alpha[0]*alpha[3] - alpha[1]*alpha[2]
    if D == 0:
        raise ValueError(f"the matrix {entries} is not invertible")
    if support is None:
        if D < 0:
            raise ValueError(f"the determinant of {entries} is not positive")
        support = D
    N = int(G.level())
    # A coset U_G*k*h is represented by the pair (k, h), where k is a matrix
    # modulo N. First find the coset of x.
    N1, D1 = _coprime_part(N, support), _coprime_part(D, support)
    N2, D = N // N1, abs(D) // D1
    h = _hermite_form_at(alpha, D)
    a, b, d = h
    # alpha = k*h at the primes that divide the support, and 1 = k*h at the
    # other primes
    p, q, r, s = alpha
    k = tuple(y // D for y in (p*d, q*a - p*b, r*d, s*a - r*b))
    if N1 > 1:
        k = tuple(int(crt(y, z, N2, N1)) % N for y, z in zip(k, gl2_inv((a, b, 0, d), N1)))
    else:
        k = tuple(y % N for y in k)
    # Generators of U_H modulo L, in the form gamma*diag(1, e) with gamma in
    # SL2(Z). The group of matrices congruent to 1 modulo L acts trivially.
    from .group import _lift_generators
    L = ZZ(H.level()).lcm(N * D)
    gens = []
    for u in _lift_generators(H._gens, H.level(), L):
        e = (u[0]*u[3] - u[1]*u[2]) % L
        f = pow(int(e), -1, int(L))
        gens.append((lift_matrix_to_sl2z([u[0], u[1]*f, u[2], u[3]*f], L), int(e)))

    steps = {}

    def step(h, i):
        # write h*u = k1*h1, where u is the generator number i
        if (h, i) not in steps:
            a, b, d = h
            (p, q, r, s), e = gens[i]
            gamma, (a, b, d) = hermite_form((a*p + b*r, a*q + b*s, d*r, d*s))
            # multiply by diag(1, e)
            t, b = divmod(b * e, d)
            steps[h, i] = gl2_mul(gamma, (1, t, 0, e), N), (a, b, d)
        return steps[h, i]

    seen = {(G._gl2_coset(k), h)}
    todo = [(k, h)]
    for k, h in todo:            # the list grows during the loop
        for i in range(len(gens)):
            k1, h1 = step(h, i)
            k2 = gl2_mul(k, k1, N)
            key = (G._gl2_coset(k2), h1)
            if key not in seen:
                seen.add(key)
                todo.append((k2, h1))
    # find the cosets that contain rational matrices
    result = {}
    for (r, j), h in sorted(seen, key=lambda x: (x[1], x[0])):
        if r == 1 % N:
            result.setdefault(h, []).append(j)
    return result


def _coprime_part(n, m):
    r"""
    Return the largest positive divisor of ``n`` that is prime to ``m``.

    EXAMPLES::

        sage: from modsym_gl2.double_coset import _coprime_part
        sage: _coprime_part(60, 2), _coprime_part(-60, 15), _coprime_part(60, 1)
        (15, 4, 60)
    """
    n, m = abs(int(n)), abs(int(m))
    while (g := gcd(n, m)) > 1:
        n //= g
    return n


def _hermite_form_at(m, D):
    r"""
    Return the Hermite form of an integral matrix at some prime numbers.

    INPUT:

    - ``m`` -- 4-tuple of integers; its determinant must be `\pm D D'`, where
      `D'` is prime to ``D``

    - ``D`` -- positive integer

    OUTPUT: a triple of integers `(a, b, d)` as in :func:`hermite_form`, such
    that `a d = D` and such that `m \begin{pmatrix} a & b \\ 0 & d
    \end{pmatrix}^{-1}` is an integral matrix

    EXAMPLES::

        sage: from modsym_gl2.double_coset import _hermite_form_at
        sage: _hermite_form_at((4, 7, 6, 13), 10)
        (2, 1, 5)
        sage: _hermite_form_at((4, 7, 6, 13), 5)
        (1, 3, 5)
        sage: _hermite_form_at((4, 7, 6, 13), 2)
        (2, 0, 1)
        sage: _hermite_form_at((4, 7, 6, 13), 1)
        (1, 0, 1)

    TESTS::

        sage: for m in cartesian_product([range(-3, 4)]*4):
        ....:     det = m[0]*m[3] - m[1]*m[2]
        ....:     for D in divisors(abs(det)) if det else []:
        ....:         if gcd(D, det // D) == 1:
        ....:             a, b, d = _hermite_form_at(m, D)
        ....:             assert a*d == D and a > 0 and 0 <= b < d
        ....:             h = matrix(2, [a, b, 0, d])
        ....:             assert (matrix(2, m) * h^-1) in MatrixSpace(ZZ, 2)
    """
    p, q, r, s = m
    if p*s - q*r < 0:
        # multiply by diag(-1, 1) from the left
        p, q = -p, -q
    _, (a, b, d) = hermite_form((p, q, r, s))
    a1 = _coprime_part(a, D)
    a, d = a // a1, D // (a // a1)
    # multiply the first row by the inverse of a1
    return a, b * pow(a1, -1, d) % d, d


def _path(h):
    r"""
    Write the path from `b/d` to infinity as a sum of images of the path from
    `0` to infinity.

    INPUT:

    - ``h`` -- triple of integers `(a, b, d)`

    OUTPUT: a list of pairs `(c, \sigma)`, where `c` is `1` or `-1` and
    `\sigma` is in `\SL_2(\ZZ)`, such that `\{b/d, \infty\}` is the sum of the
    paths `c \sigma \{0, \infty\}`

    EXAMPLES::

        sage: from modsym_gl2.double_coset import _path
        sage: _path((1, 0, 5))
        [(1, (1, 0, 0, 1))]
        sage: _path((1, 2, 5))
        [(-1, (0, 1, -1, 0)), (-1, (1, 0, 2, 1)), (-1, (-2, 1, -5, 2))]

    TESTS::

        sage: for d in [1..20]:
        ....:     for b in range(d):
        ....:         ends = {}
        ....:         for c, (p, q, r, s) in _path((1, b, d)):
        ....:             assert p*s - q*r == 1
        ....:             ends[Cusp(p, r)] = ends.get(Cusp(p, r), 0) + c
        ....:             ends[Cusp(q, s)] = ends.get(Cusp(q, s), 0) - c
        ....:         assert {x: c for x, c in ends.items() if c} == {Cusp(oo): 1, Cusp(b/d): -1}
    """
    _, b, d = h
    if b == 0:
        return [(1, (1, 0, 0, 1))]
    cf = QQ((b, d)).continued_fraction()
    result = []
    p1, q1, sign = 1, 0, -1
    for j in range(len(cf)):
        p, q = int(cf.p(j)), int(cf.q(j))
        result.append((-1, (sign*p, p1, sign*q, q1)))
        p1, q1, sign = p, q, -sign
    return result


def double_coset_matrix(M1, M2, representatives):
    r"""
    Return the matrix of the map of modular symbols that is given by a double
    coset.

    INPUT:

    - ``M1``, ``M2`` -- spaces of modular symbols for groups `\Gamma_H` and
      `\Gamma_G`

    - ``representatives`` -- the output of :func:`double_coset_representatives`
      for the groups ``G`` and ``H``

    OUTPUT: a matrix; its rows are the images of the elements of the basis of
    ``M1``

    ALGORITHM:

    Let `[P, \gamma] = \gamma P \{0, \infty\}` be a Manin symbol, and let
    `\gamma_j h` be one of the representatives, where `\gamma_j` is in
    `\SL_2(\ZZ)` and `h` is upper triangular. Write `h \gamma = \gamma' h'` in
    the same way, and write `h' \{0, \infty\}` as a sum of paths `\sigma \{0,
    \infty\}` with `\sigma` in `\SL_2(\ZZ)`. Then

    .. MATH::

        \gamma_j h \gamma P \{0, \infty\}
        = \sum_\sigma \gamma_j \gamma' \sigma P_\sigma \{0, \infty\}
        = \sum_\sigma [P_\sigma, \gamma_j \gamma' \sigma]

    where `P_\sigma` is the polynomial `P` composed with the matrix
    `\det(h') h'^{-1} \sigma`.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: from modsym_gl2.double_coset import double_coset_matrix, double_coset_representatives
        sage: G = Gamma_ns_plus(7)
        sage: M = ModularSymbols(G, 4)
        sage: R = double_coset_representatives(G, G, [1, 0, 0, 5])
        sage: double_coset_matrix(M, M, R) == M.hecke_matrix(5)
        True
    """
    k = M1.weight()
    n1 = int(M1.group().index())
    lifts = M1.group()._coset_lifts()
    table = M2.group()._table
    n2 = len(table)
    target, sign = M2._two_term_relations()
    reps = table.representatives()
    reps = {h: reps[:, j] for h, j in representatives.items()}
    R = M2.manin_gens_to_basis()
    entries = {}
    for row, m in enumerate(M1.manin_basis()):
        i, j = divmod(m, n1)
        e, f, g, h = lifts[j]
        w = np.zeros(len(target), dtype=object)
        for (a, b, d), (A, B, C, D) in reps.items():
            gamma, h1 = hermite_form((a*e + b*g, a*f + b*h, d*g, d*h))
            a1, b1, d1 = h1
            for c, (p, q, r, s) in _path(h1):
                x, y, z, t = gl2_mul(gamma, (p, q, r, s), table.modulus())
                cosets = table.index(A*x + B*z, A*y + B*t, C*x + D*z, C*y + D*t)
                # compose with the matrix (d1, -b1; 0, a1)*sigma
                P = apply_to_monomial(i, k - 2, d1*p - b1*r, d1*q - b1*s, a1*r, a1*s)
                for l, u in enumerate(P):
                    if u:
                        symbols = l*n2 + cosets
                        np.add.at(w, target[symbols], sign[symbols] * (c * u))
        for column in np.flatnonzero(w).tolist():
            entries[row, column] = int(w[column])
    W = R.new_matrix(nrows=M1.rank(), ncols=R.nrows(), entries=entries)
    return (W * R).dense_matrix()
