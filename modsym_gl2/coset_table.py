r"""
Right cosets of a subgroup of `\SL_2(\ZZ/N\ZZ)`

The class :class:`CosetTable` numbers the right cosets `Hg` of a subgroup `H`
of `\SL_2(\ZZ/N\ZZ)`, and finds the number of the coset of a given matrix in
constant time. For `H` the image of a congruence subgroup this plays the role
that the list of elements of `\mathbf{P}^1(\ZZ/N\ZZ)` plays for `\Gamma_0(N)`.

ALGORITHM:

Let `T = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}`, and write a matrix as
`g = [v \mid w]`, where `v` and `w` are its columns. The group `H` acts from
the left on the first columns, that is, on the primitive vectors of
`(\ZZ/N\ZZ)^2`. In each orbit `o` we choose a vector, and a matrix `B_o` whose
first column is this vector.

For each primitive vector `v` in the orbit `o` we store a vector `w_v` such
that `[v \mid w_v]` is in `H B_o`. If `g = [v \mid w]` is any matrix with first
column `v`, then `w = w_v + t v` for exactly one `t` in `\ZZ/N\ZZ`, because
both matrices have determinant `1`. It follows that

.. MATH::

    H g = H [v \mid w_v] T^t = H B_o T^t.

Here `t` only matters modulo the length `m_o` of the orbit of `H B_o` under
right multiplication by `T`. So the cosets correspond to the pairs
`(o, t \bmod m_o)`, and to find the coset of a matrix we look up `o` and `w_v`
and compute `t`. This works for numpy arrays of matrices too.

The orbits have a geometric meaning: up to sign, they are the cusps of the
group, and `m_o` is (up to a factor of `2` at irregular cusps) the width of the
cusp.

EXAMPLES:

The cosets of `\Gamma_0(11)`::

    sage: from modsym_gl2.coset_table import CosetTable
    sage: C = CosetTable(11, [(1, 1, 0, 1), (2, 0, 0, 6)])
    sage: C
    Table of the 12 right cosets of a subgroup of SL(2,Z/11)
    sage: C.index(1, 5, 0, 1)
    0
    sage: C.index(0, 10, 1, 0)
    1
    sage: C.widths()
    [1, 11]
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from math import gcd

import numpy as np

from sage.rings.integer_ring import ZZ
from sage.structure.sage_object import SageObject

from .gl2zn import gl2_one


class CosetTable(SageObject):
    r"""
    The right cosets `H \backslash \SL_2(\ZZ/N\ZZ)` of a subgroup `H`.

    The cosets are numbered from `0`, and the coset of the identity is number
    `0`. See :mod:`modsym_gl2.coset_table` for the algorithm.

    INPUT:

    - ``N`` -- positive integer

    - ``gens`` -- list of generators of `H`, as 4-tuples of integers; their
      determinants must be `1` modulo `N`

    EXAMPLES:

    For the trivial group the cosets are the elements of `\SL_2(\ZZ/N\ZZ)`::

        sage: from modsym_gl2.coset_table import CosetTable
        sage: C = CosetTable(4, [])
        sage: len(C) == SL(2, Zmod(4)).order()
        True

    TESTS:

    The number of a coset is an invariant of the coset, and it distinguishes
    the cosets::

        sage: H = [(1, 2, 0, 1), (5, 0, 0, 5), (1, 0, 4, 1)]
        sage: C = CosetTable(8, H)
        sage: reps = [C.representative(j) for j in range(len(C))]
        sage: [C.index(*g) for g in reps] == list(range(len(C)))
        True
        sage: R = Zmod(8)
        sage: all(C.index(*(matrix(R, 2, h)*matrix(R, 2, g)).lift().list()) == j
        ....:     for j, g in enumerate(reps) for h in H)
        True
        sage: len(C) == SL(2, R).order() // MatrixGroup([matrix(R, 2, h) for h in H]).order()
        True

    The level can be one::

        sage: len(CosetTable(1, []))
        1
    """

    def __init__(self, N, gens):
        r"""
        TESTS::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(5, [(1, 1, 0, 1), (2, 0, 0, 3)])
            sage: loads(dumps(C)) == C
            True
            sage: CosetTable(5, [(1, 0, 0, 2)])
            Traceback (most recent call last):
            ...
            ValueError: the determinant of (1, 0, 0, 2) is not 1 modulo 5
        """
        self._N = N = int(N)
        one = gl2_one(N)
        # remove repetitions and the identity, but keep the order
        gens = list(dict.fromkeys(tuple(int(x) % N for x in g) for g in gens))
        for a, b, c, d in gens:
            if (a*d - b*c - 1) % N:
                raise ValueError(f"the determinant of {(a, b, c, d)} is not 1 modulo {N}")
        gens = [g for g in gens if g != one]
        # Often a few of the generators are enough: start with two of them,
        # and add others as long as the group is too small.
        used = gens[:2]
        self._build(used)
        if gens:
            columns = np.array(gens, dtype=np.int64).T
            while len(missing := np.flatnonzero(self.index(*columns))):
                used.append(gens[missing[0]])
                self._build(used)
        self._gens = tuple(used)

    def _build(self, gens):
        r"""
        Compute the table for the group generated by ``gens``.

        The orbits of the first columns and the vectors `w_v` are found by
        walking from one vector to the others with the generators. When a
        generator leads from `v` to a vector `v'` that was found before, the
        two candidates for `w_{v'}` differ by a multiple `t v'` of `v'`, and
        `m_o` is the greatest common divisor of `N` and these numbers `t`.

        TESTS::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(5, [(1, 1, 0, 1), (2, 0, 0, 3)])
            sage: C._build([(1, 1, 0, 1)]); len(C)
            24
        """
        N = self._N
        size = N * N
        orbit = [-1] * size             # the vector v = (x, y) has key x*N + y
        P = [0] * size                  # w_v = (P[key], Q[key])
        Q = [0] * size
        widths = []
        base = []
        # start with v = (1, 0), so that the identity is in the coset number 0
        for start in (N % size, *range(size)):
            if orbit[start] >= 0:
                continue
            x, y = divmod(start, N)
            if gcd(x, y, N) != 1:
                continue
            g, s, t = ZZ(x).xgcd(y)
            e = pow(int(g), -1, N)
            p, q = int(-t*e) % N, int(s*e) % N    # so x*q - y*p = 1 mod N
            o = len(widths)
            orbit[start] = o
            P[start], Q[start] = p, q
            base.append((x, p, y, q))
            m = N
            todo = [(x, y)]
            while todo:
                x, y = todo.pop()
                key = x*N + y
                p, q = P[key], Q[key]
                for a, b, c, d in gens:
                    x1, y1 = (a*x + b*y) % N, (c*x + d*y) % N
                    p1, q1 = (a*p + b*q) % N, (c*p + d*q) % N
                    key1 = x1*N + y1
                    if orbit[key1] < 0:
                        orbit[key1] = o
                        P[key1], Q[key1] = p1, q1
                        todo.append((x1, y1))
                    else:
                        m = gcd(m, Q[key1]*p1 - P[key1]*q1)
            widths.append(m)
        self._orbit = np.array(orbit, dtype=np.int64)
        self._P = np.array(P, dtype=np.int64)
        self._Q = np.array(Q, dtype=np.int64)
        self._base = base
        self._widths = np.array(widths, dtype=np.int64)
        self._offsets = np.concatenate(([0], np.cumsum(self._widths)))
        self._len = int(self._offsets[-1])

    def _repr_(self):
        r"""
        TESTS::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(2, [])  # indirect doctest
            Table of the 6 right cosets of a subgroup of SL(2,Z/2)
        """
        return f"Table of the {len(self)} right cosets of a subgroup of SL(2,Z/{self._N})"

    def __eq__(self, other):
        r"""
        Two tables are equal if they number the same cosets in the same way.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(5, [(1, 1, 0, 1)]) == CosetTable(5, [(1, 2, 0, 1)])
            True
            sage: CosetTable(5, [(1, 1, 0, 1)]) == CosetTable(5, [(1, 0, 1, 1)])
            False
        """
        return (isinstance(other, CosetTable)
                and self._N == other._N
                and len(self) == len(other)
                and np.array_equal(self.representatives(), other.representatives())
                and all(other.index(*g) == 0 for g in self._gens))

    def __ne__(self, other):
        r"""
        TESTS::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(5, [(1, 1, 0, 1)]) != CosetTable(5, [(1, 2, 0, 1)])
            False
        """
        return not self == other

    def __hash__(self):
        r"""
        TESTS::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: hash(CosetTable(5, [(1, 1, 0, 1)])) == hash(CosetTable(5, [(1, 2, 0, 1)]))
            True
            sage: hash(CosetTable(5, [(1, 1, 0, 1)])) == hash(CosetTable(5, [(1, 0, 1, 1)]))
            False
        """
        return hash((self._N, self._orbit.tobytes(), self._widths.tobytes()))

    def __len__(self):
        r"""
        Return the number of cosets.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: len(CosetTable(5, [(1, 1, 0, 1)]))
            24
        """
        return self._len

    def modulus(self):
        r"""
        Return the integer `N`.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(5, [(1, 1, 0, 1)]).modulus()
            5
        """
        return self._N

    def generators(self):
        r"""
        Return generators of the group `H`.

        EXAMPLES:

        Generators that were not needed are left out::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(5, [(1, 1, 0, 1), (2, 0, 0, 3), (4, 0, 0, 4)])
            sage: C.generators()
            ((1, 1, 0, 1), (2, 0, 0, 3))
        """
        return self._gens

    def index(self, a, b, c, d):
        r"""
        Return the number of the coset of the matrix ``[a b; c d]``.

        INPUT:

        - ``a``, ``b``, ``c``, ``d`` -- integers, or numpy arrays of integers
          of the same shape; the determinant ``a*d - b*c`` must be `1` modulo
          `N`, and this is not checked

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(7, [(1, 1, 0, 1)])
            sage: C.index(2, 1, 1, 1)
            2

        The matrix can have entries outside of the range `0, \ldots, N-1`::

            sage: C.index(-5, 8, 8, -13)
            2

        Several matrices at once::

            sage: import numpy as np
            sage: a = np.array([1, 2]); b = np.array([0, 1])
            sage: c = np.array([0, 1]); d = np.array([1, 1])
            sage: C.index(a, b, c, d)
            array([0, 2])
        """
        N = self._N
        if isinstance(a, np.ndarray):
            key = (a % N)*N + c % N
            o = self._orbit[key]
            t = (self._Q[key]*(b % N) - self._P[key]*(d % N)) % self._widths[o]
            return self._offsets[o] + t
        a, b, c, d = int(a), int(b), int(c), int(d)
        key = (a % N)*N + c % N
        o = self._orbit[key]
        t = (self._Q[key]*(b % N) - self._P[key]*(d % N)) % self._widths[o]
        return int(self._offsets[o] + t)

    def representative(self, j):
        r"""
        Return a matrix in the coset number ``j``, as a 4-tuple.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(7, [(1, 1, 0, 1)])
            sage: C.representative(8)
            (0, 3, 2, 0)
            sage: C.index(0, 3, 2, 0)
            8
        """
        return tuple(int(x) for x in self.representatives()[:, j])

    def representatives(self):
        r"""
        Return four numpy arrays with the entries of representatives of all
        cosets.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: a, b, c, d = CosetTable(3, [(1, 1, 0, 1)]).representatives()
            sage: ((a*d - b*c) % 3).tolist()
            [1, 1, 1, 1, 1, 1, 1, 1]
        """
        try:
            return self._reps
        except AttributeError:
            pass
        # the matrices B_o*T^t, for t < m_o
        N = self._N
        orbits = self.orbit_of_coset(np.arange(self._len))
        x, p, y, q = np.array(self._base, dtype=np.int64)[orbits].T
        t = np.arange(self._len) - self._offsets[orbits]
        self._reps = np.array([x, (p + t*x) % N, y, (q + t*y) % N])
        return self._reps

    def elements(self):
        r"""
        Return four numpy arrays with the entries of all elements of `H`.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(3, [(1, 1, 0, 1)]).elements()
            (array([1, 1, 1]), array([0, 1, 2]), array([0, 0, 0]), array([1, 1, 1]))

        TESTS::

            sage: for N, gens in [(8, [(1, 2, 4, 1), (3, 0, 0, 3)]), (7, [(0, -1, 1, 0), (2, 0, 0, 4)]),
            ....:                 (6, [(1, 1, 0, 1), (5, 0, 0, 5)]), (5, []), (1, [])]:
            ....:     C = CosetTable(N, gens)
            ....:     H = {tuple(x) for x in zip(*(y.tolist() for y in C.elements()))}
            ....:     assert len(H) == len(C.elements()[0]) and len(H) * len(C) == max(1, SL(2, Zmod(N)).order() if N > 1 else 1)
            ....:     assert all(C.index(*x) == 0 for x in H)
        """
        # the matrices [v | w_v + t*v], where v is in the orbit of (1, 0), and t
        # is a multiple of the number m_o
        N = self._N
        keys = np.flatnonzero(self._orbit == 0)
        t = np.arange(0, N, self._widths[0])
        x, y = (np.repeat(u, len(t)) for u in np.divmod(keys, N))
        p, q = (np.repeat(u[keys], len(t)) for u in (self._P, self._Q))
        t = np.tile(t, len(keys))
        return x, (p + t*x) % N, y, (q + t*y) % N

    def right_action(self, M):
        r"""
        Return the permutation of the cosets given by right multiplication by
        the matrix ``M``.

        INPUT:

        - ``M`` -- 4-tuple of integers of determinant `1` modulo `N`

        OUTPUT: a numpy array, whose entry number `j` is the number of the
        coset `H g M`, where `Hg` is the coset number `j`

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(2, [(1, 1, 0, 1)])
            sage: C.right_action((1, 1, 0, 1))
            array([0, 2, 1])
            sage: C.right_action((0, -1, 1, 0))
            array([1, 0, 2])
        """
        a, b, c, d = self.representatives()
        e, f, g, h = (int(x) % self._N for x in M)
        return self.index(a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h)

    def number_of_orbits(self):
        r"""
        Return the number of orbits of `H` on the primitive vectors.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(7, [(1, 1, 0, 1)]).number_of_orbits()
            12
        """
        return len(self._widths)

    def orbit(self, x, y):
        r"""
        Return the number of the orbit of the primitive vector ``(x, y)``.

        INPUT:

        - ``x``, ``y`` -- integers, or numpy arrays of integers of the same
          shape

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(7, [(1, 1, 0, 1)])
            sage: C.orbit(1, 0), C.orbit(0, 1), C.orbit(5, 8)
            (0, 1, 1)

        There is an error if the vector is not primitive::

            sage: C.orbit(0, 7)
            Traceback (most recent call last):
            ...
            ValueError: the vector (0, 7) is not primitive modulo 7
        """
        N = self._N
        if isinstance(x, np.ndarray):
            return self._orbit[(x % N)*N + y % N]
        o = int(self._orbit[(int(x) % N)*N + int(y) % N])
        if o < 0:
            raise ValueError(f"the vector {(x, y)} is not primitive modulo {N}")
        return o

    def orbit_of_coset(self, j):
        r"""
        Return the number of the orbit of the first columns of the matrices in
        the coset number ``j``.

        INPUT:

        - ``j`` -- integer, or numpy array of integers

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(3, [(1, 1, 0, 1)])
            sage: [C.orbit_of_coset(j) for j in range(len(C))]
            [0, 1, 1, 1, 2, 2, 2, 3]
            sage: import numpy as np
            sage: C.orbit_of_coset(np.array([0, 3, 4]))
            array([0, 1, 2])
        """
        o = np.searchsorted(self._offsets, j, side='right') - 1
        return o if isinstance(j, np.ndarray) else int(o)

    def orbit_representative(self, o):
        r"""
        Return a primitive vector in the orbit number ``o``.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: C = CosetTable(3, [(1, 1, 0, 1)])
            sage: [C.orbit_representative(o) for o in range(C.number_of_orbits())]
            [(1, 0), (0, 1), (0, 2), (2, 0)]
        """
        x, _, y, _ = self._base[o]
        return (x, y)

    def widths(self):
        r"""
        Return the list of the numbers `m_o`, the lengths of the orbits of the
        cosets under right multiplication by
        `\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}`.

        EXAMPLES::

            sage: from modsym_gl2.coset_table import CosetTable
            sage: CosetTable(6, [(1, 1, 0, 1), (5, 0, 0, 5)]).widths()
            [1, 6, 3, 2]
        """
        return self._widths.tolist()
