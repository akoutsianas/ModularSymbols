r"""
Matrices over `\ZZ/N\ZZ` as 4-tuples

The functions in this file work with a matrix ``[a b; c d]`` over
`\ZZ/N\ZZ` written as the tuple ``(a, b, c, d)`` of Python integers between
`0` and `N-1`. The enumerations in this package multiply such matrices many
times, and for this Sage's own matrices are too slow.

EXAMPLES::

    sage: from modsym_gl2.gl2zn import gl2_tuple, gl2_mul, gl2_inv
    sage: x = gl2_tuple(matrix(2, [1, 2, 3, 5]), 7)
    sage: x
    (1, 2, 3, 5)
    sage: gl2_mul(x, gl2_inv(x, 7), 7)
    (1, 0, 0, 1)
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.rings.integer_ring import ZZ
from sage.structure.element import Matrix


def entries_2x2(x):
    r"""
    Return the list of the four entries of a 2 by 2 matrix.

    INPUT:

    - ``x`` -- a matrix, an element of a matrix group, a list of four
      numbers or a list of two rows

    EXAMPLES::

        sage: from modsym_gl2.gl2zn import entries_2x2
        sage: entries_2x2([1, 2, 3, 4])
        [1, 2, 3, 4]
        sage: entries_2x2([[1, 2], [3, 4]])
        [1, 2, 3, 4]
        sage: entries_2x2(matrix(2, [1, 2, 3, 4]))
        [1, 2, 3, 4]
        sage: entries_2x2(SL2Z([1, 1, 0, 1]))
        [1, 1, 0, 1]
        sage: entries_2x2(GL(2, 5)([1, 2, 3, 3]))
        [1, 2, 3, 3]
        sage: entries_2x2([1, 2, 3])
        Traceback (most recent call last):
        ...
        ValueError: [1, 2, 3] is not a 2 by 2 matrix
    """
    if isinstance(x, Matrix):
        if x.nrows() == 2 and x.ncols() == 2:
            return x.list()
    elif hasattr(x, 'matrix'):
        return entries_2x2(x.matrix())
    else:
        x = list(x)
        if len(x) == 2:
            x = [*x[0], *x[1]]
        if len(x) == 4:
            return x
    raise ValueError(f"{x} is not a 2 by 2 matrix")


def gl2_tuple(x, N):
    r"""
    Return the element ``x`` of `\GL_2(\ZZ/N\ZZ)` as a 4-tuple.

    INPUT:

    - ``x`` -- anything accepted by :func:`entries_2x2`

    - ``N`` -- positive integer

    EXAMPLES::

        sage: from modsym_gl2.gl2zn import gl2_tuple
        sage: gl2_tuple([1, 1, 0, -1], 11)
        (1, 1, 0, 10)
        sage: gl2_tuple([1, 1, 1, 1], 11)
        Traceback (most recent call last):
        ...
        ValueError: the matrix [1, 1, 1, 1] is not invertible modulo 11
    """
    entries = entries_2x2(x)
    a, b, c, d = (int(ZZ(e)) for e in entries)
    if ZZ(a * d - b * c).gcd(N) != 1:
        raise ValueError(f"the matrix {entries} is not invertible modulo {N}")
    N = int(N)
    return (a % N, b % N, c % N, d % N)


def gl2_mul(x, y, N):
    r"""
    Return the product of two matrices modulo ``N``.

    EXAMPLES::

        sage: from modsym_gl2.gl2zn import gl2_mul
        sage: gl2_mul((1, 2, 3, 4), (0, 1, 1, 0), 5)
        (2, 1, 4, 3)
    """
    a, b, c, d = x
    e, f, g, h = y
    return ((a*e + b*g) % N, (a*f + b*h) % N, (c*e + d*g) % N, (c*f + d*h) % N)


def gl2_det(x, N):
    r"""
    Return the determinant of a matrix modulo ``N``.

    EXAMPLES::

        sage: from modsym_gl2.gl2zn import gl2_det
        sage: gl2_det((1, 2, 3, 4), 5)
        3
    """
    return (x[0]*x[3] - x[1]*x[2]) % N


def gl2_inv(x, N):
    r"""
    Return the inverse of a matrix modulo ``N``.

    EXAMPLES::

        sage: from modsym_gl2.gl2zn import gl2_inv
        sage: gl2_inv((1, 2, 3, 4), 5)
        (3, 1, 4, 2)
        sage: gl2_inv((0, 0, 0, 0), 1)
        (0, 0, 0, 0)
    """
    a, b, c, d = x
    e = pow(a*d - b*c, -1, N)
    return (e*d % N, -e*b % N, -e*c % N, e*a % N)


def gl2_one(N):
    r"""
    Return the identity matrix modulo ``N``.

    EXAMPLES::

        sage: from modsym_gl2.gl2zn import gl2_one
        sage: gl2_one(5), gl2_one(1)
        ((1, 0, 0, 1), (0, 0, 0, 0))
    """
    return (1 % N, 0, 0, 1 % N)
