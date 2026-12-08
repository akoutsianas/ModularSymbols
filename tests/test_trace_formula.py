"""
Compare the traces of the Hecke operators T_p with the trace formula.

This is independent of modular symbols. Let G be a subgroup of GL2(Z/N) with
surjective determinant, and p a prime number that does not divide N. The
elliptic curves over F_p with trace of Frobenius a, whose ring of endomorphisms
over F_p is the quadratic order O, are counted by the class number h(O). The
Frobenius endomorphism acts on their N-torsion, which is isomorphic to O/N, in
a way that only depends on a and O. This gives the number of points on the
modular curve X_G over F_p, and the trace of T_p on cusp forms of weight 2:

    trace(T_p) = p + 1 - #X_G(F_p).

In weight k, every elliptic curve has to be counted with a polynomial in a.
"""

import random

import numpy as np
import pytest
from sage.all import GL, Gamma, Gamma0, Gamma1, Integer, Zmod, pari, prime_range

from modsym_gl2.all import (GammaG, Gamma_ns, Gamma_ns_plus, Gamma_S4, Gamma_sp, Gamma_sp_plus,
                            ModularSymbols)


def fixed_cosets(G, A, p):
    """
    Return the number of right cosets G*g in GL2(Z/N), such that G*g*A = G*g.

    The determinant of A is p. Since the determinant of G is surjective, all
    cosets have a representative in SL2.
    """
    M = G._table.modulus()
    N = int(G.level())
    # The table only describes the elements of determinant 1. The matrix
    # g*A*g^-1 is in G if and only if delta^-1*g*A*g^-1 has determinant 1 and
    # is in G, where delta is an element of G of determinant p.
    a, b, c, d = G._section[p % N]
    e = pow(p, -1, N)
    inverse = [e*d, -e*b, -e*c, e*a]
    g = G._table.representatives()

    def mul(x, y):
        return [(x[0]*y[0] + x[1]*y[2]) % N, (x[0]*y[1] + x[1]*y[3]) % N,
                (x[2]*y[0] + x[3]*y[2]) % N, (x[2]*y[1] + x[3]*y[3]) % N]

    # lift the representatives to SL2(Z/N)
    if M != N:
        g = np.array(G._coset_lifts()).T
    g_inverse = [g[3], -g[1], -g[2], g[0]]
    x = mul(mul(inverse, mul(g, [int(t) % N for t in A])), g_inverse)
    return int(np.count_nonzero(G._table.index(*x) == 0))


def rational_cusps(G, p, sign):
    """
    Return the number of double cosets G*g*U in GL2(Z/N), where U is generated
    by (1, 1; 0, 1), that are fixed under right multiplication with sign*(p, 0;
    0, 1).
    """
    N = int(G.level())
    e = pow(p, -1, N)
    count = 0
    C = G._table
    a, b, c, d = G._section[p % N]
    inverse = [e*d, -e*b, -e*c, e*a]
    # The double coset of g in SL2 is determined by the orbit of its first
    # column v under the elements of G of determinant 1. Multiplication with
    # (p, 0; 0, 1) gives the coset of delta^-1*g*(p, 0; 0, 1), with first
    # column p*delta^-1*v.
    for o in range(C.number_of_orbits()):
        x, y = C.orbit_representative(o)
        x, y = (sign*p*(inverse[0]*x + inverse[1]*y), sign*p*(inverse[2]*x + inverse[3]*y))
        count += C.orbit(x, y) == o
    return count


def trace(G, p, k):
    """
    Return the trace of T_p on the cusp forms of weight k on Gamma_G.
    """
    total = 0
    for a in range(-2*p, 2*p + 1):
        disc = a*a - 4*p
        if disc >= 0:
            continue
        # the factor for weight k: (x^(k-1) - y^(k-1))/(x - y), where x + y = a and x*y = p
        P = [0, 1]
        while len(P) < k:
            P.append(a*P[-1] - p*P[-2])
        # the quadratic orders that contain Z[x]
        for b in range(1, 2*p):
            if disc % (b*b) == 0 and (disc // (b*b)) % 4 in (0, 1):
                D = disc // (b*b)
                delta = D % 2
                A = [(a + b*delta)//2, b, b*(D - delta)//4, (a - b*delta)//2]
                assert A[0]*A[3] - A[1]*A[2] == p and A[0] + A[3] == a
                units = {-3: 6, -4: 4}.get(D, 2)
                h = Integer(pari(D).qfbclassno())
                total -= h * P[k - 1] * fixed_cosets(G, A, p) / units
    total -= Integer(rational_cusps(G, p, 1) + (-1)**k * rational_cusps(G, p, -1)) / 2
    if k == 2:
        total += p + 1
    return total


def check(G, weights=(2, 3, 4, 5), primes=None):
    N = G.level()
    for k in weights:
        S = ModularSymbols(G, k).cuspidal_submodule()
        T = ModularSymbols(G, k, sign=1).cuspidal_submodule()
        for p in primes or prime_range(20):
            if N % p:
                t = trace(G, p, k)
                assert T.hecke_matrix(p).trace() == t, (G, p, k)
                assert S.hecke_matrix(p).trace() == 2*t, (G, p, k)


GROUPS = ([Gamma_ns_plus(N) for N in (3, 4, 5, 7, 8, 9, 11, 13)]
          + [Gamma_ns(N) for N in (3, 4, 5, 7, 9)]
          + [Gamma_sp(N) for N in (3, 4, 5, 7)]
          + [Gamma_sp_plus(N) for N in (3, 5, 8, 11)]
          + [Gamma_S4(p) for p in (5, 11, 13)]
          + [GammaG(X) for X in (Gamma0(11), Gamma0(12), Gamma1(5), Gamma1(8), Gamma1(9), Gamma(4), Gamma(5))])


@pytest.mark.parametrize("G", GROUPS, ids=str)
def test_named_groups(G):
    check(G, (2, 3, 4) if G.index() < 60 else (2,))


def random_group(N, rng):
    """
    Return a random subgroup of GL2(Z/N) with surjective determinant.
    """
    R = GL(2, Zmod(N))
    units = [R([u, 0, 0, 1]) for u in Zmod(N).unit_gens()] if N > 2 else []
    while True:
        # elements that generate all determinants
        gens = []
        for u in units:
            h = R.random_element()
            gens.append(h * u * ~h)
        # some elements of small order
        for _ in range(rng.choice([0, 1, 1, 2])):
            g = R.random_element()
            n = g.order()
            gens.append(g**rng.choice(Integer(n).divisors()[:-1] or [1]))
        if rng.random() < 0.5:
            gens.append(R([-1, 0, 0, -1]))
        G = GammaG(N, [list(x.list()) for x in gens])
        if G.level() == N and G.has_surjective_determinant() and 10 <= G.index() <= 400:
            return G


@pytest.mark.parametrize("seed", range(60))
def test_random_groups(seed):
    from sage.all import set_random_seed
    set_random_seed(seed)
    rng = random.Random(seed)
    N = rng.choice([4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 18, 20])
    check(random_group(N, rng), (2, 3, 4), prime_range(14))
