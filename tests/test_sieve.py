"""
Tests for the Mordell-Weil sieve.

The sieve must never exclude the reductions of known rational points, and the image of the base
point is zero, so it is always a candidate. The results must not depend on the base point. The
method of Chabauty and Coleman together with the sieve proves that the six known rational points
of X_sp^+(11) are all its rational points, and the sieve proves that X_D10(11) has no rational
points.
"""

import pytest
from sage.all import Gamma0
from test_mordell_weil import D10

from modsym_gl2.all import Gamma_sp_plus, GammaG
from modsym_gl2.sieve import MordellWeilSieve

SP_PLUS_11 = Gamma_sp_plus(11)

# the rational points of X_sp^+(11), see tests/test_differentials.py
SP_PLUS_11_POINTS = [[1, 0, 0], [1, -1, 0], [0, 0], [0, -1], [1, -1], [1, -3]]


@pytest.mark.parametrize("p", [3, 5, 7, 13])
def test_known_points(p):
    "The reductions of the rational points are not excluded."
    D = SP_PLUS_11.holomorphic_differentials()
    S = SP_PLUS_11._mordell_weil_sieve()
    reductions = {D.reduction(P, p) for P in SP_PLUS_11_POINTS}
    for P in reductions:
        _, candidates = S.candidates({p: [P]})
        assert candidates
    assert not reductions & set(S.excluded_points(p, D._points_mod_p(p)))


def test_base_points():
    "The image of the base point is zero, and the excluded points do not depend on the base point."
    D = SP_PLUS_11.holomorphic_differentials()
    points = [P for P in D._points_mod_p(7) if P not in {D.reduction(Q, 7) for Q in SP_PLUS_11_POINTS}]
    excluded = []
    for base in ([1, 0, 0], [1, -3]):
        S = MordellWeilSieve(SP_PLUS_11, base=base)
        M, candidates = S.candidates()
        assert M > 1 and (0, 0) in candidates
        excluded.append(S.excluded_points(7, points))
    assert excluded[0] == excluded[1] == SP_PLUS_11._mordell_weil_sieve().excluded_points(7, points)


@pytest.mark.parametrize("p", [5, 13])
def test_sp_plus_11(p):
    "The six known rational points are all rational points of X_sp^+(11)."
    V = SP_PLUS_11.holomorphic_differentials().rank_zero_subspace()
    bounds = V.chabauty(p, SP_PLUS_11_POINTS)
    assert all(k == n for k, n in bounds.values())
    assert sum(k for k, _ in bounds.values()) == 6
    assert any(k == 0 for k, _ in bounds.values())


def test_gamma0_37():
    "The sieve cannot use 2 and 3 for X_0(37), but it must not exclude the discs of the rational points."
    G = GammaG(Gamma0(37))
    D = G.holomorphic_differentials()
    V = D.rank_zero_subspace()
    points = [[-1, 0], [-1, -1], [0, 0], [0, -1]]
    bounds = V.chabauty(5, points)
    assert all(k <= n for k, n in bounds.values())
    assert sum(k for k, _ in bounds.values()) == 4


def test_d10():
    "The curve X_D10(11) has no rational points."
    M, candidates = D10.mordell_weil_sieve()
    assert candidates == [] and M % 3 == 0
