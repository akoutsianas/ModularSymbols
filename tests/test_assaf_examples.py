"""
Examples from the work of Eran Assaf.

The groups are in his repositories https://github.com/assaferan/ModFrmGL2 and
https://github.com/assaferan/ModularCurvesData. The results are compared with his
results, for example with the numbers of points of his equations modulo prime numbers,
and with results that are obtained in a different way.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
from sage.all import GF, QQ, CyclotomicField, Gamma, matrix, polygen, prime_range, vector
from test_curves import bad_primes, hyperelliptic_model, number_of_points
from test_trace_formula import trace

from modsym_gl2.all import CuspForms, GammaG, Gamma_ns_plus, ModularSymbols

x = polygen(QQ)


# Some of the curves in ModularCurvesData: the name of the group Gamma_G in the list
# of Cummins and Pauli, for example "13A3" is a group of level 13 and genus 3,
# generators of G, and the number of points of the curve modulo prime numbers.
CURVES = [
    ("6A1", [[3, 4, 4, 3], [4, 5, 1, 1]], {5: 6, 7: 12, 11: 12, 13: 12, 17: 18}),
    ("7B1", [[4, 3, 0, 3], [5, 2, 2, 2]], {3: 4, 5: 6, 11: 8, 13: 14, 17: 18}),
    ("8K1", [[3, 0, 4, 7], [3, 4, 4, 5], [5, 4, 4, 5], [7, 0, 0, 7]], {3: 4, 5: 8, 7: 8, 11: 12, 13: 8}),
    ("9C1", [[5, 0, 6, 5], [5, 0, 6, 7]], {2: 3, 5: 6, 7: 9, 11: 12, 13: 9}),
    ("10G1", [[3, 8, 8, 1], [5, 8, 6, 7]], {7: 6, 11: 12, 13: 12, 17: 24, 19: 24}),
    ("11A1", [[2, 4, 4, 6], [7, 5, 9, 0]], {5: 5, 7: 10, 13: 10, 17: 20, 19: 20}),
    ("14C1", [[1, 2, 1, 7], [3, 4, 8, 3], [5, 0, 5, 9]], {5: 6, 11: 12, 13: 18, 17: 12, 19: 18}),
    ("17B1", [[2, 0, 9, 11], [8, 0, 2, 4]], {3: 4, 5: 8, 7: 4, 11: 12, 13: 16}),
    ("19A1", [[7, 11, 9, 8], [11, 1, 13, 7]], {2: 3, 5: 3, 7: 9, 11: 9, 13: 18}),
    ("27A1", [[2, 0, 17, 8], [17, 3, 23, 1]], {2: 3, 5: 6, 7: 9, 11: 12, 13: 9}),
    ("49A1", [[30, 45, 25, 1], [38, 1, 46, 0]], {3: 4, 5: 6, 11: 8, 13: 14, 17: 18}),
    ("7A3", [[1, 0, 0, 6], [6, 0, 0, 3]], {2: 3, 5: 6, 11: 12, 13: 14, 17: 18}),
    ("8A3", [[1, 0, 0, 5], [1, 0, 0, 7], [5, 0, 0, 3], [7, 0, 0, 7]], {3: 4, 5: 8, 7: 8, 11: 12, 13: 8}),
    ("9A3", [[5, 6, 0, 4], [8, 3, 8, 5]], {2: 3, 5: 6, 7: 5, 11: 12, 13: 11}),
    ("10A3", [[3, 4, 9, 1], [9, 2, 1, 1]], {7: 6, 11: 18, 13: 12, 17: 24, 19: 14}),
    ("12A3", [[2, 3, 9, 5], [5, 0, 6, 5], [5, 3, 9, 4]], {5: 6, 7: 12, 11: 12, 13: 4, 17: 18}),
    ("12I3", [[1, 8, 0, 11], [7, 2, 2, 5], [7, 6, 2, 5], [8, 3, 1, 4]], {5: 8, 7: 8, 11: 16, 13: 20, 17: 16}),
    ("12J3", [[1, 0, 0, 5], [4, 9, 3, 4], [9, 4, 4, 3], [9, 4, 8, 9]], {5: 10, 7: 12, 11: 12, 13: 16, 17: 14}),
    ("12O3", [[1, 0, 3, 5], [1, 0, 3, 7], [1, 0, 9, 1], [11, 0, 6, 1]], {5: 6, 7: 12, 11: 12, 13: 20, 17: 18}),
    ("13A3", [[4, 4, 3, 9], [6, 6, 9, 0]], {2: 5, 5: 10, 7: 11, 11: 20, 17: 20}),
    ("13B3", [[3, 4, 0, 2], [8, 0, 6, 7]], {2: 5, 5: 10, 7: 11, 11: 20, 17: 20}),
    ("13C3", [[4, 8, 4, 9], [5, 12, 7, 8]], {2: 5, 3: 6, 5: 10, 11: 20, 17: 20}),
    ("14D3", [[5, 0, 7, 5], [9, 8, 9, 5], [11, 8, 7, 5]], {3: 6, 5: 6, 11: 16, 13: 18, 17: 12}),
    ("15A3", [[1, 6, 7, 14], [2, 1, 0, 4], [2, 3, 0, 8], [8, 7, 0, 7]], {2: 5, 7: 5, 11: 18, 13: 15, 17: 20}),
    ("15C3", [[2, 4, 5, 8], [14, 2, 1, 11], [14, 7, 2, 8]], {7: 10, 11: 10, 13: 18, 17: 14, 19: 22}),
    ("15E3", [[2, 0, 12, 8], [5, 9, 9, 4], [5, 12, 12, 2], [8, 0, 6, 1]], {2: 4, 7: 8, 11: 16, 13: 20, 17: 16}),
    ("16H3", [[0, 5, 1, 0], [3, 12, 12, 3], [7, 0, 0, 9], [7, 8, 0, 15]], {3: 4, 5: 8, 7: 8, 11: 12, 13: 8}),
    ("18D3", [[1, 0, 8, 5], [7, 10, 1, 17]], {5: 3, 7: 14, 11: 18, 13: 11, 17: 21}),
    ("18H3", [[1, 0, 0, 7], [2, 3, 1, 7], [17, 3, 3, 8]], {5: 6, 7: 14, 11: 9, 13: 14, 17: 24}),
    ("18I3", [[2, 3, 3, 1], [8, 9, 7, 5]], {5: 6, 7: 14, 11: 9, 13: 14, 17: 24}),
    ("18K3", [[5, 0, 17, 7], [11, 2, 0, 7]], {5: 3, 7: 5, 11: 15, 13: 11, 17: 18}),
    ("20K3", [[5, 2, 14, 3], [5, 8, 9, 11], [7, 8, 2, 7], [9, 6, 4, 19]], {3: 4, 7: 4, 11: 24, 13: 16, 17: 16}),
    ("26A3", [[7, 24, 4, 3], [14, 3, 25, 5]], {5: 6, 7: 14, 11: 18, 17: 15, 19: 26}),
    ("27C3", [[8, 3, 20, 23], [16, 15, 1, 20], [25, 9, 8, 2]], {2: 3, 5: 6, 7: 5, 11: 12, 13: 11}),
    ("34A3", [[2, 17, 17, 5], [7, 0, 9, 33]], {3: 4, 7: 4, 11: 12, 13: 24, 19: 32}),
    ("34C3", [[1, 0, 16, 3], [5, 0, 20, 3], [19, 0, 5, 13]], {3: 6, 5: 10, 7: 4, 11: 6, 13: 16}),
    ("49A3", [[8, 12, 7, 20], [45, 0, 39, 41]], {2: 3, 3: 4, 5: 6, 11: 12, 13: 14}),
    ("9A4", [[2, 6, 6, 5], [7, 6, 2, 2]], {5: 6, 7: 0, 11: 12, 13: 18, 17: 18}),
    ("9B4", [[2, 0, 3, 5], [5, 0, 8, 4]], {2: 3, 5: 6, 7: 6, 11: 12, 13: 6}),
    ("9C4", [[5, 3, 2, 4], [5, 8, 8, 4]], {2: 3, 5: 6, 7: 6, 11: 12, 13: 6}),
    ("10A4", [[1, 2, 0, 3], [7, 0, 2, 3]], {7: 12, 11: 18, 13: 6, 17: 12, 19: 18}),
    ("8A5", [[1, 0, 0, 5], [1, 0, 0, 7], [7, 0, 0, 5]], {3: 4, 5: 8, 7: 8, 11: 12}),
    ("11A6", [[0, 1, 4, 0], [9, 1, 7, 3]], {2: 5, 3: 4, 5: 4, 7: 10, 13: 10}),
    ("14B6", [[6, 3, 7, 9], [6, 3, 13, 8]], {13: 16, 17: 21, 19: 19}),
    ("17A6", [[0, 6, 2, 5], [5, 0, 7, 12]], {7: 15, 11: 24, 19: 23}),
    ("18A6", [[1, 4, 0, 11], [1, 12, 15, 1], [11, 0, 3, 5]], {5: 6, 7: 8, 11: 12, 13: 20, 17: 18}),
    ("18B6", [[7, 8, 17, 17], [8, 3, 7, 10]], {5: 6, 7: 2, 11: 12, 13: 8, 17: 18}),
    ("18C6", [[3, 14, 7, 3], [6, 1, 7, 12]], {5: 9, 7: 11, 11: 18, 13: 17, 17: 27}),
    ("20C6", [[3, 7, 4, 17], [14, 3, 1, 13]], {7: 14, 11: 6, 13: 18, 17: 34, 19: 18}),
    ("21C6", [[1, 8, 17, 8], [2, 18, 9, 5], [10, 17, 2, 3]], {5: 4, 11: 22, 13: 22, 17: 18, 19: 28}),
    ("22A6", [[8, 1, 3, 3], [19, 4, 14, 15]], {3: 5, 7: 15, 13: 15, 17: 15, 19: 5}),
    ("22B6", [[14, 3, 1, 8], [17, 5, 2, 5]], {3: 7, 5: 15, 7: 9, 13: 17, 17: 27}),
    ("22C6", [[0, 3, 15, 0], [3, 0, 16, 21], [4, 9, 9, 2]], {3: 10, 5: 10, 7: 10, 13: 10, 17: 20}),
    ("30E6", [[5, 6, 3, 17], [17, 7, 14, 3], [21, 20, 2, 9]], {7: 6, 11: 12, 13: 10, 17: 26, 19: 20}),
    ("31A6", [[4, 9, 0, 30], [7, 14, 2, 29]], {2: 6, 5: 6, 7: 14, 11: 6, 13: 14}),
    ("31B6", [[13, 8, 6, 29], [26, 8, 13, 5]], {2: 5, 3: 5, 7: 15, 11: 10, 13: 10}),
    ("35E6", [[1, 0, 0, 13], [6, 0, 0, 29], [8, 5, 1, 8], [29, 30, 1, 13]], {11: 20, 13: 18, 17: 14, 19: 20}),
    ("58A6", [[1, 10, 34, 27], [5, 4, 13, 41], [31, 56, 4, 29]], {3: 4, 5: 12, 7: 12, 11: 12, 13: 16}),
    ("79A6", [[8, 19, 34, 2], [33, 46, 69, 3]], {2: 4, 3: 4, 5: 2, 7: 14, 11: 12}),
    ("121A6", [[71, 93, 34, 31], [95, 51, 88, 3]], {2: 5, 3: 4, 5: 4, 7: 10, 13: 10}),
    ("9A10", [[1, 0, 0, 8], [8, 0, 0, 5]], {2: 3, 5: 6}),
    ("18E10", [[7, 0, 6, 5], [17, 0, 12, 5]], {5: 6, 7: 18}),
    ("26D10", [[5, 2, 2, 17], [7, 1, 2, 23], [23, 1, 16, 23]], {3: 12, 5: 12}),
    ("27B10", [[8, 0, 18, 1], [26, 0, 6, 11]], {2: 3, 5: 6}),
    ("37A10", [[11, 20, 35, 8], [26, 9, 0, 6]], {2: 6, 3: 6, 5: 15}),
    ("46A10", [[5, 10, 4, 35], [13, 32, 14, 5]], {3: 6, 5: 6}),
    ("54E10", [[38, 27, 43, 5], [49, 6, 8, 17]], {5: 6, 7: 18}),
    ("81A10", [[53, 51, 30, 55], [79, 3, 47, 35]], {2: 3, 5: 6}),
    ("127A10", [[16, 15, 0, 24], [43, 8, 0, 58]], {2: 4, 3: 4, 5: 4})]


@pytest.mark.parametrize("name,gens,points", CURVES, ids=[c[0] for c in CURVES])
def test_modular_curves(name, gens, points):
    level, genus = map(int, re.fullmatch("([0-9]+)[A-Z]+([0-9]+)", name).groups())
    G = GammaG(level, gens)
    assert (G.sl2_level(), G.genus(), G.has_surjective_determinant()) == (level, genus, True)
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    assert {p: p + 1 - S.hecke_matrix(p).trace() for p in points} == points
    if 3 <= genus <= 5:
        X = G.canonical_model()
        assert all(number_of_points(X, p) == n for p, n in points.items() if p**(genus - 1) < 30000)
    if 3 <= genus <= 6 and level < 20:
        F = CuspForms(G, 2)
        assert all(F.hecke_polynomial(p) == S.hecke_polynomial(p) for p in list(points)[:2])


# Some of the hyperelliptic curves in ModularCurvesData.
HYPERELLIPTIC_CURVES = [
    ("12K3", [[1, 0, 8, 5], [1, 0, 8, 11], [5, 0, 8, 1], [7, 0, 4, 5]], {5: 12, 7: 8, 11: 8, 13: 20, 17: 12}),
    ("21D3", [[1, 0, 6, 5], [8, 0, 1, 20], [8, 0, 2, 13], [20, 0, 8, 8]], {5: 6, 11: 6, 13: 14, 17: 24, 19: 17}),
    ("33C3", [[5, 9, 5, 4], [8, 18, 1, 22], [10, 0, 16, 17], [16, 27, 0, 14]], {5: 6, 7: 8, 13: 8, 17: 24, 19: 20}),
    ("35A3", [[3, 21, 3, 30], [16, 7, 8, 27], [29, 0, 4, 13], [31, 7, 2, 16]], {3: 4, 11: 14, 13: 4, 17: 20, 19: 24})]


@pytest.mark.parametrize("name,gens,points", HYPERELLIPTIC_CURVES, ids=[c[0] for c in HYPERELLIPTIC_CURVES])
def test_hyperelliptic_curves(name, gens, points):
    level, genus = map(int, re.fullmatch("([0-9]+)[A-Z]+([0-9]+)", name).groups())
    G = GammaG(level, gens)
    C = hyperelliptic_model(G)
    assert C.genus() == G.genus() == genus
    # a modular curve has good reduction at the prime numbers that do not divide the level
    assert all(level % p == 0 for p in bad_primes(C))
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    for p, n in points.items():
        assert C.change_ring(GF(p)).count_points(1)[0] == p + 1 - S.hecke_matrix(p).trace() == n


# Some of the groups of genus two in the file genus2.m.
GENUS_TWO = [
    (8, [[3, 0, 0, 5], [7, 4, 0, 1], [3, 0, 0, 1], [5, 0, 4, 5]]),
    (9, [[5, 0, 0, 4], [4, 3, 3, 1]]),
    (11, [[0, 7, 8, 0], [0, 5, 7, 0]]),
    (12, [[7, 10, 2, 7], [5, 1, 4, 7], [1, 3, 0, 7]]),
    (12, [[7, 11, 8, 5], [5, 9, 0, 7], [9, 8, 2, 9]]),
    (13, [[11, 5, 0, 1], [1, 3, 0, 1]]),
    (14, [[5, 4, 7, 9], [8, 3, 7, 1]]),
    (15, [[0, 1, 4, 3], [5, 14, 14, 10], [3, 7, 4, 0]]),
    (16, [[7, 6, 0, 5], [7, 0, 0, 3], [7, 7, 0, 5]]),
    (16, [[7, 7, 2, 11], [1, 2, 12, 15], [9, 10, 4, 3]]),
    (18, [[8, 5, 15, 1], [5, 1, 15, 2]]),
    (18, [[7, 15, 0, 11], [11, 8, 6, 1]]),
    (20, [[16, 11, 7, 13], [7, 2, 18, 17]]),
    (21, [[13, 17, 20, 2], [8, 10, 7, 19], [11, 15, 6, 16]]),
    (22, [[9, 16, 0, 17], [15, 15, 0, 1]]),
    (23, [[9, 6, 0, 1], [17, 3, 0, 16]]),
    (29, [[4, 16, 0, 19], [11, 13, 0, 4]]),
    (31, [[27, 15, 0, 17], [28, 7, 0, 30]]),
    (37, [[32, 34, 0, 2], [33, 0, 0, 6]])]


@pytest.mark.parametrize("N,gens", GENUS_TWO)
def test_genus_two(N, gens):
    """
    Compare the equation of a curve of genus two with the Hecke operators: the
    characteristic polynomial of Frobenius on the Jacobian modulo p is equal to the
    determinant of x^2 - T_p*x + p*<p>.
    """
    G = GammaG(N, gens)
    assert (G.genus(), G.has_surjective_determinant()) == (2, True)
    C = hyperelliptic_model(G)
    assert all(N % p == 0 for p in bad_primes(C))
    M = ModularSymbols(G, 2, sign=1)
    V = M.cuspidal_submodule().free_module()
    for p in prime_range(3, 30):
        if N % p:
            T, D = (A.restrict(V) for A in (M.hecke_matrix(p), M.diamond_bracket_matrix(p)))
            assert C.change_ring(GF(p)).frobenius_polynomial() == (x**2 - x*T + p*D).det()


# Some groups in the list of Cummins and Pauli: name, generators, index, widths of
# the cusps, and the numbers of elliptic points.
CUMMINS_PAULI = [
    ("10F0", [[5, 2, 2, 7], [5, 2, 7, 7], [9, 0, 0, 9]], 36, {1: 2, 2: 2, 5: 2, 10: 2}, 0, 0),
    ("26B1", [[3, 18, 0, 9], [5, 2, 22, 9], [14, 13, 13, 1], [21, 18, 24, 7]], 56, {2: 2, 26: 2}, 0, 8),
    ("18P2", [[1, 0, 9, 1], [13, 0, 0, 7], [13, 12, 6, 7], [17, 0, 0, 17]], 108, {3: 6, 6: 6, 9: 2, 18: 2}, 0, 0),
    ("31A2", [[6, 25, 3, 23], [14, 9, 3, 2], [17, 3, 1, 13], [30, 0, 0, 30]], 32, {1: 1, 31: 1}, 0, 2),
    ("15F3", [[4, 0, 0, 4], [5, 12, 12, 2], [13, 1, 1, 14], [13, 6, 6, 4]], 72, {3: 4, 15: 4}, 0, 0),
    ("14E5", [[1, 7, 7, 8], [8, 7, 7, 1], [12, 5, 5, 1], [13, 12, 12, 9]], 112, {14: 8}, 0, 4),
    ("15A8", [[2, 1, 10, 13], [4, 0, 0, 4], [4, 12, 9, 1], [14, 0, 0, 14]], 180, {15: 12}, 8, 0),
    ("18A8", [[5, 2, 11, 1], [11, 12, 12, 5], [13, 12, 3, 7], [13, 12, 12, 7]], 162, {9: 6, 18: 6}, 2, 0),
    ("49A12", [[8, 0, 14, 43], [11, 11, 24, 33], [15, 42, 21, 36], [48, 0, 0, 48]], 168, {7: 3, 49: 3}, 0, 0),
    ("151A12", [[38, 63, 31, 115], [43, 70, 98, 142], [126, 46, 4, 53], [150, 0, 0, 150]], 152, {1: 1, 151: 1}, 0, 2),
    ("16A17", [[1, 8, 8, 1], [7, 0, 0, 7], [9, 0, 0, 9], [15, 8, 8, 15]], 384, {8: 16, 16: 16}, 0, 0),
    ("29A24", [[1, 3, 17, 23], [7, 23, 24, 21], [15, 23, 28, 14], [28, 0, 0, 28]], 406, {29: 14}, 14, 1),
    ("293A24", [[115, 240, 35, 17], [231, 278, 209, 60], [292, 0, 0, 292]], 294, {1: 1, 293: 1}, 2, 0)]


@pytest.mark.parametrize("name,gens,index,widths,nu2,nu3", CUMMINS_PAULI, ids=[c[0] for c in CUMMINS_PAULI])
def test_cummins_pauli(name, gens, index, widths, nu2, nu3):
    level, genus = map(int, re.fullmatch("([0-9]+)[A-Z]+([0-9]+)", name).groups())
    G = GammaG(level, gens)
    assert (G.sl2_level(), G.genus(), G.index(), G.nu2(), G.nu3()) == (level, genus, index, nu2, nu3)
    w = [G.cusp_width(c) for c in G.cusps()]
    assert {n: w.count(n) for n in w} == widths
    M = ModularSymbols(G, 2)
    assert M.cuspidal_submodule().dimension() == 2*genus
    assert M.dimension() == 2*genus + sum(widths.values()) - 1


@pytest.mark.parametrize("p,traces", [
    (17, [6, -2, -4, 2, -5, -3, -7, -6, -2, -1, -12, -1, 1, -4, -3, -10]),
    (19, [8, -3, -3, 3, -8, -4, -5, -6, -5, 0, -15, -3, 0, -6, -3, -7]),
    (23, [13, -4, -6, 6, -7, -2, -8, -9, -5, -5, -13, -7, -8, -12, -5, -4]),
    (29, [24, -5, -9, 13, -10, -5, -10, -12, 3, -7, -25, -16, -6, -22, -17, -5]),
    (31, [28, -7, -7, 17, -14, -6, -10, -15, 1, -6, -26, -9, -7, -20, -17, -1]),
    (37, [43, -7, -9, 29, -15, -16, -13, -21, 12, -11, -29, -12, -9, -27, -29, 5])])
def test_nonsplit_cartan_traces(p, traces):
    """
    The traces of the Hecke operators on the cusp forms for the normaliser of the
    non-split Cartan subgroup.
    """
    S = ModularSymbols(Gamma_ns_plus(p), 2, sign=1).cuspidal_submodule()
    assert [S.hecke_matrix(n).trace() for n in range(1, 17)] == traces


def test_mercuri_schoof():
    """
    The newforms that belong to X_ns+(17), see Mercuri and Schoof, Modular forms
    invariant under non-split Cartan subgroups.
    """
    A, B, C = sorted(ModularSymbols(Gamma_ns_plus(17), 2, sign=1).cuspidal_submodule().decomposition(),
                     key=lambda X: X.dimension())
    f, g, h = (X.newform('a') for X in (A, B, C))
    assert [X.level() for X in (f, g, h)] == [289]*3
    assert f.q_expansion(19).list() == [0, 1, -1, 0, -1, 2, 0, -4, 3, -3, -2, 0, 0, -2, 4, 0, -1, 0, 3]
    a = g[3]
    assert a.minpoly() == x**2 + x - 3
    assert [g[n] for n in range(1, 17)] == [1, -a - 1, a, a + 2, -a - 1, -3, a - 1, -3, -a, a + 4, -3, a + 3, -a - 2,
                                            a - 2, -3, a - 1]
    b = h[4]
    assert b.minpoly() == x**3 - 3*x + 1
    assert [h[n] for n in range(1, 13)] == [1, -b**2 - b + 2, -b - 1, b, b**2 + b - 4, 2*b**2 + 2*b - 3, b,
                                            b**2 + b - 3, b**2 + 2*b - 2, 2*b**2 + b - 6, -2*b**2 + 2, -b**2 - b]


def test_klein_quartic():
    """
    The modular curve X(7) and the action of the matrix (0, -1; 1, 0) on its
    differentials, see Elkies, The Klein quartic in number theory.
    """
    S = CuspForms(GammaG(Gamma(7)), 2)
    z, x, y = S.q_expansion_basis(30)
    x = -x
    assert (x.valuation(), y.valuation(), z.valuation()) == (4, 2, 1)
    assert x**3*y + y**3*z + z**3*x == 0
    c, a, b = S.q_expansion_basis(30, gamma=[0, -1, 1, 0])
    K = CyclotomicField(7)
    t = K.gen()
    A = matrix(K, [[t - t**6, t**2 - t**5, t**4 - t**3],
                   [t**2 - t**5, t**4 - t**3, t - t**6],
                   [t**4 - t**3, t - t**6, t**2 - t**5]]) / -(t + t**2 + t**4 - t**3 - t**5 - t**6)
    assert A**2 == 1
    R = a.parent()
    assert vector(R, [-a, b, c]) == A.change_ring(R) * vector(R, [x, y, z])


def test_level_11():
    """
    A curve of genus six whose Jacobian is a product of elliptic curves.
    """
    G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    assert (G.index(), G.genus(), G.ncusps()) == (132, 6, 12)
    S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    assert sorted((A.dimension(), A.hecke_polynomial(2)(0)) for A in S.decomposition()) == [
        (1, -2), (1, -1), (1, 0), (1, 1), (2, 4)]
    assert S.hecke_polynomial(2) == (x + 2)**2 * (x + 1) * x * (x - 1) * (x - 2)
    X = G.canonical_model()
    assert [f.degree() for f in X.defining_polynomials()] == [2]*6
    for p in (2, 3, 5, 7):
        assert number_of_points(X, p) == p + 1 - S.hecke_matrix(p).trace()


def test_level_121():
    """
    The isotypic parts have dimensions 1, 5, 5, 35, 35, 50, 90, 90 and 200, but their
    computation takes a minute.
    """
    G = GammaG(121, [[1, 61, 45, 1], [10, 2, 62, 111]])
    assert (G.index(), G.genus()) == (6655, 511)
    M = ModularSymbols(G, 2, sign=1)
    S = M.cuspidal_submodule()
    assert (M.dimension(), S.dimension()) == (565, 511)
    assert S.hecke_matrix(2).trace() == trace(G, 2, 2) == -25
    assert S.hecke_matrix(3).trace() == trace(G, 3, 2)


def test_level_448():
    """
    A group G of level 448 such that the group Gamma_G has level 64.
    """
    G = GammaG(448, [[32, 277, 239, 170], [120, 369, 295, 254], [212, 429, 227, 378], [329, 146, 240, 39],
                     [353, 278, 166, 401], [426, 417, 357, 190]])
    assert (G.level(), G.sl2_level(), G.index(), G.genus(), G.ncusps()) == (448, 64, 192, 11, 12)
    M = ModularSymbols(G, 2, sign=1)
    S = M.cuspidal_submodule()
    assert (M.dimension(), S.dimension()) == (20, 11)
    D = S.decomposition()
    assert sorted(A.dimension() for A in D) == [1, 2, 8]
    assert S.hecke_polynomial(3) == x * (x**2 + 4) * (x**8 + 56*x**4 + 16)
    for p in (3, 5, 11, 13, 17):
        assert S.hecke_matrix(p).trace() == trace(G, p, 2)
    assert [A.newform('a', proof=False).level() for A in D if A.dimension() < 8] == [64, 64]


def test_no_messages_at_exit():
    """
    Python should print nothing when it finishes, after groups with the same level and
    index were used.
    """
    code = """
from sage.all import *
from modsym_gl2.all import *
keep = []
for gens in ([[1, 0, 0, 3], [-1, 0, 0, -1]], [[1, 4, 2, 6], [-1, 0, 0, -1]]):
    G = GammaG(7, gens)
    keep += [ModularSymbols(G), CuspForms(G, 2)]
"""
    folder = Path(__file__).resolve().parent.parent
    result = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
