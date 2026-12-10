modsym_gl2: modular symbols for subgroups of GL₂(ℤ/N)
======================================================

.. linkall

This is a package for `SageMath <https://www.sagemath.org>`_. Let G be a subgroup
of GL₂(ℤ/N), and let Γ_G be the group of all matrices in SL₂(ℤ) whose reduction
modulo N is in G. The package computes

- the modular symbols of weight k ≥ 2 on Γ_G, with Hecke operators, the
  decomposition into simple parts, and the newforms that belong to these parts;

- Fourier expansions of the modular forms and of the cusp forms on Γ_G;

- equations for the modular curve X_G, its map to the j-line, the maps X_G → X_H
  between modular curves, the Atkin–Lehner involutions, the degeneracy maps τ ↦ dτ, and
  the quotients of X_G by groups of automorphisms;

- Heegner points on X_G, divisors that generate a subgroup of finite index of J(ℚ),
  where J is the Jacobian of X_G, the torsion subgroup of J(ℚ), and proofs that a prime
  number does not divide the index of a subgroup.

Sage itself can work with modular symbols and modular forms for the groups Γ₀(N),
Γ₁(N) and Γ_H(N) only.

The computation of modular symbols follows a paper of Eran Assaf [A]_. The Fourier
expansions are computed without modular symbols, as in a paper of David Zywina
[Z]_.


Installation
------------

You need Sage, and nothing else. The package has been tested with Sage 10.10. To
try it without installing anything, set the environment variable ``PYTHONPATH`` to
the folder that contains this file::

    $ PYTHONPATH=/path/to/this/folder sage

To install it into Sage::

    $ sage -pip install --no-build-isolation /path/to/this/folder


Groups
------

The following line also replaces the functions ``ModularSymbols``, ``ModularForms``
and ``CuspForms`` of Sage. The new functions accept the groups of this package, and
everything that they accepted before::

    sage: from modsym_gl2.all import *

A group is given by N and by generators of G. This is the group of matrices modulo
13 whose image in PGL₂ is isomorphic to the symmetric group S₄::

    sage: G = GammaG(13, [[2, 0, 0, 2], [2, 0, 0, 3], [0, -1, 1, 0], [1, 1, -1, 1]])
    sage: G.index(), G.genus(), G.ncusps()
    (91, 3, 7)

Some groups have names: ``Gamma_ns(N)`` and ``Gamma_ns_plus(N)`` are the non-split
Cartan subgroup and its normaliser, ``Gamma_sp(N)`` and ``Gamma_sp_plus(N)`` are the
split ones, and ``Gamma_S4(p)`` is the group above. The groups of Sage can be used,
and groups can be intersected::

    sage: G == Gamma_S4(13)
    True
    sage: GammaG(Gamma0(11))
    Congruence Subgroup Gamma0(11)
    sage: Gamma_ns_plus(7).intersection(Gamma0(2)).genus()
    2


Modular symbols
---------------

The methods have the same names as for the groups of Sage::

    sage: M = ModularSymbols(Gamma_ns_plus(13), 2)
    sage: S = M.cuspidal_submodule(); S
    Modular Symbols subspace of dimension 6 of Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field
    sage: M([0, 1/7])
    -(-1,1;5,-6) + (-1,0;5,-1)
    sage: S.hecke_polynomial(2).factor()
    (x^3 + 2*x^2 - x - 1)^2

There is one simple part, and it belongs to a newform of level 169::

    sage: A, = S.decomposition()
    sage: f = A.newform('a'); f
    q + a*q^2 + (-a^2 - 2*a)*q^3 + (a^2 - 2)*q^4 + (a^2 + 2*a - 2)*q^5 + O(q^6)
    sage: f.level()
    169

The analytic rank of a newform is computed numerically::

    sage: f.analytic_rank()
    1

The Hecke operators T_n are defined if n is prime to N. For the prime numbers that
divide N, and for maps between the spaces for different groups, one can use any
double coset, and the degeneracy maps::

    sage: U = ModularSymbols(Gamma_ns(5), 4).double_coset_operator([1, 0, 0, 5])
    sage: U.charpoly().factor()
    (x - 630) * (x - 126) * (x + 30)^2 * x^4 * (x^2 + 252*x + 77380)
    sage: f = ModularSymbols(Gamma_ns(11)).degeneracy_map(Gamma_ns_plus(11))
    sage: f.domain().dimension(), f.codomain().dimension()
    (17, 6)


Modular forms
-------------

The Fourier expansions are power series in q = exp(2πiτ/h), where h is the width of
the cusp infinity. In general their coefficients are in a cyclotomic field::

    sage: S = CuspForms(Gamma_ns(8), 2)
    sage: S.q_expansion_basis(10)
    [(-zeta8 + 1)*q + 2*zeta8^3*q^2 + (2*zeta8 + 2)*q^5 + (3*zeta8 - 3)*q^9 + O(q^10)]
    sage: S.period()
    8

The forms in this basis are defined over ℚ, as differentials on the modular curve, if
the determinants of the elements of G are all units modulo N.


Modular curves
--------------

The canonical model of a curve of genus at least three::

    sage: Gamma_ns_plus(13).canonical_model('x,y,z')
    Closed subscheme of Projective Space of dimension 2 over Rational Field defined by:
    x^3*y - x*y^3 + 2*x^3*z - 2*x^2*y*z + 2*x*y^2*z - y^3*z + y^2*z^2 - x*z^3

A curve of genus two, and a hyperelliptic curve of genus three::

    sage: Gamma_ns_plus(16).hyperelliptic_model()
    Hyperelliptic Curve over Rational Field defined by y^2 = x^6 - 3*x^4 + x^2 + 1
    sage: GammaG(Gamma0(48)).hyperelliptic_model()
    Hyperelliptic Curve over Rational Field defined by y^2 + (x^4 + 1)*y = 3*x^4

With the option ``transformation=True`` you also get a matrix T. Its rows contain the
coefficients of cusp forms, with respect to the basis b₀, b₁, … that is returned by
``q_expansion_basis``. For the canonical model, these cusp forms are the coordinates.
Here x = 2b₀ + b₁ + b₂::

    sage: X, T = Gamma_ns_plus(13).canonical_model('x,y,z', transformation=True); T
    [ 2  1  1]
    [-1  0  2]
    [-2 -3  2]

For a curve y² + h(x)y = f(x), they are the cusp forms f₀, f₁, … such that
fᵢ dq/q = xⁱ dx/(2y + h(x)). So x = f₁/f₀, and here this is b₀/b₁::

    sage: C, T = GammaG(Gamma0(48)).hyperelliptic_model(transformation=True); T
    [0 1 0]
    [1 0 0]
    [0 0 1]

The map from X_G to the j-line uses the same coordinates. The curve X_ns⁺(16) has two
rational points that do not belong to elliptic curves with complex multiplication, see
[RZ]_::

    sage: G = Gamma_ns_plus(16)
    sage: j = G.j_map()
    sage: for P in G.hyperelliptic_model().rational_points(bound=30):
    ....:     if j(P) not in cm_j_invariants(QQ):
    ....:         print(P, factor(j(P)))
    (-1/3 : -28/27 : 1) -1 * 2^18 * 3 * 5^3 * 13^3 * 17^-16 * 41^3 * 107^3
    (1/3 : -28/27 : 1) -1 * 2^21 * 3^3 * 5^3 * 7 * 13^3 * 23^3 * 41^3 * 79^-16 * 179^3 * 409^3

The map is j = 1728E₄³/(E₄³ - E₆²), where E₄ and E₆ are the Eisenstein series of weights
four and six. The method ``j.eisenstein_series()`` returns them as rational functions of the
coordinates. The formulas are proved by comparing enough Fourier coefficients.


Jacobians
---------

Let J be the Jacobian of X_G. If the analytic ranks of the newforms that belong to X_G are
zero or one, then the rank of J(ℚ) is known, and Heegner points generate a subgroup of
finite index. This is the modular curve X_{D₁₀}(11) of `arXiv:2501.17602
<https://arxiv.org/abs/2501.17602>`_, its genus is six::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: G.mordell_weil_rank()
    1
    sage: G.mordell_weil_subgroup()
    [{(0 : -a - 3 : -1 : 0 : a + 4 : 1) | a^2 - a - 19 = 0} - {(1/3*a : 1/3*a : -1/3*a + 1 : 1 : 0 : 0) | a^2 - a + 3 = 0}]

The result is a list of divisors of degree zero. Their classes in J(ℚ) are linearly
independent, and their number is the rank. Here the only divisor is the difference of two
closed points of degree two: each of them consists of a point with coordinates in a
quadratic field, and of its conjugate. The coordinates are those of ``canonical_model``, or
of ``hyperelliptic_model`` if the curve is hyperelliptic. The first closed point is a
Heegner point of discriminant -7, and the second one consists of cusps::

    sage: E, = G.mordell_weil_subgroup()
    sage: for n, P in E:
    ....:     print(n, P.point(), P.field().discriminant(), P.discriminant())
    1 (0 : -a - 3 : -1 : 0 : a + 4 : 1) 77 -7
    -1 (1/3*a : 1/3*a : -1/3*a + 1 : 1 : 0 : 0) -11 0

This method returns the Heegner points of a given discriminant::

    sage: G.heegner_points(-8)
    [{(2 : 2 : 1/2*a - 1 : 1 : 0 : 0) | a^2 - 22 = 0}]

The torsion subgroup of J(ℚ) is isomorphic to ℤ/5 × ℤ/5::

    sage: T = G.mordell_weil_torsion()
    sage: [n for n, D in T]
    [5, 5]
    sage: [[(m, P.degree()) for m, P in D] for n, D in T]
    [[(1, 5), (-1, 5)], [(5, 2), (-1, 5), (-1, 5)]]

It is generated by two divisors whose supports consist of cusps; the closed points that
consist of cusps have the degrees 2, 5 and 5. The method
``rational_cuspidal_divisor_class_group`` returns the subgroup of J(ℚ) that is generated
by such divisors. It is computed with integral modular symbols. The orders of the groups
J(𝔽_p) give an upper bound for the torsion subgroup, and their group structures give more
information.

Let H be the subgroup of J(ℚ) that is generated by some divisors and by the torsion
subgroup, and let ℓ be a prime number. The method ``is_mordell_weil_saturated`` returns
``True`` if it proves that H has finite index and that ℓ does not divide the index, that
is, x ∈ H for all x ∈ J(ℚ) with ℓx ∈ H. Then H/MH = J(ℚ)/MJ(ℚ) for every power M of ℓ,
as the Mordell–Weil sieve needs. By default, the divisors are those of
``mordell_weil_subgroup``::

    sage: [ell for ell in (3, 5, 7) if G.is_mordell_weil_saturated(ell)]
    [3, 5, 7]

The proof uses the images of H in the groups J(𝔽_p)/ℓJ(𝔽_p), and it needs the ℓ-primary
part of the torsion subgroup. If ℓ does not divide the order of J(𝔽_p) for some odd prime
number p that does not divide N, then there is no element of order ℓ. Otherwise the
ℓ-primary part must consist of cuspidal divisors, as in ``mordell_weil_torsion``; if this
cannot be proved, then the result is ``False``. The result ``False`` means that ℓ probably
divides the index, but this is not proved. Divisors of degree zero can be given as lists
of pairs (n, P), where n is an integer and P a closed point, and there may be more divisors
than the rank. For example, the divisor D₂ of Proposition 3 of the paper is P₃ - P₄,
where P₃ and P₄ are the closed points of its Table 1 that consist of the cusps of degree
two and of the Heegner points of discriminant -8. The closed point P₃ occurs in E::

    sage: (_, P1), (_, P3) = E
    sage: P4, = G.heegner_points(-8)
    sage: G.is_mordell_weil_saturated(5, [[(1, P3), (-1, P4)]])
    True

The argument of the proof of Proposition 3 (Proposition 3.1 of Box, for the involution
w₁₁) shows that 2·J(ℚ) is contained in the subgroup that is generated by D₂ and by the
torsion subgroup, so the index of this subgroup is 1 or 2. The method cannot decide
which one, because D₂ is divisible by 2 in all groups J(𝔽_p). Indeed, D₂ is the pull-back
of the difference of the two points at infinity of the quotient curve C of genus two,
which are exchanged by the hyperelliptic involution ι. For a rational point P of a curve
of genus two, P - ιP is divisible by 2 in J(𝔽_p) for every odd prime number p of good
reduction, because there is a theta characteristic θ over 𝔽_p, that is, a divisor class
of degree one such that 2θ is the canonical class: every permutation of the six
Weierstrass points fixes one of them or a partition of them into two sets of three
points. But P - ιP is not divisible by 2 in J(ℚ) if there is no theta characteristic over
ℚ. This is the case for C, which is isomorphic to X_sp⁺(11), see the documentation of
``is_mordell_weil_saturated``.


Maps between modular curves
---------------------------

If c G c⁻¹ is contained in ±H for a matrix c, then there is a map X_G → X_H over ℚ that
does not change the j-invariants. It is given by polynomials in the coordinates of the
models. The group of X_{D₁₀}(11) is contained in the normaliser of the split Cartan
subgroup, so X_{D₁₀}(11) is a double cover of X_sp⁺(11), which has genus two::

    sage: pi = G.map_to(Gamma_sp_plus(11))
    sage: pi.degree()
    2
    sage: X, Y, Z = pi.defining_polynomials()
    sage: X, Z
    (-33*x1, 33*x0 - 33*x1)

The coordinates x, y, z of the hyperelliptic curve have the weights 1, 3, 1, and Y is a
cubic polynomial. The inverse images of rational points are points of low degree. Here
they are the six quadratic points in Table 1 of the paper::

    sage: for Q in pi.codomain().rational_points(bound=10):
    ....:     print(Q, pi.inverse_image(Q))
    (1 : 0 : 0) [{(2 : 2 : 1/2*a - 1 : 1 : 0 : 0) | a^2 - 22 = 0}]
    (1 : -1 : 0) [{(1/3*a : 1/3*a : -1/3*a + 1 : 1 : 0 : 0) | a^2 - a + 3 = 0}]
    (0 : -1 : 1) [{(1/2*a - 5 : 0 : 0 : 1/2*a - 4 : 1/2*a - 4 : 1) | a^2 - a - 52 = 0}]
    (0 : 0 : 1) [{(-1/8*a - 21/8 : 0 : -1/4*a - 5/4 : -1/4*a - 9/4 : -1/4*a - 9/4 : 1) | a^2 - a - 118 = 0}]
    (1 : -3 : 1) [{(0 : a - 4 : -1 : 0 : -a + 5 : 1) | a^2 - a - 19 = 0}]
    (1 : -1 : 1) [{(0 : a - 4 : -1 : 0 : a - 7 : 1) | a^2 - a - 19 = 0}]

The method ``conjugators`` returns one matrix c for each map X_G → X_H. The maps from X_G
to itself are the automorphisms that come from the normaliser of G::

    sage: G.conjugators(G)
    [
    [1 0]  [ 0 10]
    [0 1], [ 1  0]
    ]
    sage: w = G.map_to(G, [0, -1, 1, 0])
    sage: w.defining_polynomials()
    [x0, x1, -x1 - x2, x0 - x3, x0 - x1 - x4, -x0 + x1 - x5]

The genus of X_H must be at least two.


Atkin–Lehner involutions and quotients
--------------------------------------

The quotient of X_G by a group of automorphisms has a model that is computed from the
cusp forms that are invariant under the group, in the same way as the model of X_G. The
quotient of X_{D₁₀}(11) by the involution w above is isomorphic to X_sp⁺(11)::

    sage: pi = G.quotient_map([w]); pi.degree()
    2
    sage: C = pi.codomain()
    sage: D = Gamma_sp_plus(11).hyperelliptic_model()
    sage: C.absolute_igusa_invariants_kohel() == D.absolute_igusa_invariants_kohel()
    True

Let Q be a divisor of the level N of G that is prime to N/Q. If ±G is the product of the
group of upper triangular matrices modulo Q and of a group modulo N/Q, for example if G
belongs to Γ₀(N), then the Atkin–Lehner involution w_Q of X_G is defined over ℚ. It
changes the j-invariant: j(P) and j(w_Q(P)) belong to elliptic curves with a cyclic
isogeny of degree Q. The curve X₀(37) has two cusps and two other rational points, and
w₃₇ exchanges them::

    sage: G = GammaG(Gamma0(37))
    sage: w = G.atkin_lehner_involution(37)
    sage: j = G.j_map()
    sage: for P in w.domain().rational_points(bound=10):
    ....:     print(P, w(P), j(P))
    (-1 : -1 : 1) (0 : -1 : 1) -9317
    (-1 : 0 : 1) (0 : 0 : 1) +Infinity
    (0 : -1 : 1) (-1 : -1 : 1) -162677523113838677
    (0 : 0 : 1) (-1 : 0 : 1) +Infinity

In ``quotient_map``, the number Q stands for w_Q. The quotient X₀⁺(67) = X₀(67)/w₆₇ has
genus two. The inverse images of its rational points are points of degree at most two on
X₀(67)::

    sage: G = GammaG(Gamma0(67))
    sage: pi = G.quotient_map([67])
    sage: pi.codomain()
    Hyperelliptic Curve over Rational Field defined by y^2 + (x^3 + x^2 + 1)*y = -x^3 - x
    sage: for Q in pi.codomain().rational_points(bound=10):
    ....:     print(Q, pi.inverse_image(Q))
    (1 : 0 : 0) [{(-1 : 1/3*a - 1/3 : -1/3*a + 1/3 : 1 : 0) | a^2 - a + 3 = 0}]
    (1 : -1 : 0) [(0 : 0 : 1 : 1 : 0), (1 : 0 : 1 : 0 : 0)]
    (-2 : -2 : 1) [{(1/2*a - 2 : a : -a : -a + 2 : 1) | a^2 - a + 2 = 0}]
    (-2 : 5 : 1) [(-7 : -3 : -4 : -2 : 1)]
    (-1 : -2 : 1) [{(-1 : -a + 1 : a - 1 : a : 1) | a^2 - a + 1 = 0}]
    (-1 : 1 : 1) [{(9/7*a - 13/7 : 6/7*a - 4/7 : 3/7*a - 2/7 : 3/7*a + 5/7 : 1) | a^2 - a + 1 = 0}]
    (0 : -1 : 1) [{(1/3*a - 1/3 : -1/3*a + 1/3 : 0 : 0 : 1) | a^2 + 2 = 0}]
    (0 : 0 : 1) [{(1/2*a - 1/2 : 0 : 0 : 0 : 1) | a^2 - a + 2 = 0}]
    (1 : -2 : 1) [{(-4/17*a + 9/17 : 1/17*a + 2/17 : 5/17*a + 10/17 : 5/17*a - 7/17 : 1) | a^2 - a + 11 = 0}]
    (1 : -1 : 1) [{(-a + 1 : 0 : a : a - 1 : 1) | a^2 - a + 1 = 0}]

Here the two cusps map to (1 : -1 : 0), and the Heegner point of discriminant -67, which
is a fixed point of w₆₇, maps to (-2 : 5 : 1). The quotient of X₀(85) by all Atkin–Lehner
involutions has genus two::

    sage: GammaG(Gamma0(85)).quotient_map([5, 17]).codomain()
    Hyperelliptic Curve over Rational Field defined by y^2 + (x^3 + x^2 + x)*y = -x^5 + x^4 - 2*x^3 + 3*x^2 + 2*x + 1

The genus of the quotient must be at least two.


Degeneracy maps
---------------

Let N and M be the levels of G and H, and let d be a positive integer such that dM
divides N. If the lower left entries of the elements of G are divisible by d, and the
matrices (a, db; c/d, e) modulo M, for (a, b; c, e) in G, are contained in ±H, then
τ ↦ dτ is a map X_G → X_H over ℚ. For X₀(N) → X₀(M) it maps the point of an elliptic
curve E with a cyclic subgroup C of order N to the point of E/C[d] with the subgroup
C[dM]/C[d], where C[k] is the subgroup of order k of C. So it changes the j-invariant by
a cyclic isogeny of degree d. The pullback of a differential f(τ) dτ is d f(dτ) dτ, so
these maps give the old forms::

    sage: G = GammaG(Gamma0(46))
    sage: alpha = G.degeneracy_map(Gamma0(23), 2); alpha.degree()
    3

The Heegner points of discriminant -7 belong to elliptic curves with j = -3375. Two of
the three isogenies of degree two do not change the endomorphism ring, and one of them
gives the order of discriminant -28, with j = 255³::

    sage: j, j23 = G.j_map(), GammaG(Gamma0(23)).j_map()
    sage: for P in G.heegner_points(-7):
    ....:     x = list(P.coordinates())
    ....:     print(j(x), j23(alpha(x)))
    -3375 -3375
    -3375 -3375
    -3375 16581375

Since 2 is prime to 23, this map is the composition of the Atkin–Lehner involution w₂ and
of the natural map X₀(46) → X₀(23), which is τ ↦ τ. So the pullbacks of differentials
satisfy::

    sage: pi, w = G.map_to(Gamma0(23)), G.atkin_lehner_involution(2)
    sage: G.degeneracy_map(Gamma0(23), 1) == pi
    True
    sage: alpha.cusp_forms() == pi.cusp_forms() * w.cusp_forms()
    True

If the matrices (a, db; c/d, e) are only contained in a conjugate c⁻¹ (±H) c, then the
result is the composition of τ ↦ dτ and of the map of ``map_to`` that belongs to c. For
the fibre product of X₀(2) and X_ns⁺(13) the matrix c is the diagonal matrix (1, 2)::

    sage: G = GammaG(Gamma0(2)).intersection(Gamma_ns_plus(13))
    sage: G.degeneracy_map(Gamma_ns_plus(13), 2).matrix()
    [1 0]
    [0 2]

The genus of X_H must be at least two.


What you should know
--------------------

- The Hecke operators depend on G, and not only on Γ_G. The operator T_n is defined
  by the integral matrices of determinant n whose reduction modulo N is in G. So it
  exists if n modulo N is the determinant of an element of G. These two groups G have
  the same Γ_G::

    sage: G = GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])
    sage: H = GammaG(7, [[1, 4, 2, 6], [-1, 0, 0, -1]])
    sage: [CuspForms(X, 2).hecke_polynomial(2).factor() for X in (G, H)]
    [(x - 1) * (x^2 + x + 1), (x - 1)^3]

- For the groups Γ₀(N), Γ₁(N), Γ_H(N) and Γ(N), the group G is chosen such that the
  Hecke operators are the usual ones. For any other subgroup of SL₂(ℤ) that is given
  without G, there are only the operators T_n for n = 1 modulo N.

- The modular symbols of sign 1 or -1 exist only if G has an element of determinant
  -1. They are faster, so use ``sign=1`` if you only need eigenvalues.

- The weight must be at least two.

- If you take G from the LMFDB, use the option ``lmfdb=True``, which transposes the
  matrices. Suppose that an element of the Galois group maps a basis P, Q of the
  N-torsion points of an elliptic curve to aP + bQ, cP + dQ. In this package, (a, b) and
  (c, d) are the rows of a matrix in G. In the LMFDB they are the columns. This makes no
  difference for X_G if G contains all scalar matrices. Otherwise the curves can be
  different over ℚ. The curve 8.96.3.h.1 of the LMFDB is the first one of these::

    sage: gens = [[1, 0, 0, 5], [1, 0, 0, 7], [3, 4, 0, 3], [5, 4, 0, 5]]
    sage: [GammaG(8, gens, lmfdb=x).hyperelliptic_model() for x in (True, False)]
    [Hyperelliptic Curve over Rational Field defined by y^2 = x^8 - 1,
     Hyperelliptic Curve over Rational Field defined by y^2 + x^4*y = -4]

- For Γ₁(N), the group G consists of the matrices (1, b; 0, d). With the convention of the
  previous paragraph, a rational point of X_G that is not a cusp belongs to an elliptic
  curve E over ℚ with an embedding of μ_N into E. So X_G is the curve that is often called
  X_μ(N), and the curve X₁(N) of elliptic curves with a rational point of order N is the
  curve of ``G.transpose()``. The map (E, P) ↦ (E/⟨P⟩, E[N]/⟨P⟩), where E[N]/⟨P⟩ ≅ μ_N by
  the Weil pairing, is an isomorphism from X₁(N) to X_μ(N) over ℚ, and it changes the
  j-invariant by an isogeny of degree N. For N = 13 the two models are equal, but no
  isomorphism between the two curves preserves j. At a point modulo 79 the two
  j-invariants belong to elliptic curves that are related by an isogeny of degree 13::

    sage: G = GammaG(Gamma1(13)); H = G.transpose()
    sage: [g.list() for g in G.gl2_gens()], [h.list() for h in H.gl2_gens()]
    ([[1, 1, 0, 1], [1, 0, 0, 2]], [[1, 0, 1, 1], [1, 0, 0, 2]])
    sage: G.hyperelliptic_model() == H.hyperelliptic_model(), len(G.conjugators(H))
    (True, 0)
    sage: jG, jH = G.j_map(), H.j_map()
    sage: X = G.hyperelliptic_model().change_ring(GF(79))
    sage: P = [P for P in X.rational_points() if jG(list(P)) != Infinity][0]
    sage: P, jG(list(P)), jH(list(P))
    ((3 : 5 : 1), 11, 39)
    sage: [phi.codomain().j_invariant() for phi in EllipticCurve(GF(79), j=11).isogenies_prime_degree(13)]
    [39]

- For newforms and for equations, the determinants of the elements of G must be all
  units modulo N. The canonical model is not defined for hyperelliptic curves, and its
  equations are not always minimal. There are no equations for curves of genus zero and
  one.

- For the map to the j-line, for Heegner points and for J(ℚ), the genus must be at least
  two. The newforms of analytic rank one must have the trivial character. The method
  ``mordell_weil_subgroup`` tries the Heegner points whose discriminants are at least -400.
  If they are not sufficient, then it raises an error, and you can use the option ``bound``
  to try more of them. If it returns a result, then it is proved that the divisors are
  linearly independent.

- The method ``is_mordell_weil_saturated`` can only prove that a prime number does not
  divide the index. The result ``False`` can take a minute for curves of genus six, because
  ten groups J(𝔽_p) must give no new information.

- The method ``mordell_weil_torsion`` raises an error if the torsion subgroup of J(ℚ) is
  not generated by divisors whose supports consist of cusps, or if this cannot be proved
  with the groups J(𝔽_p). For example, this happens for X₀(33): its torsion subgroup is
  ℤ/10 × ℤ/10, but an element of order two is divisible by two in the groups J(𝔽_p) that
  are used.

- Some methods of Sage make no sense for a general group, for example
  ``new_submodule``. They raise an error.


Tests
-----

The examples in the documentation and in this file::

    $ PYTHONPATH=$PWD sage -t modsym_gl2 README.rst

More tests, which take some minutes and need ``pytest``::

    $ sage -python -m pytest

They compare the results with those of Sage for the groups Γ₀(N), Γ₁(N) and Γ_H(N),
with the trace formula, with the literature, with examples that Assaf computed in Magma,
and with modular curves and newforms in the `LMFDB <https://www.lmfdb.org>`_. The
computations with modular symbols and with Fourier expansions are independent of each
other, and their Hecke operators are compared for many groups. The numbers of points of
the modular curves modulo prime numbers are compared with the traces of Hecke operators.
The divisors on modular curves are compared with the function fields of Sage. The
j-invariants of the points modulo prime numbers are compared with the action of Frobenius
on torsion points of elliptic curves, those of Heegner points with Hilbert class
polynomials, and those of the points of low degree in the LMFDB with the values there.
The maps between modular curves must not change these j-invariants, and they must map
Heegner points to Heegner points. The Atkin–Lehner involutions are compared with those on
modular symbols in Sage and with modular polynomials, and the numbers of points of the
quotients with the traces of Hecke operators on the invariant cusp forms. The degeneracy
maps are compared with the Fourier expansions d f(dτ), with compositions of Atkin–Lehner
involutions and natural maps, and with the dimensions of the old forms in Sage.
The torsion subgroups of Jacobians are compared with the theorems of Mazur and Ogg, and
with the literature. The images of divisors in the groups J(𝔽_p)/ℓJ(𝔽_p) are compared
with the multiples of ℓ in these groups.


Files
-----

``group.py``, ``catalog.py``
    the groups

``ambient.py``, ``subspace.py``, ``space.py``
    spaces of modular symbols

``eigensystem.py``, ``newform.py``
    systems of Hecke eigenvalues, and their newforms

``double_coset.py``
    double cosets and degeneracy maps

``modular_forms.py``
    Fourier expansions

``curve.py``
    equations for modular curves

``j_map.py``
    the map from a modular curve to the j-line

``maps.py``
    maps between modular curves, Atkin–Lehner involutions, degeneracy maps and quotients

``heegner.py``
    Heegner points

``jacobian.py``, ``mordell_weil.py``
    Jacobians of modular curves, modulo prime numbers and over ℚ; the rank of J(ℚ),
    subgroups of finite index, and their saturation

``torsion.py``
    the torsion subgroup of J(ℚ), and its subgroup of cuspidal divisors

``gl2zn.py``, ``coset_table.py``, ``manin_symbols.py``, ``boundary.py``, ``eisenstein.py``
    used by the other files


References
----------

.. [A] E. Assaf, *Computing classical modular forms for arbitrary congruence
   subgroups*, in: Arithmetic Geometry, Number Theory, and Computation, Springer, 2021,
   `arXiv:2002.07212 <https://arxiv.org/abs/2002.07212>`_.

.. [RZ] J. Rouse, D. Zureick-Brown, *Elliptic curves over ℚ and 2-adic images of Galois*,
   Research in Number Theory 1 (2015), `arXiv:1402.5997 <https://arxiv.org/abs/1402.5997>`_.

.. [Z] D. Zywina, *Explicit open images for elliptic curves over ℚ*,
   `arXiv:2206.14959 <https://arxiv.org/abs/2206.14959>`_.


License
-------

GNU General Public License, version 2 or any later version, see the file ``LICENSE``.
The files ``tests/lmfdb.json`` and ``tests/lmfdb_points.json`` contain data from the LMFDB.
Their license is `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_.
