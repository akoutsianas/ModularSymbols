modsym_gl2: modular symbols for subgroups of GL₂(ℤ/N)
======================================================

.. linkall

This is a package for `SageMath <https://www.sagemath.org>`_. Let G be a subgroup
of GL₂(ℤ/N), and let Γ_G be the group of all matrices in SL₂(ℤ) whose reduction
modulo N is in G. The package computes

- the modular symbols of weight k ≥ 2 on Γ_G, with Hecke operators, the
  decomposition into simple parts, and the newforms that belong to these parts;

- Fourier expansions of the modular forms and of the cusp forms on Γ_G;

- equations for the modular curve X_G, also plane models with the birational maps to them,
  its holomorphic differentials in the coordinates of these equations, its map to the
  j-line, the maps X_G → X_H between modular curves, the Atkin–Lehner involutions, the
  degeneracy maps τ ↦ dτ, and the quotients of X_G by groups of automorphisms;

- Heegner points on X_G, the groups J(𝔽_p), where J is the Jacobian of X_G, divisors
  that generate a subgroup of finite index of J(ℚ), the torsion subgroup of J(ℚ), and
  proofs that a prime number does not divide the index of a subgroup;

- the period matrix of the Jacobian of X_G, with any precision, a basis of the homology
  group H₁(X_G, ℤ) and its intersection numbers, the Abel–Jacobi map, which finds relations
  between divisors in J(ℂ), and the maps X_G → E to elliptic curves that are quotients of the
  Jacobian, which give all rational points of X_G if E(ℚ) is finite;

- Jacobi inversion, which finds the effective divisor of degree g in a class of J(ℚ) plus a
  base divisor, with points of any degree, and the points H of J(ℚ) with nH = D;

- the rational functions with given divisors, which prove the relations between divisors and
  the results of Jacobi inversion, and the coordinates of divisor classes in terms of
  generators of a subgroup of J(ℚ);

- local expansions of the holomorphic differentials at points, their p-adic integrals in
  residue discs, the bounds of Chabauty, Coleman and Strassmann for the numbers of rational
  points in residue discs, and the Mordell–Weil sieve;

- the rational points of bounded height of the models of X_G, with ratpoints, the p-adic
  lattice method and the method of Elkies, and their points of bounded relative height over
  number fields of any degree.

Sage itself can work with modular symbols and modular forms for the groups Γ₀(N),
Γ₁(N) and Γ_H(N) only.

The computation of modular symbols follows a paper of Eran Assaf [A]_. The Fourier
expansions are computed without modular symbols, as in a paper of David Zywina
[Z]_.

The section `Use cases`_ combines the methods to answer some typical questions: which
Galois images an elliptic curve can have, what all the rational points of a modular curve
are, which j-invariants the points of degree two have, and how the Jacobians of different
modular curves are related.

.. contents::
   :depth: 1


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

The Cartan subgroups and their normalisers are also defined for composite numbers N. Then
G is the product of the groups for the prime powers that divide N exactly::

    sage: [(N, Gamma_ns_plus(N).genus(), Gamma_sp_plus(N).genus()) for N in (11, 13, 15, 16, 17, 20)]
    [(11, 1, 2), (13, 3, 3), (15, 1, 4), (16, 2, 9), (17, 6, 7), (20, 2, 10)]

A generator can be a matrix, a list of four integers or a list of two rows, and G can also
be a matrix group of Sage. The option ``name`` sets the name that is printed. The level of
G is computed, so N can be any multiple of it::

    sage: B = MatrixGroup([matrix(Zmod(8), 2, m) for m in ([1, 2, 4, 1], [3, 1, 0, 1], [1, 0, 0, 5])])
    sage: GammaG(B)
    Congruence Subgroup Gamma_G(8) with G generated by [[1, 2, 4, 1], [3, 1, 0, 1], [1, 0, 0, 5]]
    sage: GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]], name='Gamma_D10(11)')
    Congruence Subgroup Gamma_D10(11)
    sage: G = GammaG(10, [[[1, 1], [0, 1]], [[1, 0], [5, 1]], [[3, 0], [0, 1]], [[1, 0], [0, 3]]])
    sage: G.level(), G == GammaG(Gamma0(5))
    (5, True)

The level of Γ_G can be smaller than the level of G. Here G is SL₂(ℤ/4), so Γ_G is
SL₂(ℤ)::

    sage: G = GammaG(4, [[1, 1, 0, 1], [1, 0, 1, 1]])
    sage: G.level(), G.sl2_level(), G.index()
    (4, 1, 1)

The elements of Γ_G have determinant one, but G can contain matrices of any determinant.
So ``in`` tests whether a matrix belongs to Γ_G, and ``gl2_contains`` whether it belongs
to G. If the determinant of G is surjective, then the index of G in GL₂(ℤ/N) is the index
of Γ_G in SL₂(ℤ)::

    sage: G = Gamma_ns_plus(13)
    sage: G.gl2_gens()
    [
    [7 4]  [ 1  0]
    [2 7], [ 0 12]
    ]
    sage: G.gl2_contains([0, 2, 1, 0]), [0, 2, 1, 0] in G
    (True, False)
    sage: G.gl2_group().order(), G.gl2_index(), G.index()
    (336, 78, 78)

The Hecke operator T_n is defined if n is prime to N, and if n modulo N is the
determinant of an element of G::

    sage: G = GammaG(8, [[3, 0, 0, 1], [1, 1, 0, 1]])
    sage: G.determinants(), G.has_surjective_determinant()
    ([1, 3], False)
    sage: G.has_determinant(11), G.has_determinant(5)
    (True, False)
    sage: G.element_of_determinant(3)
    [3 0]
    [0 1]

The group Γ_G contains -1 if and only if G does, and ``to_even_subgroup`` adds -1::

    sage: G = GammaG(Gamma1(7))
    sage: G.is_even(), G.to_even_subgroup().is_even()
    (False, True)

The index μ, the numbers ν₂ and ν₃ of elliptic points of orders two and three, the number
ν∞ of cusps, and the genus g = 1 + μ/12 - ν₂/4 - ν₃/3 - ν∞/2::

    sage: G = Gamma_S4(13)
    sage: G.index(), G.nu2(), G.nu3(), G.ncusps(), G.genus()
    (91, 3, 4, 7, 3)
    sage: 1 + G.index()/12 - G.nu2()/4 - G.nu3()/3 - G.ncusps()/2
    3

The cusps and their widths, the representative of the class of a cusp, and an element of
Γ_G that maps a cusp to an equivalent one::

    sage: G.cusps()
    [1, 2, 3, 6, 13/2, 9, Infinity]
    sage: [G.cusp_width(c) for c in G.cusps()]
    [13, 13, 13, 13, 13, 13, 13]
    sage: G.reduce_cusp(5/7)
    3
    sage: g = G.are_equivalent(5/7, 3, trans=True); g
    [ 16 -11]
    [  3  -2]
    sage: g in G, Cusp(5/7).apply(g.matrix().list())
    (True, 3)

If Γ_G does not contain -1, then a cusp can be irregular::

    sage: G = GammaG(Gamma1(4))
    sage: [(c, G.cusp_width(c), G.is_regular_cusp(c)) for c in G.cusps()]
    [(0, 4, True), (1/2, 1, False), (Infinity, 1, True)]

Representatives of the cosets of Γ_G in SL₂(ℤ), the number of the coset of a matrix, and
Γ_G as a group that is defined by permutations of the cosets::

    sage: G = Gamma_ns_plus(7)
    sage: R = G.coset_reps(); len(R)
    21
    sage: [G.coset_index(g) for g in R] == list(range(21))
    True
    sage: P = G.as_permutation_group(); P
    Arithmetic subgroup of index 21
    sage: P.is_congruence(), P.genus()
    (True, 0)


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

The analytic rank of a newform is computed numerically. The label of the newform in the
`LMFDB <https://www.lmfdb.org>`_ is found from the traces of its coefficients, without
access to the internet::

    sage: f.analytic_rank()
    1
    sage: f.lmfdb_label()
    '169.2.a.b'

A space of modular symbols has a sign 0, 1 or -1, a weight k ≥ 2, and a base field. The
sign can be 1 or -1 only if G has an element of determinant -1::

    sage: ModularSymbols(Gamma_ns_plus(13), 4, sign=-1, base_ring=GF(7))
    Modular Symbols space of dimension 18 for Congruence Subgroup Gamma_ns+(13) of weight 4 with sign -1 over Finite Field of size 7
    sage: M.modular_symbols_of_sign(1)
    Modular Symbols space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 1 over Rational Field
    sage: M.modular_symbols_of_weight(4).cuspidal_submodule().dimension()
    36
    sage: M.modular_symbols_of_level(Gamma_ns(13))
    Modular Symbols space of dimension 27 for Congruence Subgroup Gamma_ns(13) of weight 2 with sign 0 over Rational Field

The star involution, the boundary map, whose kernel is the cuspidal subspace, the
Eisenstein subspace, and the decomposition of the whole space into simple parts::

    sage: M.star_involution().matrix().charpoly().factor()
    (x + 1)^3 * (x - 1)^8
    sage: M.boundary_map().kernel() == S
    True
    sage: M.eisenstein_submodule().hecke_polynomial(2).factor()
    (x + 3) * (x^2 - 3*x + 3) * (x^2 + 3*x + 3)
    sage: [(A.dimension(), m, A.is_cuspidal(), A.sign()) for A, m in M.factorization()]
    [(1, 1, False, 0), (2, 1, False, 0), (2, 1, False, 0), (3, 1, True, -1), (3, 1, True, 1)]

The method ``eigenvalue`` does not need the matrix of T_n, so n can be large. In the list
of ``system_of_eigenvalues``, ``None`` stands for the operators T_n that are not defined.
The method ``eigensystem`` returns the system of eigenvalues as an object, and
``dual_eigenvector`` an eigenvector of the transposed Hecke operators::

    sage: S = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
    sage: S.is_simple(), S.hecke_eigenvalue_field('a')
    (True, Number Field in a with defining polynomial x^3 + 2*x^2 - x - 1)
    sage: S.eigenvalue(10007, 'a')
    15*a^2 + 4*a - 146
    sage: S.system_of_eigenvalues(14, 'a')
    [1, a, -a^2 - 2*a, a^2 - 2, a^2 + 2*a - 2, -a - 1, a^2 - 3, -2*a^2 - 3*a + 1,
     a^2 + 3*a - 1, -a + 1, -a^2 - 2*a - 2, a^2 + 3*a, None, -2*a^2 - 2*a + 1]
    sage: E = S.eigensystem(); E.degree(), E.multiplicity(), E.generator()
    (3, 1, [(1, 'T_2')])
    sage: w = S.dual_eigenvector('a')
    sage: S.ambient().hecke_matrix(3) * w == S.eigenvalue(3, 'a') * w
    True

The diamond operators act on an isotypic space by the values of a Dirichlet character.
For Γ₁(13) it has order six, and it is the character of the newform::

    sage: S = ModularSymbols(GammaG(Gamma1(13)), 2, sign=1).cuspidal_submodule()
    sage: S.q_eigenform_character('a')
    Dirichlet character modulo 13 of conductor 13 mapping 2 |--> a
    sage: S.hecke_eigenvalue_field('a')
    Number Field in a with defining polynomial x^2 - x + 1
    sage: f = S.newform(); f
    q + (-zeta6 - 1)*q^2 + (2*zeta6 - 2)*q^3 + zeta6*q^4 + (-2*zeta6 + 1)*q^5 + O(q^6)
    sage: f.character()
    Dirichlet character modulo 13 of conductor 13 mapping 2 |--> zeta6

The level of a newform can be larger than N. It divides ``newform_level_bound()``, and the
Hecke operators T_n with n ≤ ``hecke_bound()`` separate the systems of eigenvalues. For
the following group, Γ_G is the group ±Γ(7)::

    sage: G = GammaG(7, [[1, 0, 0, 3], [-1, 0, 0, -1]])
    sage: G.newform_level_bound(), G.hecke_bound()
    (49, 9)
    sage: S = ModularSymbols(G, 2).cuspidal_submodule()
    sage: for A in S.decomposition():
    ....:     f = A.newform()
    ....:     print(f, f.level(), f.character().conductor())
    q + q^2 - q^4 + O(q^6) 49 1
    q + zeta3*q^2 + (zeta3 + 1)*q^4 + O(q^6) 49 7

Only the dimensions of the parts of the cusp forms that belong to the newforms of each
level are given by the method ``dimension_by_level`` of the space of cusp forms. They add
up to the dimension of the cusp forms, which ``dimension`` computes much faster, with a
formula. By default the levels are found from characteristic polynomials of Hecke
operators, and ``method='newform'`` finds the newform of each part instead::

    sage: CuspForms(G, 2).dimension_by_level(), CuspForms(G, 2).dimension()
    ({49: 3}, 3)
    sage: CuspForms(G, 2).dimension_by_level(method='newform')
    {49: 3}

The methods ``dimension_cusp_forms_by_level`` and ``dimension_cusp_forms`` of the group
give the same numbers.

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

The space of modular forms also contains the Eisenstein series. The dimensions of the
spaces come from a formula with the genus, the cusps and the elliptic points, so
``dimension()`` computes no forms. A modular form in the space is zero if the
coefficients of q⁰, …, q^B of its Fourier expansion are zero, where B is
``sturm_bound()``. The coefficients belong to ``coefficient_field()``::

    sage: M = ModularForms(Gamma_ns_plus(13), 2); M
    Modular Forms space of dimension 8 for Congruence Subgroup Gamma_ns+(13) of weight 2 over Rational Field
    sage: S = M.cuspidal_submodule(); S.dimension()
    3
    sage: S.coefficient_field(), S.period(), S.sturm_bound()
    (Cyclotomic Field of order 13 and degree 12, 13, 13)

The Hecke operators act on the basis of ``q_expansion_basis``. They are computed from the
Fourier expansions, without modular symbols, and they agree with the operators on modular
symbols::

    sage: S.hecke_matrix(2)
    [ 0  1  0]
    [ 1 -1 -1]
    [ 0 -1 -1]
    sage: T = ModularSymbols(Gamma_ns_plus(13), 2, sign=1).cuspidal_submodule()
    sage: S.hecke_polynomial(2) == T.hecke_polynomial(2)
    True

The option ``gamma`` gives the Fourier expansions of f|γ for γ in SL₂(ℤ), that is, the
expansions at the cusp γ(∞). These are the modular forms of weight two on Γ₀(6) at the
cusps ∞ and 0, which have the widths 1 and 6::

    sage: M = ModularForms(GammaG(Gamma0(6)), 2)
    sage: M.q_expansion_basis(8)
    [q^2 - 2*q^3 + 3*q^4 - q^6 + O(q^8),
     q + 5*q^3 - 2*q^4 + 6*q^5 + 4*q^6 + 8*q^7 + O(q^8),
     1 + 24*q^3 + 24*q^6 + O(q^8)]
    sage: M.q_expansion_basis(5, gamma=[0, -1, 1, 0])
    [-1/432 + 1/36*q - 5/36*q^2 + 13/36*q^3 - 17/36*q^4 + O(q^5),
     -7/432 + 1/36*q + 7/36*q^2 - 23/36*q^3 + 19/36*q^4 + O(q^5),
     -1/18 - 4/3*q - 4/3*q^2 - 16/3*q^3 - 4/3*q^4 + O(q^5)]
    sage: M.period([0, -1, 1, 0])
    6

If Γ_G does not contain -1, then there are modular forms of odd weight::

    sage: CuspForms(GammaG(Gamma1(7)), 3).q_expansion_basis(8)
    [q - 3*q^2 + 5*q^4 - 7*q^7 + O(q^8)]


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
[RZ]_. Up to the height 1000 there are no others, see `Rational points of bounded height`_::

    sage: G = Gamma_ns_plus(16)
    sage: j = G.j_map()
    sage: for P in G.rational_points(1000):
    ....:     if j(P) not in cm_j_invariants(QQ):
    ....:         print(P, factor(j(P)))
    (-1/3 : -28/27 : 1) -1 * 2^18 * 3 * 5^3 * 13^3 * 17^-16 * 41^3 * 107^3
    (1/3 : -28/27 : 1) -1 * 2^21 * 3^3 * 5^3 * 7 * 13^3 * 23^3 * 41^3 * 79^-16 * 179^3 * 409^3

The map is j = 1728E₄³/(E₄³ - E₆²), where E₄ and E₆ are the Eisenstein series of weights
four and six. The method ``j.eisenstein_series()`` returns them as rational functions of the
coordinates. The formulas are proved by comparing enough Fourier coefficients.

The curve X_S4(13) is a plane quartic. Its rational points up to the height 1000 are a
point with j = 0, and three points with the j-invariants of Corollary 1.9 of [BC]_: the
elliptic curves over ℚ with these j-invariants have the projective image S₄ modulo 13::

    sage: G = Gamma_S4(13)
    sage: X = G.canonical_model('x,y,z'); X
    Closed subscheme of Projective Space of dimension 2 over Rational Field defined by:
      4*x^4 - 7*x^3*y + 6*x^2*y^2 - 3*x*y^3 - x*y^2*z + 2*y^3*z + 4*x^2*z^2 - 7*x*y*z^2 + 9*y^2*z^2 + 3*x*z^3 + 5*y*z^3 + 3*z^4
    sage: j = G.j_map('x,y,z'); j.degree()
    91
    sage: for P in G.rational_points(1000):
    ....:     print(P, factor(j(P)) if j(P) else 0)
    (-1 : -1 : 1) -1 * 2^12 * 3^-13 * 5^3 * 11 * 13^4
    (-1/2 : -2 : 1) 2^18 * 3^3 * 5^-13 * 13^4 * 61^-13 * 127^3 * 139^3 * 157^3 * 283^3 * 929
    (0 : 1 : 0) 2^4 * 3^-13 * 5 * 13^4 * 17^3
    (1 : 1 : 0) 0

The coordinates are cusp forms, so their Fourier expansions satisfy the equation, and they
give the Fourier expansion of E₄. The cusp infinity has width 13, so the expansions are
power series in q = exp(2πiτ/13)::

    sage: X, T = G.canonical_model('x,y,z', transformation=True)
    sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(40))
    sage: X.defining_polynomials()[0](*f)
    O(q^43)
    sage: E4, E6 = j.eisenstein_series()
    sage: E4.numerator()(*f) / E4.denominator()(*f)
    1 + 240*q^13 + 2160*q^26 + O(q^37)

The number of points modulo a prime number p that does not divide N is p + 1 - a_p, where
a_p is the trace of T_p on the cusp forms of weight two::

    sage: S = CuspForms(G, 2)
    sage: [(X.change_ring(GF(p)).count_points(1)[0], p + 1 - S.hecke_matrix(p).trace()) for p in (3, 5, 7, 11)]
    [(6, 6), (10, 10), (11, 11), (20, 20)]


Holomorphic differentials
-------------------------

The holomorphic differentials on X_G are the forms f dq/q, where f is a cusp form of weight
two. The method ``holomorphic_differentials`` writes them in the coordinates of the model.
On a canonical model with coordinates x₀, …, x_{g-1}, the coordinate xᵢ belongs to the
differential xᵢ x₀² d(x₁/x₀)/C, where C is a cubic form. It is computed from the Fourier
expansions, and the formula is proved. On the plane quartic X_S₄(13), C is a multiple of
∂F/∂z, as in the classical formula L dx/F_y::

    sage: D = G.holomorphic_differentials('x,y,z')
    sage: D.basis()
    [(13*x^3/(-x*y^2 + 2*y^3 + 8*x^2*z - 14*x*y*z + 18*y^2*z + 9*x*z^2 + 15*y*z^2 + 12*z^3)) d(y/x),
     (13*x^2*y/(-x*y^2 + 2*y^3 + 8*x^2*z - 14*x*y*z + 18*y^2*z + 9*x*z^2 + 15*y*z^2 + 12*z^3)) d(y/x),
     (13*x^2*z/(-x*y^2 + 2*y^3 + 8*x^2*z - 14*x*y*z + 18*y^2*z + 9*x*z^2 + 15*y*z^2 + 12*z^3)) d(y/x)]
    sage: F, = D.model().defining_polynomials()
    sage: D.basis()[0].coefficient().denominator() == F.derivative(F.parent().gen(2))
    True

A differential is zero at the points where its linear form is zero. The differential that
vanishes at the rational points (-1 : -1 : 1) and (0 : 1 : 0), and its Fourier expansion::

    sage: w = D([1, 0, 1]); w.polynomial()
    x + z
    sage: w.q_expansion(40) == f[0] + f[2]
    True

On a hyperelliptic model y² + h(x)y = f(x) of genus g, the differentials are P(x) dx/(2y + h(x)),
where P has degree less than g::

    sage: GammaG(Gamma0(37)).holomorphic_differentials().basis()
    [(1/(2*y + 1)) d(x), (x/(2*y + 1)) d(x)]

The Hecke operators act on the differentials, and the decomposition gives the differentials
of each newform. On X_D₁₀(11), the coordinate x₀ is the differential of the newform of
analytic rank one. The differentials of the newforms of rank zero annihilate J(ℚ): their
p-adic integrals vanish on J(ℚ). So they are the differentials for the method of Chabauty and
Coleman, see `Local expansions, p-adic integrals and Chabauty`_::

    sage: H = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: E = H.holomorphic_differentials()
    sage: E.hecke_matrix(2).charpoly().factor()
    (x - 2) * (x - 1) * x * (x + 1) * (x + 2)^2
    sage: for V in E.decomposition():
    ....:     newform = V.newform()
    ....:     print(newform.level(), newform.analytic_rank(), [w.polynomial() for w in V.basis()])
    121 0 [3*x0 - 2*x1 - 2*x3 - 3*x4 + x5]
    121 1 [x0]
    121 0 [x0 + 2*x2 - 3*x4 - x5]
    121 0 [3*x0 + 4*x1 + 6*x2 - 8*x3 - 2*x5]
    11 0 [x1 + x2 + x5, x0 - x1 + x2 + x5]

The matrix ``cusp_forms`` of a map X_G → X_H gives the pullbacks of the differentials. The
pullbacks of the differentials of X_sp⁺(11) to X_D₁₀(11) span the differential x₀ of the
newform 121b and the differential x₀ - 2x₁ of the newform 11a::

    sage: pi = H.map_to(Gamma_sp_plus(11))
    sage: [E(w.vector() * pi.cusp_forms()).polynomial() for w in Gamma_sp_plus(11).holomorphic_differentials().basis()]
    [x0 - x1, -x1]


Plane models
------------

A plane model is a curve in the projective plane that is birational to X_G. It is usually
singular. If X_G is hyperelliptic, then it is the closure of the hyperelliptic model, and if
X_G is a plane quartic, then it is the canonical model. Otherwise the genus g is at least
four. Then three cusp forms project the canonical model, a curve of degree 2g - 2 in
ℙ^{g-1}, to the plane. If they vanish on a divisor of degree d, then the image has degree at
most 2g - 2 - d, with equality if the projection is birational. The divisors consist of
rational points, cusps and Heegner points. For example, X₀(38) has genus four, and the
projection from a rational cusp gives a quintic::

    sage: X = GammaG(Gamma0(38)).plane_model(); X
    Closed subscheme of Projective Space of dimension 2 over Rational Field defined by:
      x^5 - x^4*y + 2*x^3*y^2 + x^2*y^3 + x*y^4 - x^4*z + 2*x^3*y*z - 3*x^2*y^2*z + x^2*y*z^2 + 4*x*y^2*z^2 - 2*x*y*z^3 - y^2*z^3 + x*z^4 + 2*y*z^4 - z^5
    sage: Curve(X).genus()
    4

The curve X_D10(11) of genus six has no rational points, and its plane model is a sextic.
Its singular points are four nodes, which are conjugate over a field of degree four. With
the option ``transformation=True`` you also get the cusp forms that belong to the
coordinates::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: X, T = G.plane_model(transformation=True)
    sage: F, = X.defining_polynomials(); F.degree()
    6
    sage: C = Curve(X); C.genus(), C.singular_subscheme().degree()
    (6, 4)
    sage: f = T * vector(CuspForms(G, 2).q_expansion_basis(70))
    sage: F(*f)
    O(q^80)

The option ``points`` chooses the points. The curve X_ns⁺(17) of genus six has seven
rational points of height at most 10, and the projection from the plane through three of
them gives a model of degree seven::

    sage: G = Gamma_ns_plus(17)
    sage: P = G.rational_points(10); len(P)
    7
    sage: G.plane_model(points=P[:3]).defining_polynomials()[0].degree()
    7

Among the projections whose images have the smallest degree, the method returns one whose
equation has small coefficients. It takes less than a second for X₀(38), and five seconds
for X_ns⁺(19), of genus eight, whose plane model has degree eight.

With the option ``maps=True`` you also get the birational map from the canonical model to
the plane model, and its inverse. The map is given by three linear forms. At the points
where they all vanish, the centres of the projection, its value is the limit of its values
at the nearby points, which we compute with a local parametrization. The inverse is given
by adjoint curves of degree n - 3, where n is the degree of the plane model. They pass
through its singular points, so the inverse can only be applied at the smooth points. For
example, the first of the four rational cusps of X₀(38) is the centre of the projection to
the quintic, and the inverse map gives back all four cusps::

    sage: G = GammaG(Gamma0(38))
    sage: X, phi, psi = G.plane_model(maps=True)
    sage: phi.defining_polynomials()
    (x1 + x2, -x0 + x1, x1 + x2 - x3)
    sage: psi.defining_polynomials()
    (y^2 - y*z + z^2, x*y + z^2, x^2 - 2*x*y + x*z - z^2, x^2 - x*y + y*z - z^2)
    sage: P = G.rational_points(5); P
    [(-1 : -1 : 1 : 0), (1 : 0 : 0 : 0), (1 : 0 : 1 : 0), (1 : 1 : 1 : 0)]
    sage: [phi(Q) for Q in P]
    [(0 : 1 : 1), (0 : 1 : 0), (1 : -1 : 1), (1 : 0 : 1)]
    sage: [psi(phi(Q)) == Q for Q in P]
    [True, True, True, True]

The inverse takes little time on top of the plane model: 0.3 seconds for X_ns⁺(19), whose
plane model takes five seconds.

At the singular points of the plane model the inverse is not defined. There the method
``inverse_image`` of the first map gives the points of the canonical model that are mapped
to a point, as closed points, and the method ``rational_preimages`` gives the rational
ones. For example, two of the four rational cusps of X₀(51) are mapped to singular points
of its plane sextic, and ``rational_preimages`` gives them back::

    sage: G = GammaG(Gamma0(51))
    sage: X, phi, psi = G.plane_model(maps=True)
    sage: P = G.rational_points(5); P
    [(0 : 0 : 0 : 1 : 0), (0 : 0 : 1 : 1 : 0), (1 : 1 : -1 : 1 : 0), (1 : 1 : 2 : 1 : 0)]
    sage: Q = [phi(R) for R in P]; Q
    [(0 : 1 : 0), (1 : 1 : 0), (0 : 2 : 1), (1 : 0 : 0)]
    sage: [Curve(X).is_singular(R) for R in Q]
    [True, False, False, True]
    sage: [phi.rational_preimages(R) == [S] for R, S in zip(Q, P)]
    [True, True, True, True]

Every rational point of the canonical model is mapped to a rational point of the plane
model. So the rational points of the canonical model are the rational preimages of the
rational points of the plane model. For example, the plane model of X_ns⁺(17) has nine
rational points of height at most 10, and they give back the seven rational points of
X_ns⁺(17). Two of the nine are a triple point and a node, and no rational point is mapped
to them: the points above them are conjugate over fields of degree three and two::

    sage: from modsym_gl2.points import rational_points
    sage: G = Gamma_ns_plus(17)
    sage: X, phi, psi = G.plane_model(maps=True)
    sage: Q = rational_points(X, 10); len(Q)
    9
    sage: sorted(R for T in Q for R in phi.rational_preimages(T)) == sorted(G.rational_points(10))
    True
    sage: S = Curve(X).singular_points(); S
    [(-1 : 1 : 1), (0 : 1 : 0)]
    sage: [Curve(X).multiplicity(R) for R in S]
    [3, 2]
    sage: [phi.rational_preimages(R) for R in S]
    [[], []]
    sage: [[R.degree() for R in phi.inverse_image(T)] for T in S]
    [[3], [2]]


Heegner points
--------------

The Heegner points of discriminant D are the points of X_G that belong to elliptic curves
with complex multiplication by the imaginary quadratic order of discriminant D. If the
class number of the order is one, and 13 is inert in the quadratic field, then they give
rational points of X_ns⁺(13)::

    sage: G = Gamma_ns_plus(13)
    sage: for D in (-7, -8, -11, -19, -28, -67, -163):
    ....:     print(D, G.heegner_points(D))
    -7 [(1 : 1 : 0)]
    -8 [(0 : 1 : 0)]
    -11 [(0 : 1 : 1)]
    -19 [(0 : 0 : 1)]
    -28 [(-1 : 1 : 0)]
    -67 [(1 : 0 : 0)]
    -163 [(2/3 : 1 : 1)]

The method returns the closed points of degree at most 2h, where h is the class number. A
closed point consists of a point with coordinates in a number field and of its conjugates.
The coordinates belong to the model of ``canonical_model``, or of ``hyperelliptic_model``
if the curve is hyperelliptic::

    sage: Q, = G.heegner_points(-20); Q
    {(a - 1 : a - 1 : 1) | a^2 - a - 1 = 0}
    sage: Q.degree(), Q.field(), Q.discriminant()
    (2, Number Field in a with defining polynomial x^2 - x - 1, -20)
    sage: Q.coordinates(), Q.curve() == G.canonical_model()
    ((a - 1, a - 1, 1), True)
    sage: j = G.j_map(); j(Q.coordinates())
    565760*a + 349120
    sage: j(Q.coordinates()).minpoly() == hilbert_class_polynomial(-20)
    True

The class ``HeegnerPoints`` gives all closed points that consist of Heegner points, and the
closed points that consist of cusps. The degrees of the closed points of discriminant -7
add up to the index 78, because the class number is one. The six cusps form one closed
point, whose field is the real subfield of ℚ(ζ₁₃)::

    sage: from modsym_gl2.heegner import HeegnerPoints
    sage: H = HeegnerPoints(G)
    sage: H.degrees(-7)
    [1, 7, 14, 14, 14, 14, 14]
    sage: P = H.closed_point(-7, 1); P.degree(), P.field().discriminant().factor()
    (7, -1 * 7^3 * 13^6)
    sage: [(P.degree(), P.field().discriminant().factor()) for P in H.cusps()]
    [(6, 13^5)]
    sage: [(P.degree(), P.discriminant()) for P in H.points(30, max_degree=2)]
    [(1, -7), (1, -8), (1, -11), (1, -19), (1, -28), (2, -3), (2, -15), (2, -20), (2, -24)]


Jacobians
---------

Let J be the Jacobian of X_G. It is isogenous to a product of abelian varieties A_f^m,
one for each Galois orbit of newforms f that belong to X_G, where m is the multiplicity
of f. The dimension of A_f is the degree of the field K_f of the coefficients of f, and the
analytic rank of J is the sum of the numbers m·[K_f:ℚ]·r_f, where r_f is the analytic
rank of f. If the analytic ranks of the newforms are zero or one, and if the newforms of
analytic rank one have the trivial character, then the rank of J(ℚ) is known, and Heegner
points generate a subgroup of finite index. This is the modular curve X_{D₁₀}(11) of
`arXiv:2501.17602 <https://arxiv.org/abs/2501.17602>`_, its genus is six. Its cusp forms
belong to four newforms of level 121, and to the newform of level 11, which occurs twice.
One of them has analytic rank one::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: S = ModularSymbols(G, 2, sign=1).cuspidal_submodule()
    sage: for A in S.decomposition():
    ....:     f = A.newform()
    ....:     print(A.dimension(), f.level(), f.analytic_rank(), f)
    1 121 0 q - q^2 + 2*q^3 - q^4 + q^5 + O(q^6)
    1 121 1 q - q^3 - 2*q^4 - 3*q^5 + O(q^6)
    1 121 0 q + q^2 + 2*q^3 - q^4 + q^5 + O(q^6)
    1 121 0 q + 2*q^2 - q^3 + 2*q^4 + q^5 + O(q^6)
    2 11 0 q - 2*q^2 - q^3 + 2*q^4 + q^5 + O(q^6)

The method ``jacobian_decomposition`` gives this information as a table, with one line
for each factor A_f^m, and with the labels of the newforms in the LMFDB. The option
``labels=False`` leaves out the labels; computing them can take a minute if the
characters of the newforms have large orders, because the newforms of the LMFDB with the
same character are computed::

    sage: J = G.jacobian_decomposition(); J
    Decomposition of the Jacobian up to isogeny:
      newform    level  character  dimension  multiplicity  analytic rank
      11.2.a.a      11  trivial            1             2              0
      121.2.a.a    121  trivial            1             1              0
      121.2.a.b    121  trivial            1             1              1
      121.2.a.c    121  trivial            1             1              0
      121.2.a.d    121  trivial            1             1              0
    sage: J.dimension(), J.analytic_rank()
    (6, 1)
    sage: J[2].newform(), J[2].modular_symbols().dimension()
    (q - q^3 - 2*q^4 - 3*q^5 + O(q^6), 1)

The rank of J(ℚ) and a subgroup of finite index::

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

The method ``multiple_of_order`` returns the greatest common divisor of the orders of
some groups J(𝔽_p), for p = 2 of their odd parts. Here it is 25, so the torsion subgroup
is the group of rational cuspidal divisor classes::

    sage: from modsym_gl2.torsion import TorsionSubgroup, two_torsion_rank
    sage: TorsionSubgroup(G).multiple_of_order()
    25
    sage: [n for n, D in G.rational_cuspidal_divisor_class_group()]
    [5, 5]

For a hyperelliptic curve, the elements of order two are computed from the Weierstrass
points. The torsion subgroup of the Jacobian of X_sp⁺(11) is ℤ/5::

    sage: two_torsion_rank(Gamma_sp_plus(11).hyperelliptic_model())
    0
    sage: Gamma_sp_plus(11).mordell_weil_torsion()
    [(5, 5*(1 : -1 : 0) - {(-a^4 + 4*a^2 - 1 : 3*a^4 + 3*a^3 - 13*a^2 - 8*a + 1 : 1) | a^5 - a^4 - 4*a^3 + 3*a^2 + 3*a - 1 = 0})]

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

Points that were found by a search can be used instead of Heegner points, with the option
``points``. The first point of smallest degree is the base point Q, and the divisors are
(d_Q·P - d_P·Q)/g, where d_P is the degree of P and g is the greatest common divisor of
d_P and d_Q. The Heegner points are tried after them, unless ``bound=0``. The modular curve X_ns⁺(13) has seven rational points, and the rank of
the Jacobian is three::

    sage: G13 = Gamma_ns_plus(13)
    sage: points = G13.rational_points(10); points
    [(-1 : 1 : 0), (0 : 0 : 1), (0 : 1 : 0), (0 : 1 : 1), (2/3 : 1 : 1), (1 : 0 : 0), (1 : 1 : 0)]
    sage: L = G13.mordell_weil_subgroup(points=points, bound=0); L
    [(0 : 0 : 1) - (-1 : 1 : 0), (0 : 1 : 0) - (-1 : 1 : 0), (0 : 1 : 1) - (-1 : 1 : 0)]
    sage: G13.is_mordell_weil_saturated(3, L)
    True

The rank of J(ℚ) is computed only if the analytic ranks are at most one, and if the
newforms of analytic rank one have the trivial character. Otherwise an upper bound for the
rank, for example from a descent, can be given with the option ``rank`` of
``mordell_weil_subgroup`` and ``is_mordell_weil_saturated``. If there are as many linearly
independent divisors as this bound, then the rank is equal to it::

    sage: G13.mordell_weil_subgroup(points=points, bound=0, rank=3) == L
    True


Jacobians modulo prime numbers
------------------------------

Let p be an odd prime number that does not divide N. The methods for J(ℚ) use the groups
J(𝔽_p), which can also be used directly. Their orders are computed with the Hecke
operators: the characteristic polynomial of Frobenius is the product of the polynomials
x² - a_p(f) x + p χ_f(p), where f runs through the eigenforms of weight two, and χ_f is the
character of f. Here the eigenforms are those of the newforms above::

    sage: from modsym_gl2.jacobian import JacobianModP, frobenius_polynomial, jacobian_order
    sage: frobenius_polynomial(G, 3).factor()
    (x^2 - 2*x + 3)^2 * (x^2 + x + 3)^4
    sage: [jacobian_order(G, p).factor() for p in (3, 5, 7)]
    [2^2 * 5^4, 3^2 * 5^5, 2^8 * 3^2 * 5^3]

The group J(𝔽_p) itself is computed with the algorithm of Khuri-Makdisi [KM]_. The method
``divisor_class`` returns the class of a divisor of degree zero, and ``point_class`` the
class of P - dc, where P is a closed point of degree d, and c is a fixed point of the curve
modulo p. The divisor E above and the two generators of the torsion subgroup have order
five in J(𝔽₃)::

    sage: J = JacobianModP(G, 3); J.order()
    2500
    sage: x = J.divisor_class(E); J.element_order(x)
    5
    sage: [J.element_order(J.divisor_class(D)) for n, D in T]
    [5, 5]
    sage: y = J.divisor_class([(1, P3), (-1, P4)])
    sage: J.add(J.point_class(P4), y) == J.point_class(P3)
    True
    sage: J.add(x, J.negative(x)) == J.zero(), J.multiple(5, x) == J.zero()
    (True, True)

The class ``MordellWeilGroup`` has the methods that are used by ``mordell_weil_rank``,
``mordell_weil_subgroup`` and ``is_mordell_weil_saturated``. It can also prove that some
divisors are linearly independent. The result ``False`` means that they are probably
dependent; here the rank is one::

    sage: from modsym_gl2.mordell_weil import MordellWeilGroup
    sage: W = MordellWeilGroup(G)
    sage: W.is_independent([E]), W.is_independent([E, [(1, P3), (-1, P4)]])
    (True, False)


Local expansions, p-adic integrals and Chabauty
-----------------------------------------------

Let P be a point of the model, with coordinates in a number field, a finite field or a
p-adic field. The method ``local_parameter`` returns a local parameter t at P: the quotient
of two coordinates, minus its value at P. The method ``expansion`` returns the power series
a(t) such that a differential is a(t) dt. If P has coordinates in a finite field of
characteristic p, then it is the expansion of the reduction of the differential modulo p.
The differential x₀ of the newform of rank one vanishes at the Heegner point of
discriminant -7::

    sage: D = G.holomorphic_differentials()
    sage: P, = G.heegner_points(-7); P
    {(0 : -a - 3 : -1 : 0 : a + 4 : 1) | a^2 - a - 19 = 0}
    sage: D.local_parameter(P)
    x0/x5
    sage: w = D([1, 0, 0, 0, 0, 0]); w.polynomial()
    x0
    sage: w.expansion(P, 3)
    (-1/14*a + 5/14)*t + (-12/343*a + 213/1372)*t^2 + O(t^3)

The method ``rank_zero_subspace`` returns the subspace of the differentials of the newforms of
analytic rank zero, which annihilate J(ℚ). Let p be an odd prime number that does not
divide N, such that the model has good reduction at p. For every point P̄ of the reduction
of the model with coordinates in 𝔽_p, the method ``vanishing_orders`` returns the smallest
order n at P̄ of the reductions of the differentials. If n < p - 2, then at most n + 1
rational points reduce to P̄, by the theorem of Coleman [C]_, see also [MP]_. The method
``chabauty_bounds`` returns these bounds. Modulo 7, every residue disc contains at most one
rational point, so X_D₁₀(11) has at most ten rational points::

    sage: W = D.rank_zero_subspace(); W.dimension()
    5
    sage: bounds = W.chabauty_bounds(7)
    sage: len(bounds), set(bounds.values())
    (10, {1})

The differential of a single newform can vanish to a higher order. The method ``span``
returns the subspace that is spanned by some differentials::

    sage: v = D.decomposition()[3].basis()[0]; v.polynomial()
    3*x0 + 4*x1 + 6*x2 - 8*x3 - 2*x5
    sage: D.span([v]).vanishing_orders(5)
    {(1, 0, 0, 2, 2, 1): 5,
     (2, 0, 0, 3, 3, 1): 5,
     (3, 3, 3, 1, 0, 0): 0,
     (4, 4, 2, 1, 0, 0): 0}

The method ``tiny_integrals`` returns the p-adic integrals of the differentials of the basis
between two points in the same residue disc. The points can have rational or p-adic
coordinates, and ``reduction`` returns their reductions modulo p. Two rational points of
X_ns⁺(17)::

    sage: S = Gamma_ns_plus(17).holomorphic_differentials()
    sage: P1, P2 = [-2, 4, 2, 3, 6, 5], [-1, -1, 1, 0, 0, 1]
    sage: S.reduction(P1, 3), S.reduction(P2, 3)
    ((2, 2, 1, 0, 0, 1), (2, 2, 1, 0, 0, 1))
    sage: S.tiny_integrals(P1, P2, 3, 5)
    (2*3 + 3^2 + O(3^5), 2*3 + 3^2 + 3^3 + 2*3^4 + O(3^5), 3 + 2*3^2 + 3^4 + O(3^5), 3^2 + 2*3^4 + O(3^5), 3^2 + O(3^5), 3 + 2*3^3 + 2*3^4 + O(3^5))

For a point of degree d, the method ``expansion_matrix`` gives the matrix of the criterion of
Siksek [S]_ for symmetric powers. The Heegner point P of discriminant -7 has coordinates in
ℚ(√77), and its reduction modulo 3 consists of two conjugate points over 𝔽₉. The matrix of
the values of the differentials of rank zero at these points has rank two. So, under the
conditions of [S]_, P is the only point of degree two in its residue class modulo 3::

    sage: K = P.field(); F = K.residue_field(K.prime_above(3))
    sage: Q = [F(c) for c in P.coordinates()]
    sage: M = W.expansion_matrix(Q, 1).augment(W.expansion_matrix([c^3 for c in Q], 1))
    sage: M.rank()
    2


Strassmann bounds and the Mordell–Weil sieve
--------------------------------------------

The method ``integrals_in_disc`` returns the integrals of the differentials of the basis
from a point P to the points of its residue disc modulo p, as power series in the local
parameter t at P. Let t = pz, and consider the integrals of the differentials of a subspace
whose coefficients are p-adic integers, as power series in z. The method ``disc_bound``
returns the smallest degree n of their reductions modulo p. If the differentials annihilate
J(ℚ), then at most n rational points reduce to the reduction of P, by the theorem of
Strassmann. This bound is at most the bound of ``chabauty_bounds``, and it is also finite
if the order of vanishing is at least p - 2. The point P can be given by its reduction,
with coordinates in 𝔽_p. The differential v above vanishes to the order five at two points
modulo 5, so Coleman's bound is infinite there, but at most one rational point reduces to
each of them::

    sage: [D.span([v]).disc_bound([GF(5)(c) for c in P]) for P in [(1, 0, 0, 2, 2, 1), (2, 0, 0, 3, 3, 1)]]
    [1, 1]

The method ``zeros_in_disc`` returns the zeros of such an integral in the residue disc of a
rational point P, with p-adic coordinates. The first zero is P, and every other rational
point of the disc is one of them.

Let H be the subgroup of J(ℚ) that is generated by the divisors of ``mordell_weil_subgroup``
and by the rational cuspidal divisors, let M be a product of prime numbers ℓ for which
``is_mordell_weil_saturated`` is ``True``, let D₀ be a closed point of degree d, and let
ι(P) be the class of dP - D₀. If P is a rational point, then ι(P) ∈ J(ℚ), and its image in
J(ℚ)/MJ(ℚ) = H/MH reduces to ι(P̄) + MJ(𝔽_q) for every prime number q of good reduction.
The method ``mordell_weil_sieve`` computes the elements of H/MH that satisfy these
conditions for the odd prime numbers q < 50, as in the paper of Bruin and Stoll [BS]_. The
points P̄ modulo some prime numbers can be restricted. If no element remains, then no
rational point satisfies the conditions. For X_D₁₀(11), no element remains modulo M = 3, so
X_D₁₀(11) has no rational points::

    sage: G.mordell_weil_sieve()  # long time
    (3, [])

The method ``chabauty`` uses both. For every point P̄ modulo p, it returns the number of
known rational points that reduce to P̄, and the bound of ``disc_bound``, or zero if the
sieve proves that no rational point reduces to P̄. The curve X_sp⁺(11) has six rational
points with small coordinates. Modulo 5, two residue discs contain none of them, and the
sieve shows that they contain no rational points. So these six points are all rational
points of X_sp⁺(11)::

    sage: V = Gamma_sp_plus(11).holomorphic_differentials().rank_zero_subspace()
    sage: points = [[1, 0, 0], [1, -1, 0], [0, 0], [0, -1], [1, -1], [1, -3]]
    sage: bounds = V.chabauty(5, points); bounds
    {(0, 0, 1): (1, 1),
     (0, 4, 1): (1, 1),
     (1, 0, 0): (1, 1),
     (1, 2, 1): (1, 1),
     (1, 4, 0): (1, 1),
     (1, 4, 1): (1, 1),
     (4, 1, 1): (0, 0),
     (4, 4, 1): (0, 0)}
    sage: all(k == n for k, n in bounds.values())
    True

For hyperelliptic curves, it can often not be proved that 2 does not divide the index of
H, see ``is_mordell_weil_saturated``; then the sieve does not use ℓ = 2.


Rational points of bounded height
---------------------------------

The method ``rational_points`` returns the rational points of the model whose height is at
most a bound B. The height of a point of the canonical model is the largest absolute value of
its coordinates, when they are coprime integers. The height of a point of a hyperelliptic
model is the height max(|a|, b) of its x-coordinate a/b, and the points at infinity have the
height one, as in ratpoints [St]_ and Magma. There are three algorithms, and their results are
proven:

- ``'ratpoints'``, the default for hyperelliptic models: the program ratpoints of Stoll, which
  is a part of PARI. Its running time is about B².

- ``'padic'``, the default for canonical models: the p-adic lattice method. The integral
  coordinates of the points that reduce to a point modulo p, or to a residue disc modulo pᵉ,
  form a lattice of rank n + 1 in ℤⁿ⁺¹, and LLL and the enumeration of Fincke and Pohst find
  its short vectors. For a curve in ℙⁿ, the running time is about B^(2/n).

- ``'elkies'``: the method of Elkies [El]_ with the real place. Tubes around arcs cover the
  real locus, except for small boxes around the real singular points, whose points are
  enumerated directly; interval arithmetic and the contraction mapping theorem prove that the
  tubes and the boxes contain the whole real locus. The points near a short arc lie in a
  lattice, as above. The running time is about B^(2/n), too, but with a larger constant; it is
  an independent check of the p-adic method.

The algorithm ``'sieve'`` is the function ``sieve`` of Sage, which ``X.rational_points(bound=B)``
uses; its running time is about B². The curve X_D₁₀(11) has no rational points up to the
height 10⁴, in agreement with the Mordell–Weil sieve::

    sage: G.rational_points(10^4)
    []

The canonical model of X_ns⁺(17) is a curve of genus six in ℙ⁵. Its rational points up to the
height 10⁴ are seven points with complex multiplication, by the orders of class number one in
which 17 is inert::

    sage: H = Gamma_ns_plus(17)
    sage: points = H.rational_points(10^4); points
    [(-1 : -1 : 1 : 0 : 0 : 1),
     (-1 : 0 : 1 : 0 : 0 : 0),
     (-2/3 : -1 : 4/3 : -1/3 : 1/3 : 1),
     (-1/2 : 0 : -1/2 : 1 : 0 : 0),
     (-2/5 : 4/5 : 2/5 : 3/5 : 6/5 : 1),
     (0 : 0 : 0 : 1 : 0 : 0),
     (0 : 0 : 0 : 1 : 0 : 1)]
    sage: j = H.j_map()
    sage: [EllipticCurve(j=j(P)).cm_discriminant() for P in points]
    [-27, -7, -163, -28, -3, -11, -12]
    sage: H.rational_points(1000, algorithm='elkies') == H.rational_points(1000)  # long time
    True

The function ``rational_points`` of the module ``points.py`` takes any hyperelliptic curve
over ℚ, and any curve in a projective space over ℚ, also a reducible or singular one. The p-adic
method accepts every curve and every prime number: modulo 17 the curve u⁴ + v⁴ = 17w⁴ is the
union of four lines v = a u, and the points modulo 17 are still found. The method of Elkies
accepts every reduced curve; around the real singular points it enumerates the points in small
boxes, and the two real points where the line and the conic below cross are not rational::

    sage: from modsym_gl2.points import rational_points
    sage: R.<u, v, w> = QQ[]
    sage: C = Curve(u^4 + v^4 - 17*w^4)
    sage: points = rational_points(C, 100, algorithm='elkies'); points
    [(-2 : -1 : 1),
     (-2 : 1 : 1),
     (-1 : -2 : 1),
     (-1 : 2 : 1),
     (1 : -2 : 1),
     (1 : 2 : 1),
     (2 : -1 : 1),
     (2 : 1 : 1)]
    sage: rational_points(C, 100, primes=[17]) == points
    True
    sage: D = Curve((u - w)*(u^2 + v^2 - 3*w^2))
    sage: rational_points(D, 100, algorithm='elkies') == rational_points(D, 100)
    True

Points over number fields
~~~~~~~~~~~~~~~~~~~~~~~~~

With the option ``field=K``, the p-adic method returns the points with coordinates in a number
field K of any degree d whose relative height is at most B. The relative height of a point
P = (x₀ : ⋯ : xₙ) is

    H_K(P) = ∏_v max_i |x_i|_v^(n_v) / N(𝔟),

where v runs through the infinite places of K, n_v is 1 for the real and 2 for the complex
places, and 𝔟 is the ideal generated by the coordinates. It is the d-th power of the absolute
height, so a rational point of height h has the relative height hᵈ. The integral coordinates
of the points form lattices of rank d(n + 1), one for each ideal class, each cell of a
fundamental domain of the units, and each residue class modulo some unramified prime ideals
of degree one. The class group is proven, unless ``proof=False``.

The quadratic points of X_D₁₀(11) in `Points of degree two and their j-invariants`_ lie over
five quadratic fields. Over ℚ(√-11) there are two cusps of relative height 3. Over ℚ(√77)
there are two pairs of conjugate points, of relative heights about 8.9 and 23, which belong to
the orders of discriminants -7 and -28. Over ℚ(i) there is no point of relative height at most
5::

    sage: K.<a> = QuadraticField(-11)
    sage: G.rational_points(5, field=K)
    [(-1/6*a + 1/6 : -1/6*a + 1/6 : 1/6*a + 5/6 : 1 : 0 : 0),
     (1/6*a + 1/6 : 1/6*a + 1/6 : -1/6*a + 5/6 : 1 : 0 : 0)]
    sage: K.<a> = QuadraticField(77)
    sage: jG = G.j_map()
    sage: [jG(P) for P in G.rational_points(25, field=K)]
    [16581375, -3375, 16581375, -3375]
    sage: G.rational_points(5, field=QuadraticField(-1, 'i'))
    []

The algorithm ``'sieve'`` is the enumeration of the points of bounded height of the projective
space over K in Sage, which is the method of Krumm [Kr]_. The results agree, and the p-adic
method is much faster for larger bounds: for the curve y² + y = x³ - x over ℚ(i) and the bound
25, it takes less than a second, and the sieve about 40 seconds::

    sage: K.<i> = QuadraticField(-1)
    sage: E = Curve(v^2*w + v*w^2 - u^3 + u*w^2)
    sage: rational_points(E, 5, field=K) == rational_points(E, 5, field=K, algorithm='sieve')
    True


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

The map can be evaluated at points whose coordinates are in a number field, and at closed
points: the Heegner points of discriminant -8 map to (1 : 0 : 0). The method
``cusp_forms`` returns the matrix of the pullback of differentials: the two cusp forms that
belong to the coordinates of X_sp⁺(11) pull back to x₀ - x₁ and -x₁::

    sage: pi(P4)
    (1 : 0 : 0)
    sage: pi.cusp_forms()
    [ 1 -1  0  0  0  0]
    [ 0 -1  0  0  0  0]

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

The method ``normalizer`` returns the normaliser of G in GL₂(ℤ/N). Here it is the
normaliser of the split Cartan subgroup, and G has index two in it::

    sage: G.normalizer() == Gamma_sp_plus(11)
    True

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

The method ``matrix`` returns a matrix W of determinant Q such that w_Q(τ) = Wτ, and
``cusp_forms`` the pullback of differentials. The pullback has the eigenvalues 1 and -1, so
the quotient X₀(37)/w₃₇ has genus one, and ``quotient_map`` cannot compute it::

    sage: w.matrix()
    [ 0 -1]
    [37  0]
    sage: w.cusp_forms()
    [-1  0]
    [ 1  1]

In ``quotient_map``, the number Q stands for w_Q. The quotient X₀⁺(67) = X₀(67)/w₆₇ has
genus two. The inverse images of its rational points are points of degree at most two on
X₀(67)::

    sage: G = GammaG(Gamma0(67))
    sage: pi = G.quotient_map([67])
    sage: pi.automorphisms()
    (Atkin-Lehner involution w_67 of the modular curve of Congruence Subgroup Gamma0(67),)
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


Period matrices
---------------

Let ω₁, …, ω_g be the basis of ``holomorphic_differentials``, and let γ₁, …, γ_2g be a basis
of the homology group H₁(X_G, ℤ). The period matrix has the integral of ω_i over γ_j in row i
and column j, and its columns generate a lattice Λ with J(ℂ) = ℂ^g/Λ. The precision is given
in bits, and the option ``cycles=True`` returns also the basis of H₁(X_G, ℤ), which consists
of cuspidal modular symbols. For the curve X_{D₁₀}(11) of genus six::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: P, gamma = G.period_matrix(100, cycles=True)
    sage: P.dimensions(), P.base_ring()
    ((6, 12), Complex Field with 100 bits of precision)
    sage: len(gamma), gamma[0]
    (12, (-7,3;2,-1))

The first differential belongs to the newform of the elliptic curve 121b1. So its periods,
which are the first row of the matrix, lie in a lattice of rank two. We compute their
coordinates in the basis of the period lattice of 121b1. They are integers up to rounding
errors, and the elementary divisors 1, 1 show that the periods generate the whole lattice::

    sage: G.holomorphic_differentials().basis()[0].q_expansion(6)
    q - q^3 - 2*q^4 - 3*q^5 + O(q^6)
    sage: w1, w2 = EllipticCurve('121b1').period_lattice().basis(prec=100)
    sage: A = matrix([[w1.real(), w2.real()], [w1.imag(), w2.imag()]])
    sage: X = matrix([A.solve_right(vector([z.real(), z.imag()])) for z in P.row(0)])
    sage: Y = X.apply_map(lambda a: a.round()); Y.transpose()
    [ 0  1  1  0  1 -2  0  0  0  0  1  0]
    [ 0 -2 -2  0 -2  4  1 -1  1  0 -1  0]
    sage: max(abs(a) for a in (X - Y).list()) < 1e-25
    True
    sage: Y.elementary_divisors()[:3]
    [1, 1, 0]

The Hecke operator T₂ acts on the differentials by a matrix H, and on H₁(X_G, ℤ) by an
integral matrix B. The integral of T₂ω over γ equals the integral of ω over T₂γ, so
H P = P Bᵗ, where Bᵗ is the transpose of B. This tests the whole matrix::

    sage: H = G.holomorphic_differentials().hecke_matrix(2)
    sage: C = matrix([c.element() for c in gamma])
    sage: B = C.solve_left(C * gamma[0].parent().hecke_matrix(2)); B.denominator()
    1
    sage: max(abs(a) for a in (H * P - P * B.transpose()).list()) < 1e-25
    True

The function ``intersection_matrix`` returns the intersection numbers of the cycles. With
them, the bilinear relations of Riemann hold, for example P E⁻¹ Pᵗ = 0::

    sage: from modsym_gl2.periods import intersection_matrix
    sage: E = intersection_matrix(G); E.det(), E.is_skew_symmetric()
    (1, True)
    sage: max(abs(a) for a in (P * E.inverse() * P.transpose()).list()) < 1e-25
    True

The error of each entry is about 2^-prec, where prec is the precision. This is not proved,
since the number of terms of the Fourier expansions is chosen with an estimate of the size
of the coefficients. The genus must be at least two.


Abel–Jacobi map
---------------

The Abel–Jacobi map sends a divisor D = Σ n_P P on X_G to Σ n_P ∫ (ω₁, …, ω_g), where each
integral goes from the cusp ∞ to P. The result depends on the paths only up to the lattice
Λ of the period matrix, so it is a point of J(ℂ) = ℂ^g/Λ. If D has degree zero, then by the
theorem of Abel and Jacobi this point is zero exactly when D is the divisor of a rational
function. The points of D can be points of the model, given by their coordinates, as points
over number fields or as closed points, and also cusps and points τ of the upper half plane.
The method ``coordinates`` returns the coordinates of the image in the basis of Λ, between
-1/2 and 1/2, and the method ``relations`` finds the integral relations between the images of
several divisors with LLL.

For the curve X_{D₁₀}(11), the torsion subgroup of J(ℚ) is ℤ/5 × ℤ/5, and the divisor of
``mordell_weil_subgroup`` has infinite order. The relations show both facts::

    sage: AJ = G.abel_jacobi_map(); AJ.precision()
    53
    sage: T = G.mordell_weil_torsion(); [n for n, D in T]
    [5, 5]
    sage: E, = G.mordell_weil_subgroup()
    sage: AJ.relations([E] + [D for n, D in T])
    [0 5 0]
    [0 0 5]

The curve X₀(43) has the rational point (-3/2 : 1 : 1) with complex multiplication by the
order of discriminant -43. It is the image of the Heegner point τ = (-43 + √-43)/86, and the
two have the same image in ℂ³. The difference of the two cusps has order seven, as the
theorem of Ogg says::

    sage: AJ43 = GammaG(Gamma0(43)).abel_jacobi_map()
    sage: K.<a> = QuadraticField(-43)
    sage: AJ43([-3/2, 1, 1])  # abs tol 1e-14
    (0.279122294899629, -0.661051970599489, -0.00353729297021970)
    sage: AJ43((-43 + a) / 86)  # abs tol 1e-14
    (0.279122294899629, -0.661051970599489, -0.00353729297021970)
    sage: x = AJ43.coordinates([(1, Cusp(0)), (-1, Cusp(oo))]); 7 * x  # abs tol 1e-12
    (0.0, -1.0, 0.0, 1.0, 0.0, 2.0)
    sage: AJ43.relations([[(1, Cusp(0)), (-1, Cusp(oo))]])
    [7]

The images have an error of about 2^-prec, where prec is the precision in bits; the default is
53. As for the period matrices, this is not proved. The genus must be at least two.


Maps to elliptic curves
-----------------------

Let ω be a holomorphic differential whose periods generate a lattice L of rank two, for
example f dq/q for a newform f with rational coefficients. Then ℂ/L is an elliptic curve E
over ℚ, a quotient of the Jacobian. If P₀ is a rational point of X_G, then the map
P ↦ ∫ ω, from P₀ to P, modulo L, is a morphism φ: X_G → E over ℚ. The method
``elliptic_curve_map`` returns it, with the minimal model of E as its codomain. The base
point is the cusp ∞ by default. Like the maps between modular curves, φ is given by forms
(U : V : W) in the coordinates of the model. It can be evaluated at points over number fields
and at closed points, and it computes inverse images.

The Jacobian of X_sp⁺(11) is isogenous to the product of two elliptic curves, of the
conductors 11 and 121. Their newforms belong to the differentials (1 + x) dx/(2y + h) and
(1 - x) dx/(2y + h) of the model y² + h y = f::

    sage: H = Gamma_sp_plus(11)
    sage: for V in H.holomorphic_differentials().decomposition():
    ....:     print(V.newform().level(), V.basis())
    11 [((x + 1)/(x^3 + x^2 + x + 2*y + 1)) d(x)]
    121 [((-x + 1)/(x^3 + x^2 + x + 2*y + 1)) d(x)]

The map to the first curve has degree two. The pullback of the invariant differential
dx/(2y + a₁x + a₃) of E is c ω for a rational number c, which the method ``differential``
includes; here c = 1. The curve is 11a3, and not the optimal curve 11a1 of X₀(11)::

    sage: phi = H.elliptic_curve_map([1, 1]); phi
    Map from the modular curve of Congruence Subgroup Gamma_sp+(11) to Elliptic Curve defined by y^2 + y = x^3 - x^2 over Rational Field
    sage: E = phi.codomain(); E.label(), phi.degree()
    ('11a3', 2)
    sage: phi.differential() == H.holomorphic_differentials()([1, 1])
    True
    sage: phi.defining_polynomials()
    [-x^4 + 3*x^3*z - 5*x^2*z^2 + 3*x*z^3 - x*y + y*z,
     3*x^3*z - 6*x^2*z^2 + 3*x*z^3 - z^4 + x*y - y*z,
     -x^4 + 2*x^3*z - 2*x^2*z^2 + 2*x*z^3 - x*y + y*z]

The group E(ℚ) has order five. So every rational point of X_sp⁺(11) is in one of five
fibres, and the method ``rational_points`` computes them. They contain the six points that
a search by height finds, so these are all rational points of X_sp⁺(11)::

    sage: E.rank(), E.torsion_order()
    (0, 5)
    sage: points = phi.rational_points(); points
    [(1 : -1 : 0), (1 : 0 : 0), (0 : -1 : 1), (0 : 0 : 1), (1 : -3 : 1), (1 : -1 : 1)]
    sage: points == H.rational_points(10)
    True
    sage: [phi(P) for P in points]
    [(0 : 1 : 0), (1 : 0 : 1), (1 : 0 : 1), (0 : 1 : 0), (0 : -1 : 1), (0 : -1 : 1)]

Every rational point of X_{D₁₀}(11) maps to one of them under the double cover
X_{D₁₀}(11) → X_sp⁺(11) of `Maps between modular curves`_, and their inverse images are
points of degree two. This is a second proof that X_{D₁₀}(11) has no rational points::

    sage: pi = G.map_to(H)
    sage: [P.degree() for Q in points for P in pi.inverse_image(Q)]
    [2, 2, 2, 2, 2, 2]

The other curve, 121b1, has rank one. The fibres of its map ψ over the multiples nQ of the
generator Q are divisors of degree two over ℚ, and since X_sp⁺(11) has only six rational
points, almost all of them are points of degree two. Only the fibre over -Q is a fibre of
the hyperelliptic map, with x = -1, since ψ(P) + ψ(ιP) = ψ(1 : 0 : 0) = -2Q for the
hyperelliptic involution ι. Over 2Q the map ψ ramifies, at a zero of (1 - x) dx/(2y + h)::

    sage: psi = H.elliptic_curve_map([1, -1]); F = psi.codomain()
    sage: F.label(), F.rank(), F.torsion_order()
    ('121b1', 1, 1)
    sage: Q, = F.gens()
    sage: for n in [1, -1, 2]:
    ....:     print(n*Q, psi.inverse_image(n*Q))
    (4 : 5 : 1) [{(-1/2*a + 2 : 9/2*a - 16 : 1) | a^2 - a - 8 = 0}]
    (4 : -6 : 1) [{(-1 : a : 1) | a^2 - 11 = 0}]
    (2 : 0 : 1) [(1 : -3 : 1)]
    sage: psi(points[1]) == -2*Q
    True

The forms U, V, W are proved: the equation of E holds for them on the model, and the
pullback of dx/(2y + a₁x + a₃) agrees with c ω at the base point to an order that forces
equality. So φ is a morphism to E, and the result of ``rational_points`` is proved, since
E(ℚ) and the fibres are computed exactly. That E is ℂ/L, and not an elliptic curve that is
isogenous to it, and the degree of φ are computed from the periods with 128 or 256 bits. The
base point must be a rational point; X_{D₁₀}(11) has none, so we used X_sp⁺(11) above. The
genus must be at least two.


Jacobi inversion
----------------

Let g be the genus of X_G, and let B be an effective divisor of degree g over ℚ, by default
g∞ if the cusp ∞ is a rational point. By the theorem of Jacobi, every divisor D of degree zero
is equivalent to F - B for an effective divisor F of degree g. If F is not special, then it is
unique, and so it is defined over ℚ, since its conjugates are equivalent to D + B too. The
method ``effective_divisor`` of the Abel–Jacobi map finds F. It follows a path of divisors
whose images in J(ℂ) tend to the image of D + B, and recognizes the coordinates of the points
of F as algebraic numbers. On X₀(43), the divisors E and T generate a subgroup of J(ℚ) of
finite index, and the classes of E + 3∞, T + 3∞ and E + T + 3∞ contain points of degrees one,
two and three::

    sage: G = GammaG(Gamma0(43))
    sage: E, = G.mordell_weil_subgroup(); E
    (-3/2 : 1 : 1) - (0 : 1 : 0)
    sage: (n, T), = G.mordell_weil_torsion(); n, T
    (7, (0 : 1 : 0) - (0 : 0 : 1))
    sage: A = G.abel_jacobi_map(100)
    sage: A.effective_divisor(E)
    (-3/2 : 1 : 1) + 2*(0 : 1 : 0)
    sage: A.effective_divisor(T)
    (-3/2 : 1 : 1) + {(1 : 1/2*a - 1 : 1) | a^2 - a + 18 = 0}
    sage: A.effective_divisor(E + T)
    {(-1/172*a^2 + 11/172*a - 19/86 : 3/215*a^2 + 2/43*a - 3/43 : 1) | a^3 - a^2 + 100*a + 380 = 0}

The point of degree two is (1 : (-3 ± √-71)/4 : 1). The option ``base`` sets B. The method
``jacobi_inversion`` returns F over ℂ, as a list of multiplicities and coordinates, and it
accepts any point of ℂ^g::

    sage: D = A.jacobi_inversion(A(E) / 2); [m for m, _ in D]
    [1, 1, 1]

The method ``division_points`` finds the points H of J(ℚ) with nH = D. It applies Jacobi
inversion to the n^{2g} points w of J(ℂ) with nw = A(D), and keeps the divisors over ℚ. This
gives numerical evidence on saturation. On X_sp⁺(11), the subgroup of J(ℚ) that E and T
generate is saturated at 3, 5, 7, 11 and 13, but the method ``is_mordell_weil_saturated`` does
not decide 2. Since T has order five, T = 2·3T is twice a point. But E is not, and J(ℚ) has no
points of order two, so the index of the subgroup is odd::

    sage: G = Gamma_sp_plus(11)
    sage: E, = G.mordell_weil_subgroup(); (_, T), = G.mordell_weil_torsion()
    sage: [ell for ell in primes(14) if G.is_mordell_weil_saturated(ell)]
    [3, 5, 7, 11, 13]
    sage: A = G.abel_jacobi_map(100)
    sage: A.division_points(T, 2), A.division_points(E, 2), A.division_points([], 2)
    ([(0 : 0 : 1) + (1 : -3 : 1)], [], [2*(1 : -1 : 0)])

The points of the results are proved to lie on the model, since their coordinates are checked
exactly. That F - B is equivalent to D is computed numerically, as the Abel–Jacobi map, and so
are the uniqueness of F and the divisors that ``division_points`` does not find: a divisor
whose points have a large height needs a larger precision. A precision of 100 bits is enough
for points of small degree and height.


Principal divisors and coordinates
----------------------------------

A divisor D of degree zero over ℚ is principal if it is the divisor of a rational function f.
The method ``rational_function`` computes f exactly, as a quotient of two forms of the same
degree in the coordinates of the model, or it returns ``None`` if D is not principal. It uses
the Riemann–Roch spaces of the model: the forms of degree n that vanish on an effective divisor
are the kernel of a linear map over ℚ to the coefficients of local expansions, and one colon
ideal gives the forms that vanish on the residual divisor. So the result is proved. The seven
rational points of X_ns⁺(13) satisfy three relations in J(ℚ). One of them is the divisor of
x₀²/(x₁x₂ - x₂²), and the difference of two rational points is not principal::

    sage: G = Gamma_ns_plus(13)
    sage: points = [[1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [-1, 1, 0], [1, 0, 0], [2/3, 1, 1]]
    sage: D = [(1, points[1]), (4, points[3]), (-1, points[4]), (-2, points[5]), (-1, points[6]),
    ....:      (-1, points[0])]
    sage: G.rational_function(D)
    x0^2/(x1*x2 - x2^2)
    sage: G.rational_function([(1, points[1]), (-1, points[0])]) is None
    True

With the option ``proof=True``, the methods ``relations``, ``effective_divisor`` and
``division_points`` of the Abel–Jacobi map prove their results with ``rational_function``. So
the relations between the rational points of X_ns⁺(13), and the point of degree three in the
class of E + T + 3∞ on X₀(43), become theorems::

    sage: A = G.abel_jacobi_map()
    sage: A.relations([[(1, P), (-1, points[0])] for P in points[1:]], proof=True)
    [ 1  0  4 -1 -2 -1]
    [ 0  1  2 -1 -1  0]
    [ 0  0 11 -3 -6 -2]
    sage: G = GammaG(Gamma0(43))
    sage: E, = G.mordell_weil_subgroup(); (_, T), = G.mordell_weil_torsion()
    sage: A = G.abel_jacobi_map(100)
    sage: A.effective_divisor(E + T, proof=True)
    {(-1/172*a^2 + 11/172*a - 19/86 : 3/215*a^2 + 2/43*a - 3/43 : 1) | a^3 - a^2 + 100*a + 380 = 0}

It is still not proved that the relations generate all relations, that the effective divisor
is not special, and that ``division_points`` finds all divisors.

The method ``mordell_weil_coordinates`` writes the class of a divisor D in terms of
generators D_i of a subgroup of J(ℚ), by default those of ``mordell_weil_subgroup`` and
``mordell_weil_torsion``. It returns the least integer k > 0 and integers a_i such that kD is
equivalent to ∑ a_i D_i, so k = 1 if the class of D is in the subgroup. The coefficients are
reduced by the relations between the generators; for example, the coefficient of T is in
{0, …, 6}. On X₀(43), the difference of the rational point (-3/2 : 1 : 1) and the cusp 0 is
E + T, and E is not in the subgroup that 2E and T generate::

    sage: A.mordell_weil_coordinates([(1, [-3/2, 1, 1]), (-1, Cusp(0))], proof=True)
    (1, (1, 1))
    sage: A.mordell_weil_coordinates(E, [2*E, T])
    (2, (1, 0))

On X_sp⁺(11), the coordinates of P - ∞ in terms of E and T, for the five rational points P
other than ∞ = (1 : -1 : 0)::

    sage: G = Gamma_sp_plus(11)
    sage: E, = G.mordell_weil_subgroup(); (_, T), = G.mordell_weil_torsion()
    sage: A = G.abel_jacobi_map()
    sage: points = [[1, 0, 0], [0, -1, 1], [0, 0, 1], [1, -3, 1], [1, -1, 1]]
    sage: [A.mordell_weil_coordinates([(1, P), (-1, [1, -1, 0])], proof=True) for P in points]
    [(1, (-1, 4)), (1, (0, 1)), (1, (-1, 3)), (1, (1, 0)), (1, (-2, 4))]

So (0 : -1 : 1) - ∞ is equivalent to T, as `Jacobi inversion`_ found, and (1 : -3 : 1) - ∞
is E.


Use cases
---------

The previous sections present the methods one at a time. The examples below combine them to
answer some typical questions. Each example starts afresh, so it can be copied into a new
Sage session after ``from modsym_gl2.all import *``.

Galois images of elliptic curves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let E be an elliptic curve over ℚ whose mod-N image is contained in a conjugate of G. If a
prime number p divides neither N nor the conductor of E, then the image of Frobenius at p
has the trace a_p(E) and the determinant p modulo N. So these two numbers modulo N are the
trace and the determinant of an element of G. They do not depend on the convention for rows
and columns in `What you should know`_. The curve X_ns⁺(16) has two rational points of small
height that do not belong to elliptic curves with complex multiplication, see `Modular
curves`_. An elliptic curve with the j-invariant of the first one passes the test for all
prime numbers p < 500, and the curve 11a1 fails it at p = 7::

    sage: G = Gamma_ns_plus(16)
    sage: pairs = {(g.matrix().trace(), g.matrix().det()) for g in G.gl2_group()}
    sage: j = G.j_map()
    sage: E = EllipticCurve_from_j(j([-1/3, -28/27, 1])); E.conductor().factor()
    3^3 * 17 * 881^2
    sage: R = Zmod(16)
    sage: [p for p in prime_range(3, 500) if E.conductor() % p and (R(E.ap(p)), R(p)) not in pairs]
    []
    sage: F = EllipticCurve('11a1')
    sage: [p for p in prime_range(3, 50) if p != 11 and (R(F.ap(p)), R(p)) not in pairs]
    [7, 13, 41, 43, 47]

Passing the test does not prove that the image is contained in G, but failing it proves
that it is not.

All rational points of X₀(43)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The curve X₀(43) has genus three, and its canonical model is a plane quartic. Up to the
height 1000, it has three rational points: the two cusps, and a point with complex
multiplication by the order of discriminant -43::

    sage: G = GammaG(Gamma0(43))
    sage: points = G.rational_points(1000); points
    [(-3/2 : 1 : 1), (0 : 0 : 1), (0 : 1 : 0)]
    sage: j = G.j_map('x,y,z'); [j(P) for P in points]
    [-884736000, +Infinity, +Infinity]

The Jacobian is isogenous to the product of the elliptic curve 43a1, of rank one, and an
abelian surface of rank zero. By the Sturm bound, the coefficients up to q⁹ suffice to
identify the newform of rank one with that of 43a1. The torsion subgroup of J(ℚ) is ℤ/7ℤ,
and it is generated by the difference of the two cusps. The difference of the point with
complex multiplication and a cusp generates a subgroup of finite index, together with the
torsion subgroup, and 3, 5 and 7 do not divide the index::

    sage: D = G.holomorphic_differentials('x,y,z')
    sage: [(V.dimension(), V.newform().analytic_rank()) for V in D.decomposition()]
    [(1, 1), (2, 0)]
    sage: D.decomposition()[0].newform().q_expansion(10) == EllipticCurve('43a1').q_eigenform(10)
    True
    sage: G.mordell_weil_rank(), G.mordell_weil_torsion()
    (1, [(7, (0 : 1 : 0) - (0 : 0 : 1))])
    sage: G.mordell_weil_subgroup()
    [(-3/2 : 1 : 1) - (0 : 1 : 0)]
    sage: [ell for ell in (3, 5, 7) if G.is_mordell_weil_saturated(ell)]
    [3, 5, 7]

The differentials that belong to the surface annihilate J(ℚ). Modulo 3, the bound of
Chabauty and Coleman is one in each of the six residue discs. Three of them contain one of
the known points, and the Mordell–Weil sieve proves that the other three contain no rational
points. So X₀(43) has exactly three rational points::

    sage: V = D.rank_zero_subspace(); V.dimension()
    2
    sage: V.chabauty_bounds(3)
    {(0, 0, 1): 1,
     (0, 1, 0): 1,
     (0, 1, 1): 1,
     (1, 1, 1): 1,
     (1, 2, 1): 1,
     (2, 2, 1): 1}
    sage: bounds = V.chabauty(3, [list(P) for P in points]); bounds  # long time
    {(0, 0, 1): (1, 1),
     (0, 1, 0): (1, 1),
     (0, 1, 1): (1, 1),
     (1, 1, 1): (0, 0),
     (1, 2, 1): (0, 0),
     (2, 2, 1): (0, 0)}
    sage: all(k == n for k, n in bounds.values())  # long time
    True

A non-split Cartan image modulo 7 and an isogeny of degree two
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The rational points of the fibre product of X₀(2) and X_ns⁺(7) belong to the elliptic
curves over ℚ with a rational isogeny of degree two whose mod-7 image is contained in the
normaliser of a non-split Cartan subgroup. The curve has genus two, and its four rational
points of small height have complex multiplication::

    sage: G = Gamma_ns_plus(7).intersection(Gamma0(2)); G.genus()
    2
    sage: X = G.hyperelliptic_model(); X
    Hyperelliptic Curve over Rational Field defined by y^2 + (x^2 + x)*y = x^6 - x^5 - 3*x^4 - x^3 + 4*x^2 + 2*x
    sage: points = X.rational_points(bound=50)
    sage: j = G.j_map(); [(P, j(P)) for P in points]
    [((1 : 1 : 0), 287496),
     ((1 : -1 : 0), 1728),
     ((-1/2 : 1/8 : 1), 1728),
     ((0 : 0 : 1), 8000)]
    sage: all(j(P) in cm_j_invariants(QQ) for P in points)
    True

The Jacobian belongs to a newform of level 98 and analytic rank zero. So J(ℚ) is finite,
and all holomorphic differentials annihilate it. The curve has four points modulo 3, and
each of them is the reduction of exactly one rational point. So these are all the rational
points, and every elliptic curve over ℚ with these properties has complex multiplication::

    sage: D = G.holomorphic_differentials()
    sage: [(V.dimension(), V.newform().level(), V.newform().analytic_rank()) for V in D.decomposition()]
    [(2, 98, 0)]
    sage: D.rank_zero_subspace().chabauty(3, [list(P) for P in points])
    {(0, 0, 1): (1, 1), (1, 1, 0): (1, 1), (1, 2, 0): (1, 1), (1, 2, 1): (1, 1)}

Points of degree two and their j-invariants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The inverse images of the six rational points of X_sp⁺(11) under the double cover
X_{D₁₀}(11) → X_sp⁺(11) are six points of degree two, see `Maps between modular curves`_.
One of them consists of two cusps. The others belong to elliptic curves with complex
multiplication: their j-invariants are rational, so they belong to orders of class number
one. Each of them is defined over ℚ(√(-11D)), where D is the discriminant of the order::

    sage: G = GammaG(11, [[4, 0, 0, 3], [0, 1, 1, 0], [2, 0, 0, 2]])
    sage: pi, j = G.map_to(Gamma_sp_plus(11)), G.j_map()
    sage: cm = {j0: d*f^2 for d, f, j0 in cm_j_invariants_and_orders(QQ)}
    sage: for Q in pi.codomain().rational_points(bound=10):
    ....:     P, = pi.inverse_image(Q)
    ....:     jP = j(list(P.coordinates()))
    ....:     print(Q, P.field().discriminant(), jP, cm.get(jP))
    (1 : 0 : 0) 88 8000 -8
    (1 : -1 : 0) -11 +Infinity None
    (0 : -1 : 1) 209 -884736 -19
    (0 : 0 : 1) 473 -884736000 -43
    (1 : -3 : 1) 77 -3375 -7
    (1 : -1 : 1) 77 16581375 -28

Isogenies between Jacobians
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let p be a prime number. The curve X_sp⁺(p) is isomorphic to X₀(p²)/w_{p²}, and by a
theorem of Chen [Ch]_, see also [E]_, its Jacobian is isogenous to the product of J₀(p) and
the Jacobian of X_ns⁺(p). The characteristic polynomials of the Hecke operators T_q on the
cusp forms of weight two agree with this::

    sage: for p in (11, 13):
    ....:     S, A, B = [CuspForms(H, 2) for H in (Gamma_sp_plus(p), GammaG(Gamma0(p)), Gamma_ns_plus(p))]
    ....:     print(p, [S.hecke_polynomial(q) == A.hecke_polynomial(q) * B.hecke_polynomial(q) for q in primes(10)])
    11 [True, True, True, True]
    13 [True, True, True, True]

The curve X₀(13) has genus zero, so the Jacobians of X_sp⁺(13) and X_ns⁺(13) are isogenous.
Hence the two curves have the same numbers of points over the finite fields of
characteristic p ≠ 13, here over 𝔽_p and 𝔽_{p²}. In fact Baran [B]_ proved that they are
isomorphic over ℚ::

    sage: X1, X2 = Gamma_ns_plus(13).canonical_model(), Gamma_sp_plus(13).canonical_model()
    sage: [(X1.change_ring(GF(p)).count_points(2), X2.change_ring(GF(p)).count_points(2)) for p in (2, 3, 5, 7)]
    [([5, 11], [5, 11]),
     ([6, 22], [6, 22]),
     ([10, 46], [10, 46]),
     ([11, 75], [11, 75])]

Zeta functions
~~~~~~~~~~~~~~

The Frobenius polynomial f of `Jacobians modulo prime numbers`_ gives the numbers of points
over all finite extensions of 𝔽_p: if L(t) = t^{2g} f(1/t), then the zeta function of X
modulo p is L(t)/((1 - t)(1 - pt)). For X_S4(13) and p = 3, this gives the numbers of points
over 𝔽_{3ⁿ} for n ≤ 6, and the first four agree with the numbers that Sage counts::

    sage: from modsym_gl2.jacobian import frobenius_polynomial
    sage: G = Gamma_S4(13); X = G.canonical_model('x,y,z')
    sage: f = frobenius_polynomial(G, 3); f
    x^6 + 2*x^5 + 8*x^4 + 11*x^3 + 24*x^2 + 18*x + 27
    sage: t = PowerSeriesRing(QQ, 't', default_prec=7).gen()
    sage: Z = f.reverse()(t) / ((1 - t) * (1 - 3*t))
    sage: [n * Z.log()[n] for n in range(1, 7)]
    [6, 22, 21, 74, 226, 745]
    sage: X.change_ring(GF(3)).count_points(4)
    [6, 22, 21, 74]

Curves whose rank equals the genus
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The curve X_sp⁺(13) has genus three, and J(ℚ) has rank three. So no holomorphic differential
annihilates J(ℚ), and the method of Chabauty and Coleman does not apply. A search finds
seven rational points: one cusp, and six points with complex multiplication by the orders of
these discriminants. Balakrishnan, Dogra, Müller, Tuitman and Vonk [BDMTV]_ proved with
quadratic Chabauty that there are no other rational points. By the isomorphism of [B]_,
X_ns⁺(13) has seven rational points as well. They all have complex multiplication, so the
isomorphism does not preserve the j-invariants::

    sage: cm = {j0: d*f^2 for d, f, j0 in cm_j_invariants_and_orders(QQ)}
    sage: for G in (Gamma_sp_plus(13), Gamma_ns_plus(13)):
    ....:     D = G.holomorphic_differentials('x,y,z')
    ....:     j = G.j_map('x,y,z')
    ....:     points = G.canonical_model('x,y,z').rational_points(bound=10)
    ....:     print(G.mordell_weil_rank(), D.rank_zero_subspace().dimension(), [cm.get(j(P), j(P)) for P in points])
    3 0 [-43, +Infinity, -12, -4, -27, -16, -3]
    3 0 [-28, -19, -8, -11, -163, -67, -7]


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
  two. For the rank of J(ℚ), the newforms must have analytic rank at most one, and those of
  analytic rank one must have the trivial character; otherwise an upper bound for the rank
  must be given. The method ``mordell_weil_subgroup`` tries the given points and the
  Heegner points whose discriminants are at least -400. If they are not sufficient, then
  it raises an error, and you can use the options ``points`` and ``bound`` to try more
  points. If it returns a result, then it is proved that the divisors are linearly
  independent.

- The method ``is_mordell_weil_saturated`` can only prove that a prime number does not
  divide the index. The result ``False`` can take a minute for curves of genus six, because
  ten groups J(𝔽_p) must give no new information.

- The method ``mordell_weil_torsion`` raises an error if the torsion subgroup of J(ℚ) is
  not generated by divisors whose supports consist of cusps, or if this cannot be proved
  with the groups J(𝔽_p). For example, this happens for X₀(33): its torsion subgroup is
  ℤ/10 × ℤ/10, but an element of order two is divisible by two in the groups J(𝔽_p) that
  are used.

- Long computations print messages about their progress with the function ``verbose`` of
  Sage. With ``set_verbose(1)`` they show their main steps, their results and their CPU
  times in seconds, and with ``set_verbose(2)`` also details, for example each prime number
  that is used. Sage itself prints messages from the level 1 on, for example two for each
  echelon form. Where they would hide the others, they are printed only from the level 3
  on. The option ``files='modsym_gl2'`` leaves out the messages of Sage's modules that are
  written in Python, see ``verbose.py``::

    sage: set_verbose(1, files='modsym_gl2')
    sage: X = Gamma_ns_plus(13).canonical_model('x,y,z')
    verbose 1 (...: curve.py, _canonical_model) computing a canonical model of a curve of genus 3
    verbose 1 (...: curve.py, _canonical_model) computed a canonical model, defined by 1 equation (time = ...)
    sage: set_verbose(0)

- The Abel–Jacobi map finds a point of the model among the points above its j-invariant by
  comparing their coordinates numerically, and it finds relations with LLL. So its relations
  are not proved, and a relation with large coefficients can be missed; then a larger
  precision helps. The option ``proof=True`` proves the relations that it finds, with the
  method ``rational_function``, which is exact. The methods ``mordell_weil_torsion`` and
  ``is_mordell_weil_saturated`` give proofs too.

- Jacobi inversion is numerical too. The points of the divisors that ``effective_divisor``
  and ``division_points`` return are proved to lie on the model, and their classes are proved
  with ``proof=True``. But ``division_points`` can miss a divisor whose points have a large
  height. The effective divisor must not be special; then another base divisor can help.

- The method ``rational_points`` searches on the model of ``canonical_model`` or
  ``hyperelliptic_model``, and the height depends on the model. On a canonical model in ℙⁿ,
  where n = g - 1, the running time grows like B^(2/n), so the bound can be much larger for
  curves of higher genus: a bound of 10⁴ takes about ten seconds for a plane quartic, and
  one second for a curve of genus six. The method of Elkies needs a reduced model, and it is
  slower: a bound of 1000 takes some seconds on canonical models of genus three to eight, for
  example three seconds for X_ns⁺(17) and seven seconds for X_ns⁺(19), of genus eight.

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
The holomorphic differentials in the coordinates of the models are compared with the Fourier
expansions of the cusp forms, and their decomposition with the coefficients of the newforms.
Their local expansions at cusps are compared with the Fourier expansions, the orders of
vanishing modulo p with intersection multiplicities and with the formulas for
hyperelliptic curves, and the tiny integrals with the integrals of Fourier expansions. The
tiny integrals must be additive, and compatible with the hyperelliptic involution, and the
power series of the integrals in residue discs must give the tiny integrals. The bounds of
Strassmann must be between the numbers of known rational points and the bounds of Coleman.
The Mordell–Weil sieve must not exclude the reductions of known rational points, and its
results must not depend on the base point.
The three algorithms for rational points of bounded height are compared with each other, with
naive searches and with the function ``sieve`` of Sage, and they must find the rational
points of the curves in the LMFDB.
The torsion subgroups of Jacobians are compared with the theorems of Mazur and Ogg, and
with the literature. The images of divisors in the groups J(𝔽_p)/ℓJ(𝔽_p) are compared
with the multiples of ℓ in these groups.
The period matrices are compared with integrals along closed paths that use only the Fourier
expansions at the cusp ∞. They must be compatible with the Hecke operators, with maps between
modular curves and with the bilinear relations of Riemann, and the periods of newforms with
rational coefficients are compared with the period lattices of elliptic curves.
The Abel–Jacobi map must map the divisors of rational functions to zero, and the relations
that it finds between rational points must hold in the groups J(𝔽_p). The images of the
points of the upper half plane are compared with the integrals of the Fourier expansions at
∞, and they must not change under Γ_G.
The maps to elliptic curves are compared with the Abel–Jacobi map, at rational points and at
the traces of Heegner points of degree two. A change of the base point must translate them,
the pullback of the invariant differential must be c ω at all rational points, and the
degrees, the rational points and the fibres are compared with the modular degrees, with
searches by height and with the inverse images of points of degree two.
The Jacobi inversion must give back the points of random divisors, and the expected effective
divisors in the classes of known divisors, with multiple points, cusps, elliptic points and
points of degrees two and three. Their images must be the images of the classes, also for
another base divisor, and the halves of the torsion are compared with its multiples.
A divisor must be principal if and only if its image under the Abel–Jacobi map is zero, and
the function that ``rational_function`` returns must have the given orders at the points of the
divisor, by its local expansions. The proofs must pass for the results of the Abel–Jacobi map,
the cusps must give the right closed points, and the Mordell–Weil coordinates must be additive.


Files
-----

``group.py``, ``catalog.py``
    the groups

``ambient.py``, ``subspace.py``, ``space.py``
    spaces of modular symbols

``eigensystem.py``, ``newform.py``
    systems of Hecke eigenvalues, their newforms, and the labels of the newforms in the
    LMFDB

``double_coset.py``
    double cosets and degeneracy maps

``modular_forms.py``
    Fourier expansions

``curve.py``
    equations for modular curves: canonical, hyperelliptic and plane models

``j_map.py``
    the map from a modular curve to the j-line

``differentials.py``
    holomorphic differentials on modular curves, the differentials of the newforms, local
    expansions, p-adic integrals in residue discs, and the bounds of Chabauty, Coleman and
    Strassmann

``maps.py``
    maps between modular curves, Atkin–Lehner involutions, degeneracy maps and quotients

``heegner.py``
    Heegner points

``jacobian_decomposition.py``
    the decomposition of the Jacobian of a modular curve up to isogeny

``jacobian.py``, ``mordell_weil.py``
    Jacobians of modular curves, modulo prime numbers and over ℚ; the rank of J(ℚ),
    subgroups of finite index, and their saturation

``periods.py``
    the period matrix of the Jacobian of a modular curve, and the intersection numbers of
    the cycles

``abel_jacobi.py``
    the Abel–Jacobi map

``elliptic_curve_map.py``
    maps from modular curves to elliptic curves

``jacobi_inversion.py``
    Jacobi inversion: effective divisors in the classes of J(ℚ)

``riemann_roch.py``
    principal divisors: the rational functions with given divisors

``torsion.py``
    the torsion subgroup of J(ℚ), and its subgroup of cuspidal divisors

``sieve.py``
    the Mordell–Weil sieve

``points.py``
    rational points of bounded height: ratpoints, the p-adic lattice method and the method
    of Elkies

``verbose.py``
    messages about the progress of computations

``gl2zn.py``, ``coset_table.py``, ``manin_symbols.py``, ``boundary.py``, ``eisenstein.py``
    used by the other files


References
----------

.. [A] E. Assaf, *Computing classical modular forms for arbitrary congruence
   subgroups*, in: Arithmetic Geometry, Number Theory, and Computation, Springer, 2021,
   `arXiv:2002.07212 <https://arxiv.org/abs/2002.07212>`_.

.. [B] B. Baran, *An exceptional isomorphism between modular curves of level 13*,
   J. Number Theory 145 (2014), 273–300.

.. [BC] B. S. Banwait, J. E. Cremona, *Tetrahedral elliptic curves and the local-global
   principle for isogenies*, Algebra & Number Theory 8 (2014), 1201–1229,
   `arXiv:1306.6818 <https://arxiv.org/abs/1306.6818>`_.

.. [BDMTV] J. S. Balakrishnan, N. Dogra, J. S. Müller, J. Tuitman, J. Vonk, *Explicit
   Chabauty–Kim for the split Cartan modular curve of level 13*, Ann. of Math. 189 (2019),
   885–944, `arXiv:1711.05846 <https://arxiv.org/abs/1711.05846>`_.

.. [BS] N. Bruin, M. Stoll, *The Mordell–Weil sieve: proving non-existence of rational
   points on curves*, LMS J. Comput. Math. 13 (2010), 272–306,
   `arXiv:0906.1934 <https://arxiv.org/abs/0906.1934>`_.

.. [C] R. F. Coleman, *Effective Chabauty*, Duke Math. J. 52 (1985), 765–770.

.. [Ch] I. Chen, *The Jacobians of non-split Cartan modular curves*, Proc. London Math. Soc.
   (3) 77 (1998), no. 1.

.. [E] B. Edixhoven, *On a result of Imin Chen*,
   `arXiv:alg-geom/9604008 <https://arxiv.org/abs/alg-geom/9604008>`_.

.. [El] N. D. Elkies, *Rational points near curves and small nonzero |x³ - y²| via lattice
   reduction*, Algorithmic Number Theory (ANTS-IV), Lecture Notes in Computer Science 1838
   (2000), 33–63, `arXiv:math/0005139 <https://arxiv.org/abs/math/0005139>`_.

.. [Kr] D. Krumm, *Computing points of bounded height in projective space over a number
   field*, Math. Comp. 85 (2016), 423–447,
   `arXiv:1403.6501 <https://arxiv.org/abs/1403.6501>`_.

.. [KM] K. Khuri-Makdisi, *Linear algebra algorithms for divisors on an algebraic curve*,
   Math. Comp. 73 (2004), 333–357, `arXiv:math/0105182 <https://arxiv.org/abs/math/0105182>`_.

.. [MP] W. McCallum, B. Poonen, *The method of Chabauty and Coleman*, in: Explicit methods in
   number theory, Panoramas et Synthèses 36, Soc. Math. France, 2012, 99–117.

.. [RZ] J. Rouse, D. Zureick-Brown, *Elliptic curves over ℚ and 2-adic images of Galois*,
   Research in Number Theory 1 (2015), `arXiv:1402.5997 <https://arxiv.org/abs/1402.5997>`_.

.. [S] S. Siksek, *Chabauty for symmetric powers of curves*, Algebra & Number Theory 3
   (2009), 209–236.

.. [St] M. Stoll, *Documentation for the ratpoints program*,
   `arXiv:0803.3165 <https://arxiv.org/abs/0803.3165>`_.

.. [Z] D. Zywina, *Explicit open images for elliptic curves over ℚ*,
   `arXiv:2206.14959 <https://arxiv.org/abs/2206.14959>`_.


License
-------

GNU General Public License, version 2 or any later version, see the file ``LICENSE``.
The files ``tests/lmfdb.json`` and ``tests/lmfdb_points.json`` contain data from the LMFDB.
Their license is `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_.
