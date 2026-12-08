r"""
Subspaces of spaces of modular symbols for `\Gamma_G`

EXAMPLES::

    sage: from modsym_gl2.all import *
    sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
    sage: S = M.cuspidal_submodule(); S
    Modular Symbols subspace of dimension 2 of Modular Symbols space of dimension 6 for Congruence Subgroup Gamma_ns+(11) of weight 2 with sign 0 over Rational Field
    sage: S.basis()
    ((-1,-1;3,2) - (-10,-3;-3,-1), (-1,2;3,-7))
"""

# ****************************************************************************
#  Distributed under the terms of the GNU General Public License (GPL),
#  version 2 or any later version. The full text of the GPL is available at:
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from sage.misc.cachefunc import cached_method
from sage.modular.modsym.subspace import ModularSymbolsSubspace

from .space import ModularSymbolsSpace_gammaG


class ModularSymbolsSubspace_gammaG(ModularSymbolsSpace_gammaG, ModularSymbolsSubspace):
    r"""
    A subspace of a space of modular symbols for a group `\Gamma_G` that is
    stable under the Hecke operators.

    EXAMPLES::

        sage: from modsym_gl2.all import *
        sage: M = ModularSymbols(Gamma_ns_plus(13), 2)
        sage: M.cuspidal_submodule()
        Modular Symbols subspace of dimension 6 of Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field
        sage: M.eisenstein_submodule()
        Modular Symbols subspace of dimension 5 of Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field
        sage: M.plus_submodule()
        Modular Symbols subspace of dimension 8 of Modular Symbols space of dimension 11 for Congruence Subgroup Gamma_ns+(13) of weight 2 with sign 0 over Rational Field

    TESTS::

        sage: S = M.cuspidal_submodule()
        sage: loads(dumps(S)) == S
        True
        sage: TestSuite(S).run(skip='_test_elements')
    """

    def eisenstein_submodule(self):
        r"""
        Return the intersection with the Eisenstein subspace of the ambient
        space.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(13), 2)
            sage: M.plus_submodule().eisenstein_submodule().dimension()
            5
            sage: M.cuspidal_submodule().eisenstein_submodule().dimension()
            0
        """
        return self.eisenstein_subspace()

    def double_coset_operator(self, alpha, support=None, codomain=None):
        r"""
        Return the map that is defined by a double coset.

        This is the restriction of the map of the ambient space, see
        :meth:`modsym_gl2.ambient.ModularSymbolsAmbient_gammaG.double_coset_operator`.

        INPUT:

        - ``alpha``, ``support`` -- see the method of the ambient space

        - ``codomain`` -- an ambient space of modular symbols, or a group; by
          default, the map is an endomorphism of this space

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(GammaG(Gamma0(22)), 2).cuspidal_submodule()
            sage: S.double_coset_operator([1, 0, 0, 2]).matrix().charpoly().factor()
            (x^2 + 2*x + 2)^2
            sage: ModularSymbols(22).cuspidal_submodule().hecke_polynomial(2).factor()
            (x^2 + 2*x + 2)^2
        """
        f = self.ambient().double_coset_operator(alpha, support, codomain)
        return f.restrict(self) if codomain is None else f.restrict_domain(self)

    def degeneracy_map(self, codomain, t=1):
        r"""
        Return the restriction of a degeneracy map of the ambient space.

        See :meth:`modsym_gl2.ambient.ModularSymbolsAmbient_gammaG.degeneracy_map`.

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: S = ModularSymbols(Gamma_ns(11), 2).cuspidal_submodule()
            sage: f = S.degeneracy_map(Gamma_ns_plus(11))
            sage: f.matrix().nrows(), f.matrix().ncols(), f.matrix().rank()
            (8, 6, 2)
        """
        return self.ambient().degeneracy_map(codomain, t).restrict_domain(self)

    @cached_method
    def dual_free_module(self, bound=None, anemic=True, use_star=True):
        r"""
        Return the subspace of the dual of the ambient space that is dual to
        this space.

        It consists of the linear forms that are zero on the complement of this
        space, see :meth:`complement`.

        INPUT:

        - ``bound``, ``anemic``, ``use_star`` -- ignored, for compatibility with
          the other spaces in Sage

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(11), 2)
            sage: S = M.cuspidal_submodule()
            sage: V = S.dual_free_module(); V
            Vector space of degree 6 and dimension 2 over Rational Field
            Basis matrix:
            ...
            sage: V.basis_matrix() * M.eisenstein_submodule().basis_matrix().transpose() == 0
            True

        TESTS::

            sage: M = ModularSymbols(Gamma_ns_plus(17), 2)
            sage: S = M.cuspidal_submodule()
            sage: for A in list(M.decomposition()) + [S.plus_submodule(), S, M.eisenstein_submodule()]:
            ....:     V = A.dual_free_module()
            ....:     assert V.rank() == A.rank()
            ....:     assert (V.basis_matrix() * A.basis_matrix().transpose()).is_invertible()
            ....:     t = M.hecke_matrix(3).transpose()
            ....:     assert all(v * t in V for v in V.basis())
            sage: S.zero_submodule().dual_free_module()
            Vector space of degree 19 and dimension 0 over Rational Field
            Basis matrix:
            []
        """
        if self.complement.is_in_cache():
            return self.complement().basis_matrix().right_kernel()
        M = self.ambient()
        V = M.free_module()
        if self.rank() == 0:
            return V.zero_submodule()
        if self.rank() == M.rank():
            return V
        if not self.base_ring().characteristic():
            # the cuspidal and the Eisenstein subspace are complements
            S = M.cuspidal_submodule()
            if self.rank() == S.rank() and self.is_cuspidal():
                return M.eisenstein_submodule().basis_matrix().right_kernel()
            if self.rank() == M.rank() - S.rank() and self.is_eisenstein():
                return S.basis_matrix().right_kernel()
        W = V.zero_submodule()
        for A in self.decomposition():
            E = A.eigensystem()
            U = E._dual_free_module()
            if U.rank() > A.rank() and self.sign() and not M.sign():
                star = M.dual_star_involution_matrix()
                U = U.intersection((star - self.sign()).kernel())
            if U.rank() != A.rank():
                raise NotImplementedError("the dual space is only implemented for sums of isotypic spaces")
            W += U
        return W

    @cached_method
    def complement(self, bound=None):
        r"""
        Return the complement of this space that is stable under the Hecke
        operators.

        It is unique if this space is a direct sum of isotypic subspaces of the
        ambient space.

        INPUT:

        - ``bound`` -- ignored, for compatibility with the other spaces in Sage

        EXAMPLES::

            sage: from modsym_gl2.all import *
            sage: M = ModularSymbols(Gamma_ns_plus(17), 2)
            sage: A = M.cuspidal_submodule().decomposition()[1]; A
            Modular Symbols subspace of dimension 4 of Modular Symbols space of dimension 19 for Congruence Subgroup Gamma_ns+(17) of weight 2 with sign 0 over Rational Field
            sage: A.complement()
            Modular Symbols subspace of dimension 15 of Modular Symbols space of dimension 19 for Congruence Subgroup Gamma_ns+(17) of weight 2 with sign 0 over Rational Field
            sage: A.complement().complement() == A
            True
        """
        V = self.dual_free_module().basis_matrix().right_kernel()
        C = self.ambient().submodule(V, check=False)
        C._set_sign(self.sign())
        return C
