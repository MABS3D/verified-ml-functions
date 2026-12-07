import Papers.DeepCrossAttention.Lean.DCA
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
namespace Recurrent.DCA
noncomputable section
open scoped BigOperators
private theorem rankAdd {d} (A B : Sq d) : (A+B).rank ≤ A.rank+B.rank := by
  unfold Matrix.rank
  rw [Matrix.mulVecLin_add]
  exact (Submodule.finrank_mono (LinearMap.range_add_le _ _)).trans
    (Submodule.finrank_add_le_finrank_add_finrank _ _)

/-- Low-rank perturbations of an arbitrary product, covering the residual, scalar
and diagonal base maps in Theorem 4.1. No commutation of different layers is assumed. -/
theorem rank_product_perturbation {d} (D A P Q : Sq d) :
    ((D+A)*P-D*Q).rank ≤ A.rank+(P-Q).rank := by
  have he : (D+A)*P-D*Q = A*P+D*(P-Q) := by noncomm_ring
  rw [he]
  exact (rankAdd _ _).trans (Nat.add_le_add (Matrix.rank_mul_le_left ..) (Matrix.rank_mul_le_right ..))

def foldMatrices {d} : List (Sq d × Sq d) → Sq d × Sq d
  | [] => (1,1)
  | (D,A)::xs => let (p,q) := foldMatrices xs; ((D+A)*p,D*q)
theorem collective_rank {d} (xs : List (Sq d × Sq d)) :
    ((foldMatrices xs).1-(foldMatrices xs).2).rank ≤ (xs.map (fun p => p.2.rank)).sum := by
  induction xs with
  | nil => simp [foldMatrices]
  | cons head xs ih =>
    rcases head with ⟨D,A⟩
    exact (rank_product_perturbation D A _ _).trans (Nat.add_le_add_left ih _)

/-- Factoring a base chain through an intermediate width r bounds its rank. -/
theorem bottleneck_rank {d r} (V : Matrix (Fin d) (Fin r) ℝ) (U : Matrix (Fin r) (Fin d) ℝ) :
    (V*U).rank ≤ r := (Matrix.rank_mul_le_left _ _).trans V.rank_le_width

theorem classes_mono {d r r' : ℕ} {S T : Set (Sq d)} (hs : S ⊆ T) (hr : r ≤ r') :
    linearClass r S ⊆ linearClass r' T := by
  rintro A ⟨D,hD,hA⟩
  exact ⟨D,hs hD,hA.trans hr⟩

/-- Componentwise diagonal least squares in the second witness of Theorem 4.2. -/
theorem diagonal_pythagoras {d} (A : Sq d) (u : Vec d) :
    frob2 (A-Matrix.diagonal u) = frob2 (A-diagOf A) + ∑ i, (A i i-u i)^2 := by
  have he (i j : Fin d) : ((A-Matrix.diagonal u) i j)^2 =
      ((A-diagOf A) i j)^2 + (if j=i then (A i i-u i)^2 else 0) := by
    by_cases h : i=j
    · subst j; simp [diagOf]
    · simp [diagOf,h,Ne.symm h]
  unfold frob2
  simp_rw [he]
  simp [Finset.sum_add_distrib]
theorem optimal_diagonal {d} (A : Sq d) (u : Vec d) :
    frob2 (A-diagOf A) ≤ frob2 (A-Matrix.diagonal u) := by
  rw [diagonal_pythagoras]
  exact le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => sq_nonneg _)
end
end Recurrent.DCA
