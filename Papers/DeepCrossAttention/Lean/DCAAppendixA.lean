import Papers.DeepCrossAttention.Lean.DCAClasses
import Mathlib.LinearAlgebra.Matrix.Notation
namespace Recurrent.DCA
noncomputable section
/-- In dimension three take M=diag(-1,-1,0) and the thin factors
P=[e₁|e₂], Q=-P. This respects collective rank 2<3. Already the first
one-column block in A.1 has zero pivot. The residual network exists. -/
theorem appendix_A1_zero_pivot :
    (1 : Sq 1) + (!![-1,0,0] : Matrix (Fin 1) (Fin 3) ℝ) *
      (!![1;0;0] : Matrix (Fin 3) (Fin 1) ℝ) = 0 := by
  ext i j; fin_cases i; fin_cases j; norm_num [Matrix.mul_apply,Fin.sum_univ_three]
theorem singular_target_feasible :
    (Matrix.diagonal (fun i : Fin 3 => if i=0 then (0:ℝ) else 1)) *
      Matrix.diagonal (fun i : Fin 3 => if i=1 then 0 else 1) =
      Matrix.diagonal (fun i : Fin 3 => if i=0 ∨ i=1 then 0 else 1) := by
  rw [Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  split_ifs <;> simp_all

/-- At the final v3 read, all sources share w. In the proposed construction
a source equal to Vx, V=e₁e₂ᵀ, cannot have c⁽¹⁾=1 at both x=e₂ and -e₂
for one scalar static bias when w=e₁. This tests that step of the proof. -/
theorem v3_dynamic_source_not_constant (b : ℝ) :
    ¬ (b + max (1:ℝ) 0 = 1 ∧ b + max (-1:ℝ) 0 = 1) := by
  rintro ⟨h, k⟩
  norm_num at h k
  linarith
end
end Recurrent.DCA
