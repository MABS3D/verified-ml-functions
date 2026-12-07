import Papers.DeepCrossAttention.Lean.DCAClasses
import Mathlib.LinearAlgebra.Projection

namespace Recurrent.DCA
noncomputable section

/-- A nonempty product of square linear layers with the indicated rank budgets.
The newest (leftmost) map has the first budget in the list. -/
inductive BaseChain {d : ℕ} : List ℕ → Sq d → Prop where
  | one {r A} (h : Matrix.rank A ≤ r) : BaseChain [r] A
  | step {r rs A B} (h : Matrix.rank A ≤ r) (more : BaseChain rs B) : BaseChain (r::rs) (A*B)

/-- A projection onto the column space of M leaves M fixed. This includes
rank-deficient matrices, the zero matrix and singular network outputs. -/
theorem exists_rank_preserver {d} (M : Sq d) : ∃ P : Sq d, P.rank = M.rank ∧ P*M=M := by
  let f := Matrix.toLin' M
  obtain ⟨q, hq⟩ := f.range.exists_isCompl
  let p := f.range.projection q hq
  refine ⟨LinearMap.toMatrix' p, ?_, ?_⟩
  · unfold Matrix.rank
    rw [← Matrix.toLin'_apply', Matrix.toLin'_toMatrix']
    change Module.finrank ℝ p.range = Module.finrank ℝ f.range
    rw [Submodule.range_projection]
  · apply Matrix.toLin'.injective
    rw [Matrix.toLin'_mul, Matrix.toLin'_toMatrix']
    apply LinearMap.ext
    intro x
    exact Submodule.projection_apply_of_mem_left hq (LinearMap.mem_range_self f x)

theorem baseChain_bound {d} {M : Sq d} {rs : List ℕ} (h : BaseChain rs M) :
    ∀ r ∈ rs, M.rank ≤ r := by
  induction h with
  | one h => simpa
  | step ha _ ih =>
    intro i hi
    rcases List.mem_cons.mp hi with rfl | hi
    · exact (Matrix.rank_mul_le_left ..).trans ha
    · exact (Matrix.rank_mul_le_right ..).trans (ih i hi)

/-- First equality of Theorem 4.1. The minimum over layer ranks is written
pointwise so zero-width layers are included without a sentinel for min []. -/
theorem baseClass_exact {d} (M : Sq d) (r : ℕ) (rs : List ℕ) :
    BaseChain (r::rs) M ↔ ∀ b ∈ r::rs, M.rank ≤ b := by
  refine ⟨baseChain_bound, ?_⟩
  obtain ⟨P,hP,hPM⟩ := exists_rank_preserver M
  induction rs generalizing r with
  | nil => intro h; exact BaseChain.one (h r (by simp))
  | cons s ss ih =>
    intro h
    have hc := BaseChain.step (A:=P) (show P.rank ≤ r by rw [hP]; exact h r (by simp))
      (ih s fun b hb => h b (List.mem_cons_of_mem _ hb))
    rwa [hPM] at hc
end
end Recurrent.DCA
