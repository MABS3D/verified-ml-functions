import Papers.Shared.Lean.Basic
namespace Recurrent.Filtering
noncomputable section
/-- Eq. 1 evaluated on a nonempty finite grid of training runs. -/
def best (first : ℝ) (rest : List ℝ) := rest.foldl min first
theorem best_le_first (x : ℝ) (xs : List ℝ) : best x xs≤x := by
 induction xs generalizing x with
 | nil => exact le_rfl
 | cons y ys ih => exact (ih (min x y)).trans (min_le_left ..)
def uniformNLL (v : ℝ) := -Real.log (1/v)
theorem random_baseline (v : ℝ) : uniformNLL v = Real.log v := by simp [uniformNLL,one_div]
end
end Recurrent.Filtering
