import Papers.Shared.Lean.Basic
namespace Recurrent.MultiEpoch
noncomputable section
/-- One least-squares SGD update and its affine decomposition in one eigendirection. -/
def sgd (w x y η : ℝ) := w-η*(w*x-y)*x
theorem affine_update (w x y η : ℝ) : sgd w x y η=(1-η*x^2)*w+η*y*x := by unfold sgd; ring
def passes (steps n : ℕ) : ℝ := (steps:ℝ)/n
theorem one_pass (n : ℕ) (h : 0<n) : passes n n=1 := by
 have hp : (n:ℝ)≠0 := by exact_mod_cast h.ne'
 simp [passes,hp]
end
end Recurrent.MultiEpoch
