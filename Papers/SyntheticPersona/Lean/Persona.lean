import Papers.Shared.Lean.Basic
namespace Recurrent.Persona
noncomputable section
open scoped BigOperators
def score (l : Mat 4 4) (o : Fin 4) := ∑ r,l r (o-r)
def fraction (ref base : ℕ) : ℝ := (ref:ℝ)/(ref+base)
theorem rotate_index (o r : Fin 4) : (o-r)+r=o := sub_add_cancel _ _
def anyAbove (scores : List ℝ) (thresh : ℝ) := scores.any (fun s => decide (thresh≤s))
theorem success_iff (scores : List ℝ) (t : ℝ) :
 anyAbove scores t=true ↔ ∃ x∈scores,t≤x := by simp [anyAbove]
end
end Recurrent.Persona
