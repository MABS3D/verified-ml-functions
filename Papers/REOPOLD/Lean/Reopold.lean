import Papers.Shared.Lean.Basic
namespace Recurrent.Reopold
noncomputable section
def floorReward (l : ℝ) := Real.log l/(1-l)
def relaxed (l r : ℝ) := max r (floorReward l)
def selected (early : Bool) (l r h τ : ℝ) : Prop := if early then floorReward l≤r else τ≤h
def energy {v} (r : ℝ) (p : Vec v) := r^2*(1-dot p p)
theorem floor_neg (l : ℝ) (h0 : 0<l) (h1 : l<1) : floorReward l<0 :=
 div_neg_of_neg_of_pos (Real.log_neg h0 h1) (sub_pos.mpr h1)
theorem early_unclipped (l r h τ : ℝ) (hs : selected true l r h τ) : relaxed l r=r := by
 exact max_eq_left (by simpa [selected] using hs)
end
end Recurrent.Reopold
