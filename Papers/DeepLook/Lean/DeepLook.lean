import Papers.Shared.Lean.Basic
namespace Recurrent.DeepLook
noncomputable section
open scoped BigOperators
def score {k : ℕ} (p : Vec k) := -(∑ i, Real.log (p i))/(k:ℝ)
def mean {n : ℕ} (x : Vec n) := (∑ i, x i)/(n:ℝ)
def latched (before : Bool) (x τ δ : ℝ) : Bool :=
 if before then decide (x < (1+δ)*τ) else decide (x ≤ τ)
def clip (a b x : ℝ) := max a (min b x)
def ratio (lo hi base s gap : ℝ) :=
 clip lo hi ((lo + clip 0 1 (gap/s)*(hi-lo)+base)/2)
def qualified (alc curr τ : ℝ) := alc≥τ ∧ alc>curr
theorem ratio_bounded (lo hi base s gap : ℝ) (h : lo≤hi) :
 lo≤ratio lo hi base s gap ∧ ratio lo hi base s gap≤hi := by
 exact ⟨le_max_left ..,max_le h (min_le_left ..)⟩
theorem release (x τ δ : ℝ) (h : (1+δ)*τ≤x) : latched true x τ δ=false := by
 simp [latched,not_lt.mpr h]
end
end Recurrent.DeepLook
