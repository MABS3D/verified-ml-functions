import Papers.Shared.Lean.Basic
namespace Recurrent.Selective
noncomputable section
def accepted (τ : ℝ) (x : List ℝ) := x.takeWhile (fun z => decide (τ<z))
theorem safe_prefix (τ : ℝ) (x : List ℝ) (v : ℝ) (hv : v ∈ accepted τ x) : τ<v := by
 unfold accepted at hv
 induction x with
 | nil => simp at hv
 | cons a xs ih =>
   by_cases ha : τ<a
   · simp [List.takeWhile,ha] at hv
     rcases hv with rfl | hv
     · exact ha
     · exact ih hv
   · simp [List.takeWhile,ha] at hv
def gate {d} (w h : Vec d) (b : ℝ) := dot w h+b
def reward (ok : Bool) (a b cost : ℝ) := if ok then a-b*cost else 0
def dual (v η goal actual : ℝ) := max 0 (v+η*(goal-actual))
def clipped (r a ε c : ℝ) :=
 let s := min (r*a) (max (1-ε) (min (1+ε) r)*a)
 if 0≤a then s else max s (c*a)
theorem dual_nonneg (v η goal actual : ℝ) : 0≤dual v η goal actual := le_max_left ..
end
end Recurrent.Selective
