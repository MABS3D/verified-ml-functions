import Papers.Shared.Lean.Basic
namespace Recurrent.Stacking
def stack {α} (layers : List (α → α)) (k : ℕ) := (List.replicate k layers).flatten
theorem double_depth {α} (f : List (α → α)) : (stack f 2).length=2*f.length := by
 simp [stack,two_mul]
theorem split_column (a b w x : ℝ) (h : a+b=1) :
 a*w*x+b*w*x=w*x := by linear_combination w*x*h
theorem grow_zero (w a x : ℝ) : w*x+a*0=w*x := by ring
noncomputable def speedup (scratch grown : ℝ) := scratch/grown-1
end Recurrent.Stacking
