import Papers.Shared.Lean.Basic
namespace Recurrent.WSD
noncomputable section
def rate (η warm stop s : ℝ) (decay : ℝ → ℝ) :=
 if s<warm then η*s/warm else if s≤stop then η else η*decay (s-stop)
theorem plateau (η w t s : ℝ) (d : ℝ → ℝ) (hw : w≤s) (ht : s≤t) :
 rate η w t s d=η := by simp [rate,not_lt.mpr hw,ht]
def loss (n d cn cd a b l : ℝ) := cn*n^(-a)+cd*d^(-b)+l
def optimumRatio (compute cn cd a b : ℝ) :=
 ((a*cn/(b*cd))^(1/(a+b)))^2 * (compute/6)^((b-a)/(a+b))
theorem equal_exponents (c cn cd a : ℝ) :
 optimumRatio c cn cd a a = ((a*cn/(a*cd))^(1/(a+a)))^2 := by simp [optimumRatio]
end
end Recurrent.WSD
