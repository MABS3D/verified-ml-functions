import Papers.Shared.Lean.Basic
namespace Recurrent.CODI
noncomputable section
open scoped BigOperators
def nll {n} (p : Vec n) := -(∑ i,Real.log (p i))/(n:ℝ)
def kd {n} (teacher student : Vec n) := (∑ i,|teacher i-student i|)/(n:ℝ)
def objective (a b c s d t : ℝ) := a*s + b*d + c*t
theorem kd_self {n} (x : Vec n) : kd x x=0 := by simp [kd]
def linearAttention (vk : List (ℝ × ℝ)) (q : ℝ) := (vk.map (fun p => p.1*p.2*q)).sum
theorem reason_split (a b : List (ℝ × ℝ)) (q : ℝ) :
 linearAttention (a++b) q = linearAttention a q+linearAttention b q := by simp [linearAttention]
end
end Recurrent.CODI
