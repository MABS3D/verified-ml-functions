import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Nat.Prime.Defs
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

/-! Real-valued specifications. Finite coordinates keep shape errors out of the equations. -/
namespace Recurrent
noncomputable section
open scoped BigOperators
abbrev Vec (d : ℕ) := Fin d → ℝ
abbrev Mat (m n : ℕ) := Fin m → Vec n
def dot {d} (x y : Vec d) : ℝ := ∑ i, x i * y i
def mv {m n} (w : Mat m n) (x : Vec n) : Vec m := fun i => dot (w i) x
def sigmoid (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))
def silu (x : ℝ) : ℝ := x * sigmoid x
def rms {d} (g : Vec d) (ε : ℝ) (x : Vec d) : Vec d :=
  fun i => g i * x i / Real.sqrt (dot x x / d + ε)
def softmax {d} (x : Vec d) : Vec d :=
  fun i => Real.exp (x i) / ∑ j, Real.exp (x j)
theorem sigmoid_range (x : ℝ) : 0 < sigmoid x ∧ sigmoid x < 1 := by
  have h := Real.exp_pos (-x)
  constructor
  · unfold sigmoid
    positivity
  · unfold sigmoid
    apply (div_lt_one (by positivity)).2
    linarith

end
end Recurrent
