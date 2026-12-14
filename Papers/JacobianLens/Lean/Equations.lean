import Papers.Shared.Lean.Basic

namespace JacobianLens
open Recurrent
noncomputable section

variable {d n k t v : ℕ}

def average (jac : Fin n → Mat t d) : Mat t d := fun i j => (∑ b, jac b i j) / n
def readout (u : Mat v t) (jac : Mat t d) (h : Vec d) := mv u (mv jac h)
def direction (jac : Mat t d) (u : Vec t) : Vec d :=
  let p : Vec d := fun j => ∑ i, jac i j * u i
  fun j => p j / Real.sqrt (dot p p)
def transfer (h a b : Vec d) := h - dot h a • a + dot h a • b
def ouro (s i : ℕ) := 48*s+i
def huginn (s i : ℕ) := 2+4*s+i
def rank (scores : Vec v) (token : Fin v) :=
  1 + (Finset.univ.filter fun i => scores token < scores i).card
def margin (target : ℝ) (controls : Vec k) := target - (∑ j, controls j) / k
def projection (h w : Vec d) := dot w h / dot h h
def cancel (h w : Vec d) := dot w h / Real.sqrt (dot w w * dot h h)
def erase (h : Vec d) (q : Mat k d) : Vec d :=
  fun i => h i - ∑ j, dot h (q j) * q j i
def occupied (h : Vec d) (r : ℕ) (weight : ℝ) :=
  r < 25 ∧ weight > 0.05 * Real.sqrt (dot h h)
def pursuit (x g : Vec v) (res step : Vec d) := x + (dot res step / dot step step) • g
def r2 (truth fit : Fin n → Vec d) :=
  let μ : Vec d := fun j => (∑ i, truth i j) / n
  1 - (∑ i, dot (truth i - fit i) (truth i - fit i)) /
      (∑ i, dot (truth i - μ) (truth i - μ))

theorem same_direction (h a : Vec d) : transfer h a a = h := by
  simp [transfer]

theorem removes_aligned (a b : Vec d) (ha : dot a a = 1) :
    transfer a a b = b := by simp [transfer, ha]

def readable (scores : Mat n v) (token : Fin v) :=
  ∃ i, rank (scores i) token ≤ 10

theorem best_is_first (scores : Vec v) (token : Fin v)
    (best : ∀ i, scores i ≤ scores token) : rank scores token = 1 := by
  have empty : (Finset.univ.filter fun i => scores token < scores i) = ∅ := by
    ext i
    simp [not_lt.mpr (best i)]
  simp [rank, empty]

end
end JacobianLens
