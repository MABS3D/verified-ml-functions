import Papers.Shared.Lean.Basic

namespace QueryHandoff
open Recurrent
noncomputable section

variable {d h n : ℕ}

def qkv (rot : Vec h → Vec h) (wq wk wv : Mat h d) (x : Vec d) :=
  (rot (mv wq x), rot (mv wk x), mv wv x)
def patch (mask : Fin n → Bool) (x donor : Mat n d) : Mat n d :=
  fun i => if mask i then donor i else x i
def phase (recipient donor : ℤ) (freq : ℝ) := ((recipient-donor : ℤ) : ℝ) * freq
def rotate (u v θ : ℝ) :=
  (u*Real.cos θ - v*Real.sin θ, v*Real.cos θ + u*Real.sin θ)
def mean (x : Vec n) := (∑ i, x i) / n
def change (early late : Vec n) := late - early
def gain (two a b : Vec n) := mean (fun i => two i - max (a i) (b i))
def retained (base late frozen : ℝ) := (frozen-base)/(late-base)
def damage (two a b : ℝ) := two - max a b
def selectivity (target givenDrop : ℝ) := target - givenDrop
def margin (correct other : ℝ) := correct - other
def rescue (early late patched : Vec n) :=
  let targets := fun i => (1 - early i)*late i
  (∑ i, targets i * patched i) / ∑ i, targets i
def deltaRescue (early late same shuffled : Vec n) :=
  rescue early late same - rescue early late shuffled

theorem untouched (mask : Fin n → Bool) (x donor : Mat n d) (i : Fin n)
    (hi : mask i = false) : patch mask x donor i = x i := by simp [patch, hi]

theorem retained_all (base late : ℝ) (hne : late ≠ base) :
    retained base late late = 1 := div_self (sub_ne_zero.mpr hne)

theorem gain_swap (t a b : Vec n) : gain t a b = gain t b a := by
  simp [gain, max_comm]

def eligible (first second : Fin n → Bool) := ∀ i, first i = true ∧ second i = true
def passes (lower gainComp : ℝ) := 0 < lower ∧ 0 < gainComp

theorem neutral_patch (a : Fin n → Bool) (x : Mat n d) : patch a x x = x := by
  funext i
  simp [patch]

end
end QueryHandoff
