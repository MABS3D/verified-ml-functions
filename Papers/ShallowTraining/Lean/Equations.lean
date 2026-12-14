import Papers.Shared.Lean.Basic

namespace ShallowTraining
open Recurrent
noncomputable section

/-! A finite task distribution and a conditional policy. The substitution set
specifies where the trained recurrence is deployed. -/
def execute {H C : Type} (embed : C → H) (block : H → C → H) (c : C) (d : ℕ) :=
  (fun h => block h c)^[d] (embed c)
def substitute {H : Type} (base trained : H → H) (P : Finset ℕ) (start : H) : ℕ → H
  | 0 => start
  | i+1 => (if i+1 ∈ P then trained else base) (substitute base trained P start i)

def objective {n m : ℕ} (data : Vec n) (policy reward : Mat n m) :=
  ∑ x, data x * ∑ y, policy x y * reward x y
def gain (fullScore afterTraining : ℝ) := afterTraining - fullScore
def retained (base trained partialScore : ℝ) := gain base partialScore / gain base trained
def competence (shallow full : ℝ) := shallow / full
def reward (correct : Bool) (credit : ℝ) :=
  (if correct then (1:ℝ) else 0)/2 + credit/2
def cutoff (score : ℝ) : Prop := 0.7 ≤ score
def paired (a b : ℝ) := 100*(a-b)
def nonInferior (lower ε : ℝ) : Prop := -ε ≤ lower
def substitutionGain (mean baseline : ℝ) := mean - baseline
theorem all_sites (a b : ℝ) (h : a < b) : retained a b b = 1 :=
  div_self (sub_ne_zero.mpr h.ne')
theorem none_sites (a b : ℝ) : retained a b a = 0 := by simp [retained, gain]
theorem bounded (b : Bool) (r : ℝ) (hr : r ∈ Set.Icc (0:ℝ) 1) :
    reward b r ∈ Set.Icc (0:ℝ) 1 := by
  obtain ⟨hl,hu⟩ := hr
  cases b <;> simp only [reward, Set.mem_Icc] <;> norm_num <;> constructor <;> linarith
theorem one_step {H C : Type} (e : C → H) (f : H → C → H) (c : C) :
    execute e f c 1 = f (e c) c := rfl

end
end ShallowTraining
