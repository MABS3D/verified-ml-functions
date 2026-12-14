import Papers.Shared.Lean.Basic

namespace LoopMax
open Recurrent
noncomputable section

variable {v n d : ℕ}
def recur {H : Type} (f : H → H) (j : H → H → H) (u : H) (r : ℕ) :=
  (fun h => f (j h u))^[r] u
def accept (p q : ℝ) := if q = 0 then (0 : ℝ) else min 1 (p/q)
def excess (p q : Vec v) : Vec v := fun i => max (p i-q i) 0
def residual (p q : Vec v) : Vec v := fun i => excess p q i / ∑ j, excess p q j
def tokens (x mask : ℕ) (B : ℕ) := x :: List.replicate (B-1) mask
def attention (q : Vec d) (k val : Mat n d) : Vec d :=
  let weights := softmax (fun i => dot q (k i) / Real.sqrt d)
  fun j => ∑ i, weights i * val i j
def distill (p q : Vec v) (y : Fin v) (w : ℝ) :=
  -w*Real.log (q y) + (1-w)*∑ i, |p i-q i|
def decay (j : ℕ) (γ : ℝ) := Real.exp (-((j:ℝ)-1)/γ)
def blockLoss (loss : Vec n) (γ : ℝ) := ∑ i, decay (i.val+1) γ * loss i
def shallow (q s : Vec v) (y : Fin v) := accept (s y) (q y)
def verifyCost (blocks d R : ℕ) := blocks*d+(R-d)
def acceptanceLength (prefixes : List ℕ) := prefixes.sum
def throughput (tokens seconds : ℝ) := tokens/seconds
theorem correction (p q : ℝ) : min p q + max (p-q) 0 = p := by
  rcases le_total p q with h|h
  · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), add_zero]
  · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]
    ring
theorem accepted_mass (p q : ℝ) (hq : 0 < q) : q * accept p q = min p q := by
  simp only [accept, if_neg hq.ne']
  rcases le_total p q with h|h
  · rw [min_eq_left h, min_eq_right ((div_le_one hq).mpr h)]
    field_simp
  · rw [min_eq_right h, min_eq_left ((one_le_div hq).mpr h), mul_one]
theorem work_saved (m d R : ℕ) (h : d ≤ R) :
    verifyCost (m+1) d R + m*(R-d) = (m+1)*R := by
  unfold verifyCost
  rw [show (m+1)*d = m*d+d by ring, add_assoc (m*d) d (R-d), Nat.add_sub_of_le h]
  rw [show m*d+R+m*(R-d)=m*(d+(R-d))+R by ring, Nat.add_sub_of_le h]
  ring

def acceptanceMass (p q : Vec v) : Vec v := fun i => min (p i) (q i)
def rejection (p q : Vec v) := ∑ j, excess p q j
def verifyMass (incoming p law : Vec v) : Vec v :=
  let keep := fun i => incoming i * accept (p i) (law i)
  fun j => keep j + (∑ i, (incoming i-keep i)) * residual p law j
def suffix (q s p chosen : Vec v) :=
  verifyMass (acceptanceMass s q) p chosen + verifyMass (excess s q) p s
def proposal (q s : ℕ → Vec v) (threshold i : ℕ) (passed : Bool) :=
  if passed && threshold ≤ i then s i else q i
def tv (p q : Vec v) := (∑ j, |p j-q j|)/2
def blockRatio (blocks d R : ℕ) := ((blocks*R:ℕ):ℝ)/verifyCost blocks d R
def meanLength (total rounds : ℕ) := (total:ℝ)/rounds

end
end LoopMax
