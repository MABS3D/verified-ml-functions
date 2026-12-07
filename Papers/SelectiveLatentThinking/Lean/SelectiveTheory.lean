import Papers.SelectiveLatentThinking.Lean.Selective
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
namespace Recurrent.Selective.Theory
noncomputable section
open scoped BigOperators
open MeasureTheory
def crossEntropy {n} (p q : Vec n) := -∑ j, p j * Real.log (q j)
def bernoulliCE (y z w : ℝ) :=
  -w * (y * Real.log (sigmoid z) + (1-y) * Real.log (1-sigmoid z))
def reliable {v} (draftBest baseBest : Fin v) (draftTop baseTop : Finset (Fin v)) :=
  draftBest ∈ baseTop ∧ baseBest ∈ draftTop
def mixture {d v k} (E : Mat v d) (ids : Fin k → Fin v) (p : Vec k) : Vec d := fun j =>
  ∑ i, p i * E (ids i) j
def truncatedKL {v k} (t : Vec k) (s : Vec v) (ids : Fin k → Fin v) :=
  ∑ i, t i * (Real.log (t i) - Real.log (s (ids i)))
def optimal {k} (score cost : Vec k) (price : ℝ) (i : Fin k) :=
  ∀ j, score i + price * cost i ≤ score j + price * cost j
/-- Eq. 13. Raising the price cannot increase the optimal route's cost, even at ties. -/
theorem optimal_cost_antitone {k} (score cost : Vec k) {a b : ℝ} (hab : a < b) {i j : Fin k}
    (hi : optimal score cost a i) (hj : optimal score cost b j) : cost j ≤ cost i := by
  by_contra! h
  have hp := mul_pos (sub_pos.mpr hab) (sub_pos.mpr h)
  have h₁ := hi j
  have h₂ := hj i
  nlinarith
def gelu (x : ℝ) := x * (∫ t in Set.Iic x, Real.exp (-t^2/2)) / Real.sqrt (2*Real.pi)
def routeLogits {d m k} (W₁ : Mat m d) (b₁ : Vec m) (W₂ : Mat k m) (b₂ : Vec k)
    (h : Vec d) : Vec k := fun i =>
  dot (W₂ i) (fun j => gelu (dot (W₁ j) h + b₁ j)) + b₂ i
def lora {d r v} (A : Mat r d) (B : Mat v r) (h : Vec d) (z : Vec v) (s : ℝ) : Vec v :=
  fun i => z i + s * dot (B i) (mv A h)
def perturbed {n} (q ξ : Vec n) (T : ℝ) : Vec n := softmax (fun i => (Real.log (q i)+ξ i)/T)
def joint {k v} (gate : Vec k) (emission : Mat k v) (i : Fin k) (j : Fin v) :=
  gate i * emission i j
theorem log_joint {k v} (g : Vec k) (e : Mat k v) (i : Fin k) (j : Fin v)
    (hg : 0 < g i) (he : 0 < e i j) :
    Real.log (joint g e i j) = Real.log (g i) + Real.log (e i j) :=
  Real.log_mul hg.ne' he.ne'
def advantage {n} (r : Vec n) (sd : ℝ) : Vec n := fun i => (r i - (∑ j, r j)/n)/sd
theorem advantages_sum_zero {n} (hn : 0<n) (r : Vec n) (sd : ℝ) : (∑ i, advantage r sd i) = 0 := by
  simp only [advantage, ← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have h : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp
  ring
def latentFraction (latent think : ℕ) : ℝ := (latent:ℝ)/think
def phaseReward (correct : Bool) (price ℓ : ℝ) := (if correct then 1 else 0) - price*(1-ℓ)
theorem correct_reward_cost (price a b : ℝ) :
    phaseReward true price a - phaseReward true price b = price*(a-b) := by
  simp only [phaseReward, if_true]
  ring
end
end Recurrent.Selective.Theory
