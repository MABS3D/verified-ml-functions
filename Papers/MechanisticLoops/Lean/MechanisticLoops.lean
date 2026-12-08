import Papers.GRAM.Lean.Architecture
import Mathlib.Analysis.Normed.Ring.Basic
import Mathlib.Topology.Order.Basic

open scoped BigOperators Topology
open Filter

namespace Recurrent.MechanisticLoops
noncomputable section

abbrev attention := @Gram.attentionHead

def block {E : Type*} [Add E] (n₁ n₂ n₃ n₄ attn mlp : E → E) (x : E) : E :=
  let mid := n₂ (x + attn (n₁ x))
  n₄ (mid + mlp (n₃ mid))

def stack {E : Type*} (layers : List (E → E)) (x : E) : E :=
  layers.foldl (fun s f => f s) x

theorem stack_append {E : Type*} (a b : List (E → E)) (x : E) :
    stack (a ++ b) x = stack b (stack a x) := List.foldl_append

def cycle {E X : Type*} (layers : List (E → E)) (inject : X → E → E) (input : X) (x : E) : E :=
  stack layers (inject input x)

def run {E : Type*} (f : E → E) (n : ℕ) (x : E) : E := f^[n] x

/-- Proposition 3.1 and Eqs. (5)–(9). The cut transports the fixed point to its own phase. -/
theorem rotated_fixed {E : Type*} (a b : List (E → E)) (z : E)
    (h : stack (a ++ b) z = z) :
    stack (b ++ a) (stack a z) = stack a z := by
  rw [stack_append] at h ⊢
  rw [h]

def entropy {I : Type*} (scored : Finset I) (p : I → ℝ) : ℝ :=
  -(∑ i ∈ scored, p i * Real.log (p i))

def mixing {n : ℕ} (a : Fin n → Fin n → ℝ) : ℝ :=
  (∑ i ∈ Finset.univ.filter (fun i : Fin n => 0 < i.val),
    entropy (Finset.univ.filter (fun j => j ≤ i)) (a i) / Real.log (i.val + 1)) /
    (n - 1 : ℕ)

def sinkScore {n : ℕ} (a : Fin n → Fin n → ℝ) (k : Fin n) : ℝ :=
  (∑ i, a i k) / n

def sinkRate {h n : ℕ} (a : Fin h → Fin n → Fin n → ℝ) (k : Fin n) (τ : ℝ) : ℝ :=
  ((Finset.univ.filter fun i => τ ≤ sinkScore (a i) k).card : ℝ) / h

def meanRowEntropy {n : ℕ} (a : Fin n → Fin n → ℝ) : ℝ :=
  (∑ i, entropy Finset.univ (a i)) / n

def columnConcentration {n : ℕ} (a : Fin n → Fin n → ℝ) : ℝ :=
  1 - entropy Finset.univ (sinkScore a) / Real.log n

theorem sinkScore_sum {n : ℕ} (a : Fin (n + 1) → Fin (n + 1) → ℝ)
    (h : ∀ i, ∑ j, a i j = 1) : ∑ j, sinkScore a j = 1 := by
  simp only [sinkScore, ← Finset.sum_div]
  rw [Finset.sum_comm]
  simp [h, show (n : ℝ) + 1 ≠ 0 by positivity]

def linearSlope {n : ℕ} (series : Fin n → ℝ) : ℝ :=
  let mid : ℝ := ((n : ℝ) - 1) / 2
  (∑ i, ((i.val : ℝ) - mid) * series i) / ∑ i : Fin n, ((i.val : ℝ) - mid) ^ 2

def detrend {n : ℕ} (series : Fin n → ℝ) (i : Fin n) : ℝ :=
  series i - (∑ j, series j) / n -
    linearSlope series * ((i.val : ℝ) - ((n : ℝ) - 1) / 2)

def hann (n i : ℕ) : ℝ := (1 - Real.cos (2 * Real.pi * i / ((n : ℝ) - 1))) / 2

def spectralMagnitude {n : ℕ} (series : Fin n → ℝ) (k : ℕ) : ℝ :=
  let phase := fun i : Fin n => 2 * Real.pi * k * i.val / n
  let windowed := fun i : Fin n => detrend series i * hann n i.val
  Real.sqrt ((∑ i, windowed i * Real.cos (phase i)) ^ 2 +
    (∑ i, windowed i * Real.sin (phase i)) ^ 2)

inductive LimitingBehavior
  | fixed | orbit | slider | unknown

/-- Algorithm 1 given the dominant non-DC bin returned by the spectrum. -/
def classify {n : ℕ} (series : Fin n → ℝ) (τ fraction : ℝ) (dominantBin : ℕ)
    (normSeries : Bool) : LimitingBehavior :=
  let close := (Finset.univ.filter fun i =>
    if normSeries then series i ≤ τ else 1 - τ ≤ series i).card
  let slope := if normSeries then -linearSlope series else linearSlope series
  if fraction * n ≤ close then .fixed
  else if τ / 2 ≤ 4 * spectralMagnitude series dominantBin / n ∧ 2 ≤ dominantBin then .orbit
  else if τ / n < slope then .slider else .unknown

section AttentionBound
variable {R : Type*} [NormedRing R]

def bilinear (tr : R → R) (k x : R) : R := x * k * tr x

theorem bilinear_bound (tr : R → R) (k x y : R) (b : ℝ)
    (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b) (htx : ‖tr x‖ = ‖x‖)
    (htd : ‖tr x - tr y‖ = ‖x - y‖) :
    ‖bilinear tr k x - bilinear tr k y‖ ≤ 2 * b * ‖k‖ * ‖x - y‖ := by
  have h₀ : bilinear tr k x - bilinear tr k y =
      (x - y) * k * tr x + y * k * (tr x - tr y) := by
    simp only [bilinear, sub_mul, mul_sub]
    abel
  have h₁ : ‖(x - y) * k * tr x‖ ≤ (‖x - y‖ * ‖k‖) * b := by
    refine (norm_mul_le _ _).trans ?_
    rw [htx]
    exact mul_le_mul (norm_mul_le _ _) hx (norm_nonneg _) (by positivity)
  have h₂ : ‖y * k * (tr x - tr y)‖ ≤ b * ‖k‖ * ‖x - y‖ := by
    refine (norm_mul_le _ _).trans ?_
    rw [htd]
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    exact (norm_mul_le _ _).trans (mul_le_mul_of_nonneg_right hy (norm_nonneg _))
  rw [h₀]
  refine (norm_add_le _ _).trans ((add_le_add h₁ h₂).trans ?_)
  nlinarith

variable [NormedSpace ℝ R]

def scaledScores (tr : R → R) (k : R) (d : ℝ) (x : R) : R :=
  (Real.sqrt d)⁻¹ • bilinear tr k x

/-- Proposition 3.2 and Eqs. (10)–(12), given the selected softmax Lipschitz bound. -/
theorem attention_bound {S : Type*} [NormedAddCommGroup S]
    (soft : R → S) (L : ℝ) (hL : 0 ≤ L)
    (hs : ∀ u v, ‖soft u - soft v‖ ≤ L * ‖u - v‖)
    (tr : R → R) (k x y : R) (d b : ℝ) (hd : 0 < d)
    (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b) (htx : ‖tr x‖ = ‖x‖)
    (htd : ‖tr x - tr y‖ = ‖x - y‖) :
    ‖soft (scaledScores tr k d x) - soft (scaledScores tr k d y)‖ ≤
      L * (2 * b * ‖k‖ / Real.sqrt d) * ‖x - y‖ := by
  have hi : 0 ≤ (Real.sqrt d)⁻¹ := (inv_pos.mpr (Real.sqrt_pos.mpr hd)).le
  refine (hs _ _).trans ?_
  unfold scaledScores
  rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg hi]
  refine (mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left (bilinear_bound tr k x y b hx hy htx htd) hi) hL).trans ?_
  simp only [div_eq_mul_inv]
  nlinarith

end AttentionBound

def dynamics {E X : Type*} [Add E] (linear : E → E) (inject : X → E)
    (residual : E → X → E) (x : E) (e : X) : E :=
  linear x + inject e + residual x e

/-- Proposition 3.3's deterministic implication from a uniform edge bound. -/
theorem eventually_stable (radius : ℕ → ℝ) (bound : ℝ) (hbound : bound < 1)
    (h : ∀ᶠ n in atTop, radius n ≤ bound) : ∀ᶠ n in atTop, radius n < 1 :=
  h.mono (fun _ hn => hn.trans_lt hbound)

theorem stable_edge (radius : ℕ → ℝ) (edge : ℝ) (h : Tendsto radius atTop (𝓝 edge))
    (he : edge < 1) : ∀ᶠ n in atTop, radius n < 1 := h.eventually_lt_const he

theorem residual_can_reverse_stability (x : ℝ) :
    dynamics (fun _ : ℝ => 0) (fun _ : Unit => 0) (fun y _ => 2 * y) x () = 2 * x := by
  simp [dynamics]

end
end Recurrent.MechanisticLoops
