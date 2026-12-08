import Papers.Shared.Lean.Basic
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.Jensen

/-! Finite expectations, predictive mixtures and logarithmic loss. -/

namespace Uncertainty
open scoped BigOperators
noncomputable section

def mean {I : Type*} [Fintype I] (w x : I → ℝ) : ℝ := ∑ i, w i * x i

def uniform (n : ℕ) : Fin n → ℝ := fun _ => 1 / n

def mixture {M Y : Type*} [Fintype M] (w : M → ℝ) (p : M → Y → ℝ) (y : Y) : ℝ :=
  mean w (fun m => p m y)

def entropy {Y : Type*} [Fintype Y] (p : Y → ℝ) : ℝ :=
  ∑ y, Real.negMulLog (p y)

def crossEntropy {Y : Type*} [Fintype Y] (p q : Y → ℝ) : ℝ :=
  -∑ y, p y * Real.log (q y)

/-- Probability-domain KL. The log-difference form gives zero contribution at zero mass. -/
def kl {Y : Type*} [Fintype Y] (p q : Y → ℝ) : ℝ :=
  ∑ y, p y * (Real.log (p y) - Real.log (q y))

def supportIncluded {Y : Type*} (p q : Y → ℝ) : Prop :=
  ∀ y, 0 < p y → 0 < q y

/-- Extended divergence preserves the infinite value of a missing reference category. -/
def klExtended {Y : Type*} [Fintype Y] (p q : Y → ℝ) : WithTop ℝ := by
  classical
  exact if supportIncluded p q then ↑(kl p q) else ⊤

theorem klExtended_of_support {Y : Type*} [Fintype Y] {p q : Y → ℝ}
    (h : supportIncluded p q) : klExtended p q = ↑(kl p q) := by
  simp [klExtended, h]

theorem klExtended_missing_support {Y : Type*} [Fintype Y] (p q : Y → ℝ) (y : Y)
    (hp : 0 < p y) (hq : q y ≤ 0) : klExtended p q = ⊤ := by
  have h : ¬ supportIncluded p q := fun hs => (not_lt_of_ge hq) (hs y hp)
  simp [klExtended, h]

theorem kl_ratio {Y : Type*} [Fintype Y] (p q : Y → ℝ)
    (hp : ∀ y, 0 < p y) (hq : ∀ y, 0 < q y) :
    kl p q = ∑ y, p y * Real.log (p y / q y) := by
  apply Finset.sum_congr rfl
  intro y _
  rw [Real.log_div (hp y).ne' (hq y).ne']

theorem crossEntropy_split {Y : Type*} [Fintype Y] (p q : Y → ℝ) :
    crossEntropy p q = entropy p + kl p q := by
  unfold crossEntropy entropy kl
  rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro y _
  simp only [Real.negMulLog]
  ring

theorem kl_self {Y : Type*} [Fintype Y] (p : Y → ℝ) : kl p p = 0 := by
  simp [kl]

theorem kl_nonneg {Y : Type*} [Fintype Y] (p q : Y → ℝ)
    (hp : ∀ y, 0 < p y) (hq : ∀ y, 0 < q y) (hm : ∑ y, p y = ∑ y, q y) :
    0 ≤ kl p q := by
  have atom (y : Y) : p y - q y ≤ p y * (Real.log (p y) - Real.log (q y)) := by
    have h := Real.log_le_sub_one_of_pos (div_pos (hq y) (hp y))
    rw [Real.log_div (hq y).ne' (hp y).ne'] at h
    have h' := mul_le_mul_of_nonneg_left h (hp y).le
    have hprod : p y * (q y / p y - 1) = q y - p y := by
      field_simp [(hp y).ne']
    rw [hprod] at h'
    linarith
  have h := Finset.sum_le_sum (s := Finset.univ) (fun y _ => atom y)
  rw [Finset.sum_sub_distrib, hm, sub_self] at h
  exact h

theorem mixture_positive {M Y : Type*} [Fintype M] (w : M → ℝ) (p : M → Y → ℝ)
    (hw : ∀ m, 0 ≤ w m) (hs : ∑ m, w m = 1) (hp : ∀ m y, 0 < p m y) :
    ∀ y, 0 < mixture w p y := by
  intro y
  have exists_pos : ∃ m, 0 < w m := by
    by_contra! h
    have hzero : ∀ m, w m = 0 := fun m => le_antisymm (h m) (hw m)
    simp [hzero] at hs
  obtain ⟨m, hm⟩ := exists_pos
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hw i) (hp i y).le)
    ⟨m, Finset.mem_univ _, mul_pos hm (hp m y)⟩

theorem mixture_sum {M Y : Type*} [Fintype M] [Fintype Y] (w : M → ℝ) (p : M → Y → ℝ)
    (hp : ∀ m, ∑ y, p m y = 1) : ∑ y, mixture w p y = ∑ m, w m := by
  unfold mixture mean
  rw [Finset.sum_comm]
  simp [← Finset.mul_sum, hp]

theorem mean_crossEntropy {M Y : Type*} [Fintype M] [Fintype Y]
    (w : M → ℝ) (p : M → Y → ℝ) (q : Y → ℝ) :
    mean w (fun i => crossEntropy (p i) q) = crossEntropy (mixture w p) q := by
  calc
    _ = -(∑ i, ∑ j, (w i * p i j) * Real.log (q j)) := by
      simp only [mean, crossEntropy, mul_neg, Finset.sum_neg_distrib, Finset.mul_sum, mul_assoc]
    _ = -(∑ j, ∑ i, (w i * p i j) * Real.log (q j)) := by rw [Finset.sum_comm]
    _ = _ := by simp only [crossEntropy, mixture, mean, Finset.sum_mul]

def mutualInformation {M Y : Type*} [Fintype M] [Fintype Y] (w : M → ℝ) (p : M → Y → ℝ) : ℝ :=
  entropy (mixture w p) - mean w (fun i => entropy (p i))

theorem mean_kl_split {M Y : Type*} [Fintype M] [Fintype Y]
    (w : M → ℝ) (p : M → Y → ℝ) (q : Y → ℝ) :
    mean w (fun i => kl (p i) q) = mutualInformation w p + kl (mixture w p) q := by
  have eq (a b : Y → ℝ) : kl a b = crossEntropy a b - entropy a := by
    rw [crossEntropy_split]
    ring
  simp only [eq, mutualInformation, mean, mul_sub, Finset.sum_sub_distrib]
  have h := mean_crossEntropy w p q
  unfold mean at h
  rw [h]
  ring

theorem mutual_eq_mean_kl {M Y : Type*} [Fintype M] [Fintype Y] (w : M → ℝ) (p : M → Y → ℝ) :
    mutualInformation w p = mean w (fun i => kl (p i) (mixture w p)) := by
  rw [mean_kl_split, kl_self, add_zero]

theorem mixture_minimizes_mean_kl {M Y : Type*} [Fintype M] [Fintype Y]
    (w : M → ℝ) (p : M → Y → ℝ) (q : Y → ℝ)
    (hw : ∀ m, 0 ≤ w m) (hs : ∑ m, w m = 1)
    (hp : ∀ m y, 0 < p m y) (hq : ∀ y, 0 < q y)
    (hn : ∀ m, ∑ y, p m y = 1) (hqn : ∑ y, q y = 1) :
    mean w (fun i => kl (p i) (mixture w p)) ≤ mean w (fun i => kl (p i) q) := by
  rw [← mutual_eq_mean_kl, mean_kl_split]
  exact le_add_of_nonneg_right (kl_nonneg _ _ (mixture_positive w p hw hs hp) hq
    (by rw [mixture_sum w p hn, hs, hqn]))

def populationVariance {I : Type*} [Fintype I] (w x : I → ℝ) : ℝ :=
  mean w fun i => (x i - mean w x) ^ 2

def covariance {I : Type*} [Fintype I] (w x y : I → ℝ) : ℝ :=
  mean w fun i => (x i - mean w x) * (y i - mean w y)

theorem variance_eq_covariance {I : Type*} [Fintype I] (w x : I → ℝ) :
    populationVariance w x = covariance w x x := by simp [populationVariance, covariance, pow_two]

def binaryLaw (p : ℝ) (x : Bool) : ℝ := if x then p else 1 - p
def binaryEntropy (p : ℝ) : ℝ := entropy (binaryLaw p)

end
end Uncertainty
