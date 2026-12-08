import Papers.Shared.Lean.Uncertainty
import Papers.Shared.Lean.SelectiveMetrics
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! Contextual QA feature gaps, including the log-partition bound in Appendix A.2. -/

namespace FeatureGaps
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

theorem uncertainty_split {v : ℕ} (truth actual : Vec v) :
    crossEntropy truth actual = entropy truth + kl truth actual :=
  crossEntropy_split _ _

def steeringRisk {X : Type*} [Fintype X] {v : ℕ} (mass : X → ℝ)
    (truth steered : X → Vec v) : ℝ :=
  mean mass (fun x => kl (truth x) (steered x))

def isOptimalSteering {X S : Type*} [Fintype X] {v : ℕ} (mass : X → ℝ) (truth : X → Vec v)
    (steered : S → X → Vec v) (s : S) : Prop :=
  ∀ t, steeringRisk mass truth (steered s) ≤ steeringRisk mass truth (steered t)

def projection {v h : ℕ} (head : Mat v h) (hidden : Vec h) : Vec v :=
  softmax (mv head hidden)

def partition {v : ℕ} (logits : Vec v) : ℝ := ∑ j, Real.exp (logits j)

def logPartition {v : ℕ} (logits : Vec v) : ℝ := Real.log (partition logits)

theorem partition_pos {v : ℕ} [Nonempty (Fin v)] (x : Vec v) : 0 < partition x :=
  Finset.sum_pos (fun i _ => Real.exp_pos (x i)) Finset.univ_nonempty

theorem softmax_sum {v : ℕ} [Nonempty (Fin v)] (x : Vec v) : ∑ j, softmax x j = 1 := by
  change (∑ j, Real.exp (x j) / partition x) = 1
  rw [← Finset.sum_div]
  exact div_self (partition_pos x).ne'

theorem log_softmax {v : ℕ} [Nonempty (Fin v)] (x : Vec v) (j : Fin v) :
    Real.log (softmax x j) = x j - logPartition x := by
  change Real.log (Real.exp (x j) / partition x) = _
  rw [Real.log_div (Real.exp_ne_zero _) (partition_pos x).ne', Real.log_exp]
  rfl

theorem log_partition_le {v : ℕ} [Nonempty (Fin v)] (x y : Vec v) (r : ℝ)
    (h : ∀ j, x j ≤ y j + r) : logPartition x ≤ logPartition y + r := by
  have compare : partition x ≤ partition y * Real.exp r := by
    unfold partition
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => by rw [← Real.exp_add]; exact Real.exp_le_exp.mpr (h j)
  have compareLog := Real.log_le_log (partition_pos x) compare
  rw [Real.log_mul (partition_pos y).ne' (Real.exp_ne_zero r), Real.log_exp] at compareLog
  exact compareLog

theorem kl_softmax_expansion {v : ℕ} [Nonempty (Fin v)] (x y : Vec v) :
    kl (softmax x) (softmax y) =
      (∑ j, softmax x j * (x j - y j)) + (logPartition y - logPartition x) := by
  calc
    _ = ∑ j, softmax x j * ((x j - y j) + (logPartition y - logPartition x)) := by
      unfold kl
      apply Finset.sum_congr rfl
      intro j _
      rw [log_softmax, log_softmax]
      ring
    _ = _ := by
      simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul _ _ (logPartition y - logPartition x),
        softmax_sum, one_mul]

theorem kl_softmax_bound {v : ℕ} [Nonempty (Fin v)] (x y : Vec v) (r : ℝ)
    (h : ∀ j, |x j - y j| ≤ r) : kl (softmax x) (softmax y) ≤ 2 * r := by
  have linear : (∑ j, softmax x j * (x j - y j)) ≤ r := by
    calc
      _ ≤ ∑ j, softmax x j * r := Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left ((abs_le.mp (h j)).2)
          (div_nonneg (Real.exp_pos _).le (partition_pos x).le)
      _ = r := by rw [← Finset.sum_mul, softmax_sum, one_mul]
  have normalizer := log_partition_le y x r fun j => by linarith [(abs_le.mp (h j)).1]
  rw [kl_softmax_expansion]
  linarith

theorem projection_kl_bound {v h : ℕ} [Nonempty (Fin v)] (head : Mat v h)
    (target actual : Vec h) (operatorNorm hiddenGap : ℝ)
    (normBound : ∀ j, |mv head target j - mv head actual j| ≤ operatorNorm * hiddenGap) :
    kl (projection head target) (projection head actual) ≤ 2 * operatorNorm * hiddenGap := by
  have h := kl_softmax_bound (mv head target) (mv head actual) (operatorNorm * hiddenGap) normBound
  simpa [projection, mul_assoc] using h

def featureCombination {f d : ℕ} (features : Mat f d) (coefficients : Vec f) : Vec d :=
  fun j => ∑ i, coefficients i * features i j

theorem feature_gap_expanded {f d : ℕ} (features : Mat f d) (α β : Vec f) :
    featureCombination features β - featureCombination features α =
      featureCombination features (β - α) := by
  funext j
  simp [featureCombination, sub_mul, Finset.sum_sub_distrib]

theorem scaled_gap {f d : ℕ} (features : Mat f d) (α w : Vec f) :
    featureCombination features (fun i => w i * α i - α i) =
      featureCombination features (fun i => (w i - 1) * α i) := by
  funext j
  unfold featureCombination
  apply Finset.sum_congr rfl
  intro i _
  ring

def contrastiveRows {n d : ℕ} (direct reference : Mat n d) : Mat n d := direct - reference

def principalDirection {n d : ℕ} (rows : Mat n d) (direction : Vec d) : Prop :=
  let variance := fun u => populationVariance (uniform n) (fun i => dot (rows i) u)
  dot direction direction = 1 ∧ ∀ u, dot u u = 1 → variance u ≤ variance direction

def projectedCoefficient {tokens d : ℕ} (hidden : Mat tokens d) (direction : Vec d) : ℝ :=
  mean (uniform tokens) (fun t => dot (hidden t) direction)

def score {f : ℕ} (coef weights : Vec f) : ℝ := dot coef (fun i => weights i - 1)

def fitLoss {n f : ℕ} (features : Mat n f) (weights : Vec f) (correct : Fin n → Bool) : ℝ :=
  mean (uniform n) (fun i => SelectiveQA.binaryLogitLoss (score (features i) weights) (correct i))

def rejectionRatio (area random oracle : ℝ) : ℝ := (random - area) / (random - oracle)

def pairRankingObjective {I : Type*} [Fintype I] (mass uncertainty : I → ℝ)
    (correct : I → Bool) : ℝ :=
  mean mass (fun i => mean mass (fun j =>
    if correct i = true ∧ correct j = false ∧ uncertainty i < uncertainty j then 1 else 0))

def conditionalAUROC {I : Type*} [Fintype I] (mass uncertainty : I → ℝ)
    (correct : I → Bool) : ℝ :=
  let ordered := mean mass (fun i => mean mass (fun j =>
    if correct i = true ∧ correct j = false then
      if uncertainty i < uncertainty j then 1 else if uncertainty i = uncertainty j then 1 / 2 else 0
    else 0))
  ordered / (mean mass (fun i => if correct i then 1 else 0) *
    mean mass (fun i => if correct i then 0 else 1))

def residualState {layers d : ℕ} (output : Mat layers d) : Vec d := fun j => ∑ l, output l j

def layeredRepresentation {layers f d : ℕ}
    (directions : Fin layers → Mat f d) (coefficients : Mat layers f) : Vec d :=
  residualState (fun l => featureCombination (directions l) (coefficients l))

theorem layered_feature_gap {layers f d : ℕ} (directions : Fin layers → Mat f d)
    (actual ideal : Mat layers f) :
    layeredRepresentation directions ideal - layeredRepresentation directions actual =
      layeredRepresentation directions (ideal - actual) := by
  funext j
  change (∑ l, featureCombination (directions l) (ideal l) j) -
        (∑ l, featureCombination (directions l) (actual l) j) =
        ∑ l, featureCombination (directions l) (ideal l - actual l) j
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro l _
  exact congrFun (feature_gap_expanded (directions l) (actual l) (ideal l)) j

def featureNorm {d : ℕ} (gap : Vec d) : ℝ := Real.sqrt (dot gap gap)

def restrictedFeatureGap {f d : ℕ} (chosen : Finset (Fin f)) (direction : Mat f d)
    (actual ideal : Vec f) : Vec d :=
  fun j => ∑ i ∈ chosen, (ideal i - actual i) * direction i j

def restrictionError {f d : ℕ} (chosen : Finset (Fin f)) (direction : Mat f d) (actual ideal : Vec f) : ℝ :=
  |featureNorm (featureCombination direction (ideal - actual)) -
    featureNorm (restrictedFeatureGap chosen direction actual ideal)|

theorem log_partition_directional_derivative {v : ℕ} [Nonempty (Fin v)] (x direction : Vec v) (t : ℝ) :
    HasDerivAt (fun s => logPartition (fun i => x i + s * direction i))
      (dot (softmax (fun i => x i + t * direction i)) direction) t := by
  let along (s : ℝ) : Vec v := fun i => x i + s * direction i
  have atom (i : Fin v) : HasDerivAt (fun s => Real.exp (along s i))
      (Real.exp (along t i) * direction i) t := by
    simpa [along] using (((hasDerivAt_id t).mul_const (direction i)).const_add (x i)).exp
  have derivative : HasDerivAt (fun s => partition (along s))
      (∑ i, Real.exp (along t i) * direction i) t :=
    HasDerivAt.fun_sum (fun i _ => atom i)
  have gradient : (∑ i, Real.exp (along t i) * direction i) / partition (along t) =
      dot (softmax (along t)) direction := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    change (Real.exp (along t i) * direction i) / partition (along t) =
      (Real.exp (along t i) / partition (along t)) * direction i
    ring
  simpa only [gradient, logPartition] using derivative.log (partition_pos (along t)).ne'

end
end FeatureGaps
