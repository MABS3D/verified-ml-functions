import Papers.FeatureGaps.Lean.FeatureGaps

/-! Causal-invariant masking: semantic KL, cumulants and directional statistics. -/

namespace CausalInvariantMasking
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

def sequenceProbability {t : ℕ} (conditionals : Vec t) : ℝ := ∏ j, conditionals j

def meanTokenLogLikelihood {t : ℕ} (conditionals : Vec t) : ℝ :=
  mean (uniform t) (fun j => Real.log (conditionals j))

def sequencePerplexity {t : ℕ} (conditionals : Vec t) : ℝ :=
  Real.exp (-meanTokenLogLikelihood conditionals)

def isCausallyInvariant {C S Y : Type*} (causal : C → Y → ℝ)
    (original : C → S → Y → ℝ) : Prop :=
  ∀ c s y, original c s y = causal c y

def semanticLaw {Y S : Type*} [Fintype Y] [DecidableEq S] (cluster : Y → S) (law : Y → ℝ) (s : S) : ℝ :=
  ∑ y ∈ Finset.univ.filter (fun y => cluster y = s), law y

def semanticDivergence {S : Type*} [Fintype S] (original masked : S → ℝ) : ℝ := kl masked original
def extendedSemanticDivergence {S : Type*} [Fintype S] (original masked : S → ℝ) : WithTop ℝ :=
  klExtended masked original
def semanticEntropy {Y S : Type*} [Fintype Y] [Fintype S] [DecidableEq S]
    (cluster : Y → S) (law : Y → ℝ) : ℝ := entropy (semanticLaw cluster law)

def energyLaw {s : ℕ} (causal nuisance : Vec s) : Vec s :=
  softmax (fun i => -(causal i + nuisance i))

def energyPartition {s : ℕ} (causal nuisance : Vec s) : ℝ :=
  FeatureGaps.partition (fun i => -(causal i + nuisance i))

theorem causal_cancellation {s : ℕ} [Nonempty (Fin s)] (causal original masked : Vec s) (i : Fin s) :
    Real.log (energyLaw causal masked i) - Real.log (energyLaw causal original i) =
      original i - masked i + (Real.log (energyPartition causal original) -
        Real.log (energyPartition causal masked)) := by
  unfold energyLaw energyPartition
  rw [FeatureGaps.log_softmax, FeatureGaps.log_softmax]
  unfold FeatureGaps.logPartition
  ring

def exponentialMoment {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ) : ℝ :=
  mean q (fun i => Real.exp (-t * shift i))

theorem energy_partition_factor {s : ℕ} [Nonempty (Fin s)] (causal original masked : Vec s) :
    energyPartition causal original =
      energyPartition causal masked * exponentialMoment (energyLaw causal masked)
        (fun i => original i - masked i) 1 := by
  let Z := energyPartition causal masked
  have hz : Z ≠ 0 := (FeatureGaps.partition_pos _).ne'
  change (∑ i, Real.exp (-(causal i + original i))) =
    Z * ∑ i, (Real.exp (-(causal i + masked i)) / Z) * Real.exp (-(1 : ℝ) * (original i - masked i))
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  calc
    _ = Real.exp (-(causal i + masked i)) * Real.exp (-(1 : ℝ) * (original i - masked i)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    _ = _ := by field_simp [hz]

def tiltedLaw {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ) (i : S) : ℝ :=
  q i * Real.exp (-t * shift i) / exponentialMoment q shift t

def cumulant {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ) : ℝ :=
  Real.log (exponentialMoment q shift t)

theorem cumulant_at_zero {S : Type*} [Fintype S] (q shift : S → ℝ) (hs : ∑ i, q i = 1) :
    cumulant q shift 0 = 0 := by
  simp [cumulant, exponentialMoment, mean, hs]

def firstCumulantDerivative {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ) : ℝ :=
  -mean (tiltedLaw q shift t) shift

def secondCumulantDerivative {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ) : ℝ :=
  populationVariance (tiltedLaw q shift t) shift

theorem cumulant_hasDerivAt {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ)
    (h : exponentialMoment q shift t ≠ 0) :
    HasDerivAt (cumulant q shift) (firstCumulantDerivative q shift t) t := by
  have atom (i : S) : HasDerivAt (fun s => q i * Real.exp (-s * shift i))
      (q i * (Real.exp (-t * shift i) * -shift i)) t := by
    simpa using (((hasDerivAt_id t).neg.mul_const (shift i)).exp.const_mul (q i))
  have derivative : HasDerivAt (exponentialMoment q shift)
      (∑ i, q i * (Real.exp (-t * shift i) * -shift i)) t :=
    HasDerivAt.fun_sum (fun i _ => atom i)
  have first : (∑ i, q i * (Real.exp (-t * shift i) * -shift i)) / exponentialMoment q shift t =
      firstCumulantDerivative q shift t := by
    unfold firstCumulantDerivative mean tiltedLaw
    rw [Finset.sum_div, ← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  change HasDerivAt (fun s => Real.log (exponentialMoment q shift s)) _ t
  simpa only [first] using derivative.log h

theorem tilted_normalized {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ)
    (h : exponentialMoment q shift t ≠ 0) : ∑ i, tiltedLaw q shift t i = 1 := by
  simp only [tiltedLaw, ← Finset.sum_div]
  exact div_self h

theorem exact_jensen_gap {S : Type*} [Fintype S] [Nonempty S] (q shift : S → ℝ)
    (hp : ∀ i, 0 < q i) (hs : ∑ i, q i = 1) :
    kl q (tiltedLaw q shift 1) = cumulant q shift 1 + mean q shift := by
  have hpos : 0 < exponentialMoment q shift 1 :=
    Finset.sum_pos (fun i _ => mul_pos (hp i) (Real.exp_pos _)) Finset.univ_nonempty
  calc
    _ = ∑ i, q i * (shift i + cumulant q shift 1) := by
      unfold kl tiltedLaw
      apply Finset.sum_congr rfl
      intro i _
      rw [Real.log_div (mul_pos (hp i) (Real.exp_pos _)).ne' hpos.ne',
        Real.log_mul (hp i).ne' (Real.exp_ne_zero _), Real.log_exp]
      unfold cumulant
      ring
    _ = _ := by
      simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul _ _ (cumulant q shift 1), hs, one_mul, mean]
      ring

def varianceApproximation {S : Type*} [Fintype S] (q shift : S → ℝ) : ℝ :=
  populationVariance q shift / 2

def tiltedThirdCumulant {S : Type*} [Fintype S] (q shift : S → ℝ) (t : ℝ) : ℝ :=
  let law := tiltedLaw q shift t
  let center := mean law shift
  mean law (fun i => (center - shift i) ^ 3)

theorem tilted_third_bound {S : Type*} [Fintype S] (q shift : S → ℝ) (t ε : ℝ)
    (h : 0 < exponentialMoment q shift t) (hq : ∀ i, 0 ≤ q i)
    (bounded : ∀ i, |shift i| ≤ ε) : |tiltedThirdCumulant q shift t| ≤ 8 * ε ^ 3 := by
  let law := tiltedLaw q shift t
  let center := mean law shift
  have normalized : ∑ i, law i = 1 := tilted_normalized q shift t h.ne'
  have nonneg (i : S) : 0 ≤ law i :=
    div_nonneg (mul_nonneg (hq i) (Real.exp_pos _).le) h.le
  have lower : -ε ≤ center := calc
    -ε = ∑ i, law i * -ε := by rw [← Finset.sum_mul, normalized, one_mul]
    _ ≤ center := Finset.sum_le_sum (fun i _ =>
      mul_le_mul_of_nonneg_left (abs_le.mp (bounded i)).1 (nonneg i))
  have upper : center ≤ ε := calc
    center ≤ ∑ i, law i * ε := Finset.sum_le_sum (fun i _ =>
      mul_le_mul_of_nonneg_left (abs_le.mp (bounded i)).2 (nonneg i))
    _ = ε := by rw [← Finset.sum_mul, normalized, one_mul]
  change |∑ i, law i * (center - shift i) ^ 3| ≤ _
  calc
    _ ≤ ∑ i, |law i * (center - shift i) ^ 3| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, law i * (2 * ε) ^ 3 := by
      apply Finset.sum_le_sum
      intro i _
      rw [abs_mul, abs_of_nonneg (nonneg i), abs_pow]
      apply mul_le_mul_of_nonneg_left _ (nonneg i)
      have interval := abs_le.mp (bounded i)
      exact pow_le_pow_left₀ (abs_nonneg _) (abs_le.mpr ⟨by linarith, by linarith⟩) 3
    _ = _ := by
      rw [← Finset.sum_mul, normalized, one_mul]
      ring

def taylorCumulant {S : Type*} [Fintype S] (q shift : S → ℝ) (ξ : ℝ) : ℝ :=
  -mean q shift + varianceApproximation q shift + tiltedThirdCumulant q shift ξ / 6

theorem semantic_taylor_bound {S : Type*} [Fintype S] (q shift : S → ℝ) (ξ ε : ℝ)
    (hTaylor : cumulant q shift 1 = taylorCumulant q shift ξ)
    (hThird : |tiltedThirdCumulant q shift ξ| ≤ 8 * ε ^ 3) :
    |cumulant q shift 1 + mean q shift - varianceApproximation q shift| ≤
      (4 / 3) * ε ^ 3 := by
  rw [hTaylor, taylorCumulant]
  have h : -mean q shift + varianceApproximation q shift + tiltedThirdCumulant q shift ξ / 6 +
      mean q shift - varianceApproximation q shift = tiltedThirdCumulant q shift ξ / 6 := by ring
  rw [h, abs_div, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 6)]
  linarith

def expectedEmbedding {v d : ℕ} (law : Vec v) (embedding : Mat v d) : Vec d :=
  fun j => mean law (fun i => embedding i j)

def cosineDrift {d : ℕ} (sample center : Vec d) : ℝ :=
  1 - dot sample center / (Real.sqrt (dot sample sample) * Real.sqrt (dot center center))

def expectedEmbeddingDrift {k t : ℕ} (observed : Fin k → Finset (Fin t))
    (drift : Fin k → Fin t → ℝ) : ℝ :=
  mean (uniform k) (fun i => ∑ j ∈ observed i, drift i j)

def vmfNormalizer (besselI : ℝ → ℝ → ℝ) (d : ℕ) (κ : ℝ) : ℝ :=
  let order := (d : ℝ) / 2 - 1
  Real.rpow κ order / (Real.rpow (2 * Real.pi) ((d : ℝ) / 2) * besselI order κ)

def vmfMeanLength (besselI : ℝ → ℝ → ℝ) (d : ℕ) (κ : ℝ) : ℝ :=
  besselI ((d : ℝ) / 2) κ / besselI ((d : ℝ) / 2 - 1) κ

def vmfDensity {d : ℕ} (normalizer κ : ℝ) (μ z : Vec d) : ℝ :=
  normalizer * Real.exp (κ * dot μ z)

def vmfExpectedVector {d : ℕ} (meanLength : ℝ) (μ : Vec d) : Vec d :=
  fun j => meanLength * μ j

def vmfKLFromMoments {d : ℕ} (κ : ℝ) (μQ μP expectation : Vec d) : ℝ :=
  κ * dot (μQ - μP) expectation

theorem vmf_kl_from_unit_direction {d : ℕ} (κ length : ℝ) (μQ μP : Vec d)
    (h : dot μQ μQ = 1) :
    vmfKLFromMoments κ μQ μP (vmfExpectedVector length μQ) =
      κ * length * (1 - dot μQ μP) := by
  have hm : dot (μQ - μP) (vmfExpectedVector length μQ) =
      length * (dot μQ μQ - dot μQ μP) := by
    unfold dot vmfExpectedVector
    simp only [mul_sub, ← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    change (μQ j - μP j) * (length * μQ j) =
      length * (μQ j * μQ j) - length * (μQ j * μP j)
    ring
  unfold vmfKLFromMoments
  rw [hm, h]
  ring

def vmfKL {d : ℕ} (κ meanLength : ℝ) (μQ μP : Vec d) : ℝ :=
  κ * meanLength * (1 - dot μQ μP)

def sphericalMeanDrift {d : ℕ} (meanLength : ℝ) (μQ μP : Vec d) : ℝ :=
  1 - meanLength * dot μQ μP

theorem vmf_affine_drift {d : ℕ} (κ meanLength : ℝ) (μQ μP : Vec d) :
    vmfKL κ meanLength μQ μP = κ * sphericalMeanDrift meanLength μQ μP - κ * (1 - meanLength) := by
  unfold vmfKL sphericalMeanDrift
  ring

def mixedScore (weight epistemic aleatoric : ℝ) : ℝ := weight * epistemic + (1 - weight) * aleatoric

def squaredDistance {v : ℕ} (p q : Vec v) : ℝ := ∑ i, (p i - q i) ^ 2

def jensenShannon {v : ℕ} (p q : Vec v) : ℝ :=
  let middle := fun i => (p i + q i) / 2
  (kl p middle + kl q middle) / 2

def harmonicMetric (a b : ℝ) : ℝ := 2 * a * b / (a + b)

def decodingBudget (original masked : ℕ) : ℕ := original + masked
def entailmentPairCount (original masked : ℕ) : ℕ := (decodingBudget original masked).choose 2
def resolutionBudget (low high : ℕ) (uncertainty cutoff : ℝ) : ℕ :=
  if uncertainty ≤ cutoff then low else high

end
end CausalInvariantMasking
