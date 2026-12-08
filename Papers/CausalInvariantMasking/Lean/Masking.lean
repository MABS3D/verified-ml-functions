import Papers.FeatureGaps.Lean.FeatureGaps

/-! Causal-invariant masking: semantic KL, cumulants and directional statistics. -/

namespace CausalInvariantMasking
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

def semanticLaw {Y S : Type*} [Fintype Y] [DecidableEq S] (cluster : Y → S) (law : Y → ℝ) (s : S) : ℝ :=
  ∑ y ∈ Finset.univ.filter (fun y => cluster y = s), law y

def semanticDivergence {S : Type*} [Fintype S] (original masked : S → ℝ) : ℝ := kl masked original
def extendedSemanticDivergence {S : Type*} [Fintype S] (original masked : S → ℝ) : WithTop ℝ :=
  klExtended masked original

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

end
end CausalInvariantMasking
