import Papers.Shared.Lean.Uncertainty
import Mathlib.Data.Matrix.Block

/-! Acquisition-relative epistemic uncertainty in the finite and Gaussian examples. -/

namespace EpistemicReducibility
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

def posterior {J : Type*} [Fintype J] (prior likelihood : J → ℝ) : J → ℝ :=
  fun j => prior j * likelihood j / mean prior likelihood

theorem unidentifiable_posterior {J : Type*} [Fintype J] (prior : J → ℝ)
    (h : ∑ j, prior j = 1) (c : ℝ) (hc : c ≠ 0) : posterior prior (fun _ => c) = prior := by
  have hc' : mean prior (fun _ => c) = c := by rw [mean, ← Finset.sum_mul, h, one_mul]
  funext j
  simp [posterior, hc', hc]

def total {J Y : Type*} [Fintype J] [Fintype Y] (prior : J → ℝ) (law : J → Y → ℝ) : ℝ :=
  entropy (mixture prior law)

def aleatoric {J Y : Type*} [Fintype J] [Fintype Y] (prior : J → ℝ) (law : J → Y → ℝ) : ℝ :=
  mean prior (fun j => entropy (law j))

theorem expected_decomposition {D J Y : Type*} [Fintype D] [Fintype J] [Fintype Y]
    (contextMass : D → ℝ) (latent : D → J → ℝ) (query : D → J → Y → ℝ) :
    mean contextMass (fun d => total (latent d) (query d)) =
      mean contextMass (fun d => aleatoric (latent d) (query d)) +
      mean contextMass (fun d => mutualInformation (latent d) (query d)) := by
  unfold total aleatoric mutualInformation
  simp only [mean, mul_sub, Finset.sum_sub_distrib]
  ring

def irreducible {Plan : Type*} (quality : Plan → ℕ → ℝ) : ℝ :=
  sInf (Set.range fun x : Plan × ℕ => quality x.1 x.2)

def twoRegionLaw (ε : ℝ) (j : Bool) : Bool → ℝ := binaryLaw (if j then 1 - ε else ε)

def twoRegionFloor (ε : ℝ) : ℝ := Real.log 2 - binaryEntropy ε

def bayesError (p : ℝ) : ℝ := min p (1 - p)
def postProbeLabelProbability (ε p : ℝ) : ℝ := ε + p * (1 - 2 * ε)
def posteriorTwoRegionEU (ε p : ℝ) : ℝ := binaryEntropy (postProbeLabelProbability ε p) - binaryEntropy ε

def affinity (ε : ℝ) : ℝ := 2 * Real.sqrt (ε * (1 - ε))

def probeBounds (ε : ℝ) (k : ℕ) : ℝ × ℝ :=
  (twoRegionFloor ε / 2 * affinity ε ^ (2 * k), affinity ε ^ k)

def binomialWeight (η : ℝ) (n k : ℕ) : ℝ :=
  (n.choose k : ℝ) * η ^ k * (1 - η) ^ (n - k)

def probeAverage (η : ℝ) (n : ℕ) (eu : ℕ → ℝ) : ℝ :=
  ∑ k ∈ Finset.range (n + 1), binomialWeight η n k * eu k

def overlapBounds (ε η : ℝ) (n : ℕ) : ℝ × ℝ :=
  (twoRegionFloor ε / 2 * (1 - η * (1 - 2 * ε) ^ 2) ^ n, (1 - η * (1 - affinity ε)) ^ n)

theorem affinity_squared (ε : ℝ) (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    1 - affinity ε ^ 2 = (1 - 2 * ε) ^ 2 := by
  unfold affinity
  rw [mul_pow, Real.sq_sqrt (mul_nonneg h0 (by linarith))]
  ring

def marginal {A B : Type*} [Fintype B] (law : A × B → ℝ) (x : A) : ℝ :=
  ∑ y, law (x, y)

def information {A B : Type*} [Fintype A] [Fintype B] (law : A × B → ℝ) : ℝ :=
  entropy (marginal law) + entropy (marginal (fun x : B × A => law x.swap)) - entropy law

def conditionalInformation (hAC hBC hC hABC : ℝ) : ℝ := hAC + hBC - hC - hABC

def informationGain (before after : ℝ) : ℝ := before - after

theorem observation_value (hJ hY hZ hJY hJZ hYZ hJYZ : ℝ) :
    informationGain (hJ + hY - hJY) (conditionalInformation hJZ hYZ hZ hJYZ) =
      informationGain (hJ + hZ - hJZ) (conditionalInformation hJY hYZ hY hJYZ) := by
  unfold informationGain conditionalInformation
  ring

theorem in_support_gain_nonpositive (conditional : ℝ) (h : 0 ≤ conditional) :
    informationGain 0 conditional ≤ 0 := by unfold informationGain; linarith

def schurComplement (noise amplitude γ : ℝ) : ℝ := noise + amplitude ^ 2 * γ
def schurSlope (noise amplitude γ δ : ℝ) : ℝ := amplitude * δ / schurComplement noise amplitude γ
def schurVariance (noise amplitude γ δ priorVariance : ℝ) : ℝ :=
  priorVariance - amplitude ^ 2 * δ ^ 2 / schurComplement noise amplitude γ

def screenedCovariance {n : ℕ} (aInv : Mat n n) (left right : Vec n) (original : ℝ) : ℝ :=
  original - dot left (mv aInv right)

def schurBlockInverse {n : ℕ} (aInv : Mat n n) (b : Vec n) (amplitude s : ℝ) :
    Matrix (Sum (Fin n) Unit) (Sum (Fin n) Unit) ℝ :=
  let c := mv aInv b
  Matrix.fromBlocks
    (fun i j => aInv i j + amplitude ^ 2 / s * c i * c j)
    (fun i _ => -(amplitude / s) * c i)
    (fun _ j => -(amplitude / s) * c j)
    (fun _ _ => 1 / s)

theorem different_amplitude_variance (noise a b γ δ r : ℝ)
    (hn : 0 < noise) (hg : 0 ≤ γ) (hδ : δ ≠ 0) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a ≠ b) :
    schurVariance noise a γ δ r ≠ schurVariance noise b γ δ r := by
  intro h
  have hsa : 0 < schurComplement noise a γ := by unfold schurComplement; positivity
  have hsb : 0 < schurComplement noise b γ := by unfold schurComplement; positivity
  have hc : a ^ 2 * δ ^ 2 / schurComplement noise a γ =
      b ^ 2 * δ ^ 2 / schurComplement noise b γ := by
    unfold schurVariance at h
    linarith
  have heq := (div_eq_div_iff hsa.ne' hsb.ne').1 hc
  have key : (a - b) * (a + b) * δ ^ 2 * noise = 0 := by
    unfold schurComplement at heq
    linear_combination heq
  have hab' : a - b ≠ 0 := sub_ne_zero.mpr hab
  have hsum : a + b ≠ 0 := by
    intro hz
    apply hab
    linarith
  exact (mul_ne_zero (mul_ne_zero (mul_ne_zero hab' hsum) (pow_ne_zero _ hδ)) hn.ne') key

def squaredExponential (distance scale : ℝ) : ℝ := Real.exp (-(distance / scale) ^ 2 / 2)

def limitingWeight {d : ℕ} (nullProjector : Mat d d) (initial fitted : Vec d) : Vec d :=
  mv nullProjector initial + fitted

def projectedVariance {d : ℕ} (scale : ℝ) (projected : Vec d) : ℝ :=
  scale ^ 2 * dot projected projected

theorem inflation_factor {d : ℕ} (α τ : ℝ) (x : Vec d) (hτ : τ ≠ 0) :
    projectedVariance α x = (α / τ) ^ 2 * projectedVariance τ x := by
  unfold projectedVariance
  field_simp [hτ]

def hoeffdingRadius (components samples : ℕ) (level : ℝ) : ℝ :=
  Real.log components * Real.sqrt (Real.log (2 / level) / (2 * samples))

def falsifies (early late radiusEarly radiusLate : ℝ) : Prop :=
  late - early < -(radiusEarly + radiusLate)

theorem false_rejection_requires_error (early late estimateEarly estimateLate t₁ t₂ : ℝ)
    (h : early ≤ late) (he : |estimateEarly - early| ≤ t₁) (hl : |estimateLate - late| ≤ t₂) :
    ¬ falsifies estimateEarly estimateLate t₁ t₂ := by
  unfold falsifies
  linarith [(abs_le.mp he).2, (abs_le.mp hl).1]

end
end EpistemicReducibility
