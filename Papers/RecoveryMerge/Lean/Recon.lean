import Papers.RecoveryMerge.Lean.Ratw
import Mathlib.LinearAlgebra.Matrix.Trace

/-! Native weighted aggregation and reconstruction formulas from Appendix A. -/

namespace RecoveryMerge
open scoped Matrix BigOperators
noncomputable section

abbrev Mat (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ

def weightedSum {T W : Type*} [Fintype T] [AddCommGroup W] [Module ℝ W]
    (q : T → ℝ) (vectors : T → W) : W := ∑ t, q t • vectors t

/-- Appendix equation (A1). Processed directions are supplied at the current q. -/
def aggregate {T W : Type*} [Fintype T] [AddCommGroup W] [Module ℝ W]
    (base : W) (scale : ℝ) (q : T → ℝ) (processed : (T → ℝ) → T → W) : W :=
  base + scale • weightedSum q (processed q)

def weightedTaskMean {T : ℕ} {W : Type*} [AddCommGroup W] [Module ℝ W]
    (q : Fin T → ℝ) (vectors : Fin T → W) : W :=
  ((T : ℝ)⁻¹) • weightedSum q vectors

def frobeniusSquared {m n : ℕ} (a : Mat m n) : ℝ := ∑ i, ∑ j, (a i j) ^ 2

def vectorNorm {d : ℕ} (x : Fin d → ℝ) : ℝ := Real.sqrt (∑ i, (x i) ^ 2)

/-- Equation (A2). The normalization is computed from the original Fisher diagonals. -/
def fisherTaskCoefficient {T d : ℕ} (fisher : Fin T → Fin d → ℝ)
    (ε : ℝ) (normalize : Bool) (t : Fin T) : ℝ :=
  if normalize then
    (vectorNorm (fisher t) + ε)⁻¹ / ∑ j, (vectorNorm (fisher j) + ε)⁻¹
  else 1

def fisherMass {T d : ℕ} (fisher : Fin T → Fin d → ℝ) (ε : ℝ) (normalize : Bool)
    (t : Fin T) (i : Fin d) : ℝ :=
  ((T : ℝ)⁻¹) * fisherTaskCoefficient fisher ε normalize t * (fisher t i + ε)

def fisherDenominator {T d : ℕ} (h : Fin T → Fin d → ℝ) (q : Fin T → ℝ) (i : Fin d) : ℝ :=
  ∑ t, q t * h t i

def fisherMerged {T d : ℕ} (h expert : Fin T → Fin d → ℝ) (q : Fin T → ℝ) (i : Fin d) : ℝ :=
  (∑ t, q t * h t i * expert t i) / fisherDenominator h q i

def fisherContribution {T d : ℕ} (h update : Fin T → Fin d → ℝ) (q : Fin T → ℝ)
    (t : Fin T) (i : Fin d) : ℝ := h t i * update t i / fisherDenominator h q i

theorem fisher_eq_base_plus_update {T d : ℕ} (h expert : Fin T → Fin d → ℝ)
    (base : Fin d → ℝ) (q : Fin T → ℝ) (i : Fin d) (hz : fisherDenominator h q i ≠ 0) :
    fisherMerged h expert q i =
      base i + ∑ t, q t * fisherContribution h (fun t j => expert t j - base j) q t i := by
  have hterm (t : Fin T) : q t * (h t i * (expert t i - base i)) =
      q t * h t i * expert t i - q t * h t i * base i := by ring
  have hnum : (∑ t, q t * (h t i * (expert t i - base i))) =
      (∑ t, q t * h t i * expert t i) - fisherDenominator h q i * base i := by
    simp only [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, fisherDenominator]
  simp only [fisherMerged, fisherContribution, ← mul_div_assoc, ← Finset.sum_div, hnum, sub_div]
  rw [mul_div_cancel_left₀ _ hz]
  ring

/-- Already trimmed and sign-consistent entries z from native TIES. -/
def tiesDisjointSum {T d : ℕ} (q : Fin T → ℝ) (z : Fin T → Fin d → ℝ) (i : Fin d) : ℝ :=
  ∑ t, q t * z t i

def tiesSupportMass {T d : ℕ} (q : Fin T → ℝ) (z : Fin T → Fin d → ℝ) (i : Fin d) : ℝ :=
  ∑ t, if z t i ≠ 0 then q t else 0

def tiesContributionMean {T d : ℕ} (q : Fin T → ℝ) (z : Fin T → Fin d → ℝ)
    (t : Fin T) (i : Fin d) : ℝ :=
  let mass := tiesSupportMass q z i
  if 0 < mass then z t i / mass else 0

def tiesDisjointMean {T d : ℕ} (q : Fin T → ℝ) (z : Fin T → Fin d → ℝ) (i : Fin d) : ℝ :=
  ∑ t, q t * tiesContributionMean q z t i

theorem tiesDisjointMean_eq {T d : ℕ} (q : Fin T → ℝ) (z : Fin T → Fin d → ℝ) (i : Fin d)
    (h : 0 < tiesSupportMass q z i) :
    tiesDisjointMean q z i = tiesDisjointSum q z i / tiesSupportMass q z i := by
  simp [tiesDisjointMean, tiesContributionMean, h, tiesDisjointSum, ← mul_div_assoc, Finset.sum_div]

def tsvRank (m n T : ℕ) : ℕ := min m n / T

def thinSVD {m n k : ℕ} (u : Mat m k) (s : Fin k → ℝ) (h : Mat k n) : Mat m n :=
  u * Matrix.diagonal s * h

def tsvConcatenatedLeft {m k T : ℕ} (u : Fin T → Mat m k) :
    Matrix (Fin m) (Fin T × Fin k) ℝ := fun i tk => u tk.1 i tk.2

def tsvConcatenatedRight {n k T : ℕ} (h : Fin T → Mat k n) :
    Matrix (Fin T × Fin k) (Fin n) ℝ := fun tk i => h tk.1 tk.2 i

def padRank {k r : ℕ} (components : Fin k → ℝ) (i : Fin r) : ℝ :=
  if h : (i : ℕ) < k then components ⟨i, h⟩ else 0

def polar {m n k : ℕ} (left : Mat m k) (right : Mat k n) : Mat m n :=
  left * right

def tsvWeighted {m n k T : ℕ} (q : Fin T → ℝ)
    (u : Fin T → Mat m k) (s : Fin T → Fin k → ℝ) (h : Fin T → Mat k n) : Mat m n :=
  weightedSum q (fun t => thinSVD (u t) (s t) (h t))

/-- Nearest natural quotient with even ties, for the native ISO-CTS round operation. -/
def roundedQuotient (numerator denominator : ℕ) : ℕ :=
  let q := numerator / denominator
  let twiceRemainder := 2 * (numerator % denominator)
  if denominator < twiceRemainder ∨ (twiceRemainder = denominator ∧ q % 2 = 1) then
    q + 1
  else q

def isoRanks (r tasks : ℕ) (ρ : ℝ) : ℕ × ℕ :=
  let specific := roundedQuotient (r - ⌊(r : ℝ) * ρ⌋.toNat) tasks
  (specific, r - tasks * specific)

def isoResidual {m n k : ℕ} (commonBasis : Mat m k) (v : Mat m n) : Mat m n :=
  (1 - commonBasis * commonBasisᵀ) * v

def isotropicSingularValue {T d c : ℕ} (rank : ℕ) (specific : Fin T → Fin d → ℝ)
    (common : Fin c → ℝ) : ℝ :=
  ((∑ t, ∑ j, specific t j) + ∑ j, common j) / rank

def isotropicBlock {m n k : ℕ} (value : ℝ) (u : Mat m k) (h : Mat k n) : Mat m n :=
  value • (u * h)

def isoWeighted {T W : Type*} [Fintype T] [AddCommGroup W] [Module ℝ W]
    (q : T → ℝ) (common : W) (specific : T → W) : W := common + weightedSum q specific

theorem isoWeighted_as_contributions {T : ℕ} {W : Type*} [AddCommGroup W] [Module ℝ W]
    (hT : 0 < T) (q : Fin T → ℝ) (hq : ∑ t, q t = T) (common : W) (specific : Fin T → W) :
    isoWeighted q common specific =
      weightedSum q (fun t => specific t + ((T : ℝ)⁻¹) • common) := by
  have hn : (T : ℝ) ≠ 0 := by exact_mod_cast hT.ne'
  unfold isoWeighted weightedSum
  rw [show (∑ t, q t • (specific t + (T : ℝ)⁻¹ • common)) =
      (∑ t, q t • specific t) + ∑ t, q t • ((T : ℝ)⁻¹ • common) by
        simp only [smul_add, Finset.sum_add_distrib]]
  rw [← Finset.sum_smul, hq, smul_smul, mul_inv_cancel₀ hn, one_smul, add_comm]

/-- Equations (3), (4), (A13) and (A17). -/
def fitError {m n : ℕ} (weight target : Mat m n) (gram : Mat n n) : ℝ :=
  Matrix.trace ((weight - target) * gram * (weight - target)ᵀ)

theorem fitError_translate {m n : ℕ} (base update expert : Mat m n) (gram : Mat n n) :
    fitError (base + update) expert gram = fitError update (expert - base) gram := by
  have h : base + update - expert = update - (expert - base) := by abel
  simp only [fitError, h]

def reconstructionObjective {T W : Type*} [Fintype T] (q : T → ℝ)
    (fit : T → W → ℝ) (penalty : W → ℝ) (weight : W) : ℝ :=
  (∑ t, q t * fit t weight) + penalty weight

def isReconstructionMinimizer {T W : Type*} [Fintype T] (q : T → ℝ)
    (fit : T → W → ℝ) (penalty : W → ℝ) (weight : W) : Prop :=
  ∀ candidate, reconstructionObjective q fit penalty weight ≤
    reconstructionObjective q fit penalty candidate

def gramMatrix {samples n : ℕ} (x : Mat samples n) : Mat n n := xᵀ * x

def diagonalOnly {n : ℕ} (a : Mat n n) : Mat n n := Matrix.diagonal (fun i => a i i)

def shrinkGram {n : ℕ} (α : ℝ) (g : Mat n n) : Mat n n :=
  α • g + (1 - α) • diagonalOnly g

def regMeanGram {samples n : ℕ} (α : ℝ) (x : Mat samples n) : Mat n n :=
  shrinkGram α (((samples : ℝ)⁻¹) • gramMatrix x)

theorem shrinkGram_commutes {n : ℕ} (α q : ℝ) (g : Mat n n) :
    shrinkGram α (q • g) = q • shrinkGram α g := by
  classical
  ext i j
  by_cases h : i = j <;> simp [shrinkGram, diagonalOnly, h] <;> ring

def prefixExpertInputs {W X : Type*} (mergedPrefix : W) (advance : W → X → X)
    (expertInput : X) : X := advance mergedPrefix expertInput

def dfStat {m n : ℕ} (v : Mat m n) : Mat n n :=
  (max (frobeniusSquared v) probabilityFloor)⁻¹ • gramMatrix v

def daStat {samples n : ℕ} (x : Mat samples n) : Mat n n :=
  (Matrix.trace (gramMatrix x))⁻¹ • gramMatrix x

def lotError {samples m n : ℕ} (x : Mat samples n) (tau target : Mat m n) : ℝ :=
  frobeniusSquared (x * (tau - target)ᵀ)

def lotNormGram {samples n : ℕ} (z : Mat samples n) (i : Fin n) : ℝ := ∑ a, (z a i) ^ 2

def lotNormObjective {n : ℕ} (g u v : Fin n → ℝ) : ℝ := ∑ i, g i * (u i - v i) ^ 2

def lotNormSolution {T n : ℕ} (q : Fin T → ℝ) (g v : Fin T → Fin n → ℝ)
    (fallback : Fin n → ℝ) (i : Fin n) : ℝ :=
  let denominator := ∑ t, q t * g t i
  if denominator = 0 then fallback i else (∑ t, q t * g t i * v t i) / denominator

def wudiError {m n : ℕ} (tau target : Mat m n) : ℝ :=
  frobeniusSquared ((tau - target) * targetᵀ) / frobeniusSquared target

def wudiGram {m n : ℕ} (target : Mat m n) : Mat n n :=
  (frobeniusSquared target)⁻¹ • gramMatrix target

def wudiInitial {T m n : ℕ} (v : Fin T → Mat m n) : Mat m n := ∑ t, v t

def rowCentered {m n : ℕ} (v : Mat m n) : Mat m n :=
  fun i j => v i j - HRMerge.mean (fun k => v k j)

/-- The native gate uses unweighted log task-vector energies. -/
def aceHeterogeneity {T m n : ℕ} (v : Fin T → Mat m n) : ℝ :=
  let logEnergy := fun t => Real.log (frobeniusSquared (v t))
  HRMerge.populationVariance logEnergy / (HRMerge.mean logEnergy) ^ 2

def aceScale {n : ℕ} (gate : Bool) (g : Mat n n) : ℝ :=
  if gate then Matrix.trace g + probabilityFloor else 1

def aceS {n : ℕ} (gate : Bool) (g : Mat n n) : Mat n n := (aceScale gate g)⁻¹ • g

def aceH {n : ℕ} (gate : Bool) (g : Mat n n) (ε : ℝ) : Mat n n :=
  aceS gate g + (ε / aceScale gate g) • 1

def aceCorrection {T m n : ℕ} (gate : Bool) (q : Fin T → ℝ)
    (v : Fin T → Mat m n) (s : Fin T → Mat n n) : Mat n n :=
  let summed := weightedSum q s
  let normalizer := if gate then HRMerge.mean (fun t => frobeniusSquared (v t)) else 1
  fun _ j => HRMerge.mean (fun i => summed i j) / normalizer

def aceCoreError {m n : ℕ} (tau v : Mat m n) (h : Mat n n) : ℝ :=
  fitError tau (rowCentered v) h

def aceLHS {T n : ℕ} (q : Fin T → ℝ) (h : Fin T → Mat n n) (correction : Mat n n) : Mat n n :=
  weightedSum q h + correction

def aceRHS {T m n : ℕ} (q : Fin T → ℝ) (v : Fin T → Mat m n) (h : Fin T → Mat n n) : Mat m n :=
  weightedSum q (fun t => rowCentered (v t) * h t)

def aceDirectionCorrection {T m n : ℕ} (q : Fin T → ℝ) (v : Fin T → Mat m n)
    (s h : Fin T → Mat n n) : Mat m n :=
  let weightedH := (∑ t, q t)⁻¹ • weightedSum q h
  weightedSum q (fun t => v t * (s t - weightedH))

def aceCorrectedOutput {m n rank : ℕ} (core : Mat m n) (u : Mat m rank) (h : Mat rank n)
    (singular : Fin rank → ℝ) : Mat m n :=
  core + isotropicBlock (HRMerge.mean singular) u h

def aceNonMatrix {T : ℕ} {W : Type*} [AddCommGroup W] [Module ℝ W]
    (q : Fin T → ℝ) (v : Fin T → W) : W :=
  (∑ t, q t)⁻¹ • weightedSum q v

def ridgePenalty {m n : ℕ} (ridge : ℝ) (weight anchor : Mat m n) : ℝ :=
  ridge * frobeniusSquared (weight - anchor)

/-- Equation (A18), with anchor penalty outside the task-weighted sum. -/
def quadraticObjective {T m n : ℕ} (q : Fin T → ℝ) (target : Fin T → Mat m n)
    (gram : Fin T → Mat n n) (ridge : ℝ) (anchor weight : Mat m n) : ℝ :=
  reconstructionObjective q (fun t w => fitError w (target t) (gram t))
    (fun w => ridgePenalty ridge w anchor) weight

def normalMatrix {T n : ℕ} (q : Fin T → ℝ) (gram : Fin T → Mat n n) (ridge : ℝ) : Mat n n :=
  weightedSum q gram + ridge • 1

def normalTarget {T m n : ℕ} (q : Fin T → ℝ) (target : Fin T → Mat m n)
    (gram : Fin T → Mat n n) (ridge : ℝ) (anchor : Mat m n) : Mat m n :=
  weightedSum q (fun t => target t * gram t) + ridge • anchor

/-- Equation (A19). -/
def satisfiesNormalEquation {T m n : ℕ} (q : Fin T → ℝ) (target : Fin T → Mat m n)
    (gram : Fin T → Mat n n) (ridge : ℝ) (anchor weight : Mat m n) : Prop :=
  weight * normalMatrix q gram ridge = normalTarget q target gram ridge anchor

theorem normalResidual_eq {T m n : ℕ} (q : Fin T → ℝ) (target : Fin T → Mat m n)
    (gram : Fin T → Mat n n) (ridge : ℝ) (anchor weight : Mat m n) :
    weight * normalMatrix q gram ridge - normalTarget q target gram ridge anchor =
      weightedSum q (fun t => (weight - target t) * gram t) + ridge • (weight - anchor) := by
  simp only [normalMatrix, normalTarget, weightedSum, Matrix.mul_add, Matrix.mul_smul,
    Matrix.mul_one, Matrix.mul_sum, Matrix.sub_mul, smul_sub, Finset.sum_sub_distrib]
  abel

def solveRight {m n : ℕ} (target : Mat m n) (inverse : Mat n n) : Mat m n := target * inverse

theorem rightSolve_spec {m n : ℕ} (target : Mat m n) (system inverse : Mat n n)
    (h : inverse * system = 1) : solveRight target inverse * system = target := by
  simp [solveRight, Matrix.mul_assoc, h]

theorem rightSolve_unique {m n : ℕ} (system inverse : Mat n n) (target weight : Mat m n)
    (hinv : system * inverse = 1) (h : weight * system = target) :
    weight = solveRight target inverse := by
  rw [solveRight, ← h, Matrix.mul_assoc, hinv, Matrix.mul_one]

theorem weightedEnergy_zero {T : ℕ} (q energy : Fin T → ℝ) (hq : ∀ t, 0 < q t)
    (he : ∀ t, 0 ≤ energy t) : (∑ t, q t * energy t) = 0 ↔ ∀ t, energy t = 0 := by
  constructor
  · intro h t
    have hu : q t * energy t ≤ ∑ j, q j * energy j :=
      Finset.single_le_sum (f := fun j => q j * energy j)
        (fun j _ => mul_nonneg (hq j).le (he j)) (Finset.mem_univ t)
    rw [h] at hu
    exact le_antisymm (nonpos_of_mul_nonpos_right hu (hq t)) (he t)
  · intro h
    simp [h]

def deployUpdate {W : Type*} [AddCommGroup W] [Module ℝ W] (base update : W) (scale : ℝ) : W :=
  base + scale • update

def anchoredUnit {W : Type*} [AddCommGroup W] [Module ℝ W] (base anchor : W)
    (solvedUpdate : Option W) (encoderScale : Option ℝ) : W :=
  match encoderScale with
  | none => anchor
  | some scale => deployUpdate base (solvedUpdate.getD (anchor - base)) scale

end
end RecoveryMerge
