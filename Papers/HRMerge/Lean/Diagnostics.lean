import Papers.HRMerge.Lean.Theory
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Data.Matrix.Mul

/-! Appendix protocols, ablation directions, task-level summaries and exact tests. -/

open scoped BigOperators Matrix

namespace HRMerge
noncomputable section

def visionLoRAStrengthGrid : List ℝ := [0, 1/10, 1/5, 3/10, 2/5, 3/5, 1]

def languageLoRAStrengthGrid : List ℝ :=
  [0, 1/100, 1/50, 3/100, 1/20, 2/25, 1/10, 3/20, 1/5, 3/10, 2/5, 1/2]

def visionLoRASentinels : List ℝ := [9/5, 11/5, 13/5]

def looseTemperatureRetest : List ℝ := [1/10, 7/10, 19/10]

def coreTemperatureRetest : List ℝ := [1/10, 3/10, 3/5, 1, 7/5, 19/10, 5/2]

def validationFractions : List ℝ := [1/10, 1/4, 1/2, 1]

def baseRetuneGrid : List ℝ :=
  (List.range 21).map (fun i => 7/5 + (i : ℝ) / 20)

def singleStageGrid : List ℝ :=
  (List.range 21).map (fun i => 1 + (i : ℝ) / 10)

def summedVariantGrid (arithmeticScale dcScale : ℝ) : List ℝ :=
  fineStrengthGrid.map (fun strength => strength * (arithmeticScale / dcScale))

def taskPasses (evaluations tasks : ℕ) : ℕ := evaluations * tasks

def fullTuneTaskCells : ℕ := 3 * 7 * (8 + 14 + 20)
def visionLoRATaskCells : ℕ := 12 * 8
def languageLoRATaskCells : ℕ := 10 * 6

def reportedValidationTaskPasses : ℕ :=
  taskPasses 21 fullTuneTaskCells + taskPasses 7 visionLoRATaskCells +
    taskPasses 5 8 + taskPasses 12 languageLoRATaskCells

def reportedTestTaskPasses : ℕ := fullTuneTaskCells + visionLoRATaskCells + languageLoRATaskCells

theorem reportedTaskPasses :
    reportedValidationTaskPasses = 19954 ∧ reportedTestTaskPasses = 1038 := by decide

def calibrationEvaluations : ℕ := temperatureGrid.length * coarseStrengthGrid.length

theorem calibrationEvaluations_eq : calibrationEvaluations = 330 := by
  simp [calibrationEvaluations, temperatureGrid, coarseStrengthGrid]

def totalMergeCost (oneMerge : ℝ) : ℝ := 2 * oneMerge

def refinementEvaluationCost (strengths : ℕ) (oneEvaluation : ℝ) : ℝ :=
  strengths * oneEvaluation

def incrementalParameterBuffer (parameters : ℕ) : ℕ := parameters

def loraUpdate {m r d : ℕ} (b : Matrix (Fin m) (Fin r) ℝ)
    (a : Matrix (Fin r) (Fin d) ℝ) (scale : ℝ) : Matrix (Fin m) (Fin d) ℝ :=
  scale • (b * a)

/-- The NLI variant flattens the retained singular spectrum before adding the direction. -/
def isotropicFromSVD {m r d : ℕ} (u : Matrix (Fin m) (Fin r) ℝ)
    (singularValues : Fin r → ℝ) (v : Matrix (Fin d) (Fin r) ℝ) : Matrix (Fin m) (Fin d) ℝ :=
  u * Matrix.diagonal (fun _ => mean singularValues) * vᵀ

section Ablations

variable {W : Type*} [AddCommGroup W] [Module ℝ W]

def summedResidualDirection {tasks : ℕ} (weights : Fin tasks → ℝ)
    (residuals : Fin tasks → W) : W :=
  refinementDirection (fixedMerge (fun _ => 1)) weights residuals

def singleStageDirection {tasks : ℕ} (merge : MergeOperator W tasks)
    (weights : Fin tasks → ℝ) (deltas : Fin tasks → W) : W :=
  refinementDirection merge weights deltas

def weightAveragingScale (tasks : ℕ) : ℝ := (tasks : ℝ)⁻¹

end Ablations

def permutedWeights {tasks : ℕ} (perm : Equiv.Perm (Fin tasks)) (weights : Fin tasks → ℝ) :
    Fin tasks → ℝ :=
  weights ∘ perm

def movesMostWeighted {tasks : ℕ} (perm : Equiv.Perm (Fin tasks)) (top : Fin tasks) : Prop :=
  perm top ≠ top

theorem temperature_permuted {tasks : ℕ} (perm : Equiv.Perm (Fin tasks)) (c : ℝ)
    (gaps : Fin tasks → ℝ) : temperature c (gaps ∘ perm) = temperature c gaps := by
  have hm : mean (gaps ∘ perm) = mean gaps := by
    change (∑ i, gaps (perm i)) / (tasks : ℝ) = (∑ i, gaps i) / (tasks : ℝ)
    congr 1
    exact Fintype.sum_equiv perm _ _ (fun _ => rfl)
  unfold temperature populationStd populationVariance
  rw [hm]
  exact congrArg (fun s : ℝ => c * Real.sqrt (s / tasks))
    (Fintype.sum_equiv perm _ _ (fun i => show (gaps (perm i) - mean gaps) ^ 2 =
      (gaps (perm i) - mean gaps) ^ 2 from rfl))

def winsOnly {n : ℕ} (base candidate : Fin n → Bool) : ℕ :=
  (Finset.univ.filter fun i => candidate i && !base i).card

def lossesOnly {n : ℕ} (base candidate : Fin n → Bool) : ℕ := winsOnly candidate base

def correctnessDiscordance (samples wins losses : ℕ) : ℝ :=
  ((wins : ℝ) + losses) / samples

def pairedAccuracyGain (samples wins losses : ℕ) : ℝ :=
  ((wins : ℝ) - losses) / samples

def discordantWinFraction (wins losses : ℕ) : ℝ := (wins : ℝ) / (wins + losses : ℕ)

/-- Exact two-sided McNemar p-value, also the exact sign test on positive and negative changes. -/
def exactTwoSidedBinomial (a b : ℕ) : ℝ :=
  min 1 (2 * (∑ k ∈ Finset.range (min a b + 1), ((a + b).choose k : ℝ)) /
    (2 : ℝ) ^ (a + b))

theorem ninePositiveSignTest : exactTwoSidedBinomial 9 0 = 1 / 256 := by
  norm_num [exactTwoSidedBinomial]

def taskStratifiedGain {tasks : ℕ} {n : Fin tasks → ℕ} (expert : Fin tasks → ℝ)
    (paired : ∀ t, Fin (n t) → ℝ) : ℝ :=
  normalizedAccuracy expert (fun t => mean (paired t))

def stratifiedSE {tasks : ℕ} {n : Fin tasks → ℕ} (expert : Fin tasks → ℝ)
    (paired : ∀ t, Fin (n t) → ℝ) : ℝ :=
  Real.sqrt (∑ t, NCA.sampleVariance (paired t) / ((n t : ℝ) * (expert t) ^ 2)) / tasks

def stratifiedInterval {tasks : ℕ} {n : Fin tasks → ℕ} (expert : Fin tasks → ℝ)
    (paired : ∀ t, Fin (n t) → ℝ) (criticalValue : ℝ) : ℝ × ℝ :=
  let center := taskStratifiedGain expert paired
  let radius := criticalValue * stratifiedSE expert paired
  (center - radius, center + radius)

def taskDeltas {tasks : ℕ} (candidate base : Fin tasks → ℝ) : Fin tasks → ℝ :=
  fun t => candidate t - base t

def taskWinLossCounts {tasks : ℕ} (deltas : Fin tasks → ℝ) : ℕ × ℕ :=
  ((Finset.univ.filter fun t => 0 < deltas t).card, (Finset.univ.filter fun t => deltas t < 0).card)

def medianTaskDelta {tasks : ℕ} (deltas : Fin tasks → ℝ) : Option ℝ :=
  NCA.empiricalQuantile (List.ofFn deltas) (1 / 2)

def worstTask {tasks : ℕ} (acc : Fin tasks → ℝ) : Option ℝ :=
  ((List.finRange tasks).argmin acc).map acc

def bottomQuartileCount (tasks : ℕ) : ℕ := (tasks + 3) / 4

def bottomQuartile {tasks : ℕ} (acc : Fin tasks → ℝ) : ℝ :=
  let lowest := ((List.ofFn acc).mergeSort (fun a b => decide (a ≤ b))).take (bottomQuartileCount tasks)
  lowest.sum / lowest.length

def recoverability (expert base patched : ℝ) : ℝ := (patched - base) / (expert - base)

def meanCrossDamage {tasks : ℕ} (interference : Fin tasks → Fin tasks → ℝ) (source : Fin tasks) : ℝ :=
  -(∑ target ∈ Finset.univ.erase source, interference source target) / ((tasks - 1 : ℕ) : ℝ)

def recoveryToDamage {tasks : ℕ} (interference : Fin tasks → Fin tasks → ℝ) (source : Fin tasks) : ℝ :=
  interference source source / meanCrossDamage interference source

def midrank {n : ℕ} (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  ((Finset.univ.filter fun j => x j < x i).card : ℝ) +
    (((Finset.univ.filter fun j => x j = x i).card : ℝ) + 1) / 2

def pearson {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  let xc := fun i => x i - mean x
  let yc := fun i => y i - mean y
  (∑ i, xc i * yc i) / Real.sqrt ((∑ i, (xc i) ^ 2) * (∑ i, (yc i) ^ 2))

def spearman {n : ℕ} (x y : Fin n → ℝ) : ℝ := pearson (midrank x) (midrank y)

def spearmanPermutationP {n : ℕ} (x y : Fin n → ℝ)
    (permutations : List (Equiv.Perm (Fin n))) : ℝ :=
  ((permutations.filter fun p => decide (|spearman x y| ≤ |spearman x (y ∘ p)|)).length : ℝ) /
    permutations.length

end
end HRMerge
