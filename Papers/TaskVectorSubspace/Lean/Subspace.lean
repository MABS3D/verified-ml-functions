import Papers.HRMerge.Lean.Diagnostics
import Papers.SelectiveLatentThinking.Lean.SelectiveTheory

/-! Task-vector and full-weight optimization, projection diagnostics and S-RandOpt. -/

namespace TaskVectorSubspace
open scoped BigOperators
open Recurrent
noncomputable section

section Merge

variable {W : Type*} [AddCommGroup W] [Module ℝ W]

def taskVector (base expert : W) : W := expert - base

def direction {T : ℕ} (coefficient : Fin T → ℝ) (advanced : Fin T → W) : W :=
  HRMerge.fixedMerge coefficient advanced

/-- Equation (1). -/
def taskWise {T : ℕ} (base : W) (coefficient : Fin T → ℝ) (advanced : Fin T → W) : W :=
  base + direction coefficient advanced

/-- Appendix B.1 equation (2). -/
def globalWise (base : W) (coefficient : ℝ) (advanced : W) : W :=
  base + coefficient • advanced

theorem global_as_taskWise (base advanced : W) (coefficient : ℝ) :
    globalWise base coefficient advanced =
      taskWise base (fun _ : Fin 1 => coefficient) (fun _ => advanced) := by
  simp [globalWise, taskWise, direction, HRMerge.fixedMerge]

/-- Equation (3) at a single layer. -/
def layerWise {T L : ℕ} (base : Fin L → W) (coefficient : Fin T → Fin L → ℝ)
    (advanced : Fin T → Fin L → W) (layer : Fin L) : W :=
  taskWise (base layer) (fun t => coefficient t layer) (fun t => advanced t layer)

/-- Equation (4) with task-layer updates already embedded in the full parameter space. -/
def layerWiseEmbedded {T L : ℕ} (base : W) (coefficient : Fin T → Fin L → ℝ)
    (embedded : Fin T → Fin L → W) : W :=
  base + ∑ t, ∑ l, coefficient t l • embedded t l

def coefficientCount (tasks layers : ℕ) : ℕ := tasks * layers

def embedLayer {L : ℕ} (layer : Fin L) (update : W) : Fin L → W :=
  fun j => if j = layer then update else 0

theorem embedded_eq_layerWise {T L : ℕ} (base : Fin L → W) (coefficient : Fin T → Fin L → ℝ)
    (advanced : Fin T → Fin L → W) (layer : Fin L) :
    layerWiseEmbedded base coefficient (fun t l => embedLayer l (advanced t l)) layer =
      layerWise base coefficient advanced layer := by
  simp [layerWiseEmbedded, embedLayer, layerWise, taskWise, direction, HRMerge.fixedMerge,
    Finset.sum_apply, smul_ite]

theorem merge_displacement_in_span {T : ℕ} (base : W) (coeff : Fin T → ℝ) (vectors : Fin T → W) :
    taskWise base coeff vectors - base ∈ Submodule.span ℝ (Set.range vectors) := by
  rw [taskWise, add_sub_cancel_left, direction, HRMerge.fixedMerge]
  apply Submodule.sum_mem
  intro t _
  exact Submodule.smul_mem _ _ (Submodule.subset_span (Set.mem_range_self t))

theorem diagonal_eq {T : ℕ} (base : W) (coefficient : ℝ) (vectors : Fin T → W) :
    taskWise base (fun _ => coefficient) vectors = globalWise base coefficient (∑ t, vectors t) := by
  simp [taskWise, globalWise, direction, HRMerge.fixedMerge, Finset.smul_sum]

def naiveScales (tasks : ℕ) : List ℝ := [(tasks : ℝ)⁻¹, 1]

def selectDiagonal {T : ℕ} (score : W → ℝ) (base : W) (vectors : Fin T → W)
    (grid : List ℝ) : Option ℝ :=
  HRMerge.selectBaseScale (fun coefficient => taskWise base (fun _ => coefficient) vectors |> score) grid

def weightStep (weight gradient : W) (lr : ℝ) : W := weight - lr • gradient

end Merge

def visionGrid : List ℝ := (List.range 11).map (fun i => (i : ℝ) / 10)
def languageGrid : List ℝ := visionGrid.drop 1
def auxiliaryFraction : ℝ := 1 / 10

def subspaceGradient {T d : ℕ} (vectors : Fin T → Vec d) (weightGradient : Vec d) : Vec T :=
  fun i => dot (vectors i) weightGradient

def subspaceStep {T d : ℕ} (coefficient : Vec T) (vectors : Fin T → Vec d)
    (weightGradient : Vec d) (lr : ℝ) : Vec T :=
  weightStep coefficient (subspaceGradient vectors weightGradient) lr

def projectedUpdate {k d : ℕ} (basis : Fin k → Vec d) (update : Vec d) : Vec d :=
  direction (fun i => dot (basis i) update) basis

def orthogonalUpdate {k d : ℕ} (basis : Fin k → Vec d) (update : Vec d) : Vec d :=
  update - projectedUpdate basis update

def orthogonalizeSecond {d : ℕ} (first second : Vec d) : Vec d :=
  second - (dot first second / dot first first) • first

theorem decomposition {k d : ℕ} (basis : Fin k → Vec d) (update : Vec d) :
    projectedUpdate basis update + orthogonalUpdate basis update = update := by
  simp [orthogonalUpdate]

theorem dot_direction {k d : ℕ} (v : Vec d) (c : Vec k) (basis : Fin k → Vec d) :
    dot v (direction c basis) = ∑ i, c i * dot v (basis i) := by
  simp only [direction, HRMerge.fixedMerge, dot, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => by
    exact Finset.sum_congr rfl fun _ _ => by ring

theorem projection_matches {k d : ℕ} (basis : Fin k → Vec d)
    (h : ∀ i j, dot (basis i) (basis j) = if i = j then 1 else 0) (update : Vec d) (i : Fin k) :
    dot (basis i) (projectedUpdate basis update) = dot (basis i) update := by
  rw [projectedUpdate, dot_direction]
  simp [h, mul_ite, Finset.sum_ite_eq]

theorem orthogonalUpdate_in_kernel {k d : ℕ} (basis : Fin k → Vec d)
    (h : ∀ i j, dot (basis i) (basis j) = if i = j then 1 else 0) (update : Vec d) (i : Fin k) :
    dot (basis i) (orthogonalUpdate basis update) = 0 := by
  simp only [dot, orthogonalUpdate, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  change dot (basis i) update - dot (basis i) (projectedUpdate basis update) = 0
  rw [projection_matches basis h, sub_self]

def gdDisplacement {d : ℕ} (finished initial : Vec d) : Vec d := finished - initial

def trajectoryCoordinates {d : ℕ} (origin first second normal point : Vec d) : ℝ × ℝ × ℝ :=
  let axis := fun v => dot (point - origin) v / Real.sqrt (dot v v)
  (axis first, axis (orthogonalizeSecond first second), axis normal)

def displacementRatio {k d : ℕ} (basis : Fin k → Vec d) (update : Vec d) : ℝ :=
  let parallel := projectedUpdate basis update
  let perpendicular := orthogonalUpdate basis update
  Real.sqrt (dot perpendicular perpendicular) / Real.sqrt (dot parallel parallel)

/-- Appendix C.5. Sample coefficients satisfy a product of closed intervals. -/
def sampleSpace {W : Type*} [AddCommGroup W] [Module ℝ W] {T : ℕ}
    (initial : W) (advanced : Fin T → W) (downhill : W) (α β : ℝ) : Set W :=
  {point | ∃ (a : Fin T → ℝ) (b : ℝ), (∀ i, a i ∈ Set.Icc (-α) α) ∧
    b ∈ Set.Icc 0 β ∧ point = taskWise initial a advanced + b • downhill}

def randOptCandidate {T d : ℕ} (initial : Vec d) (advanced : Fin T → Vec d)
    (downhill : Vec d) (a : Vec T) (b : ℝ) : Vec d :=
  taskWise initial a advanced + b • downhill

theorem randOptCandidate_mem {T d : ℕ} (initial : Vec d) (advanced : Fin T → Vec d)
    (downhill : Vec d) {α β : ℝ} (a : Vec T) (b : ℝ)
    (ha : ∀ i, a i ∈ Set.Icc (-α) α) (hb : b ∈ Set.Icc 0 β) :
    randOptCandidate initial advanced downhill a b ∈ sampleSpace initial advanced downhill α β :=
  ⟨a, b, ha, hb, rfl⟩

def downhillDirection {k d : ℕ} (basis : Fin k → Vec d) (gradient : Vec d) : Vec d :=
  -(orthogonalUpdate basis gradient)

def visionRandOptRadii : ℝ × ℝ := (1/10, 1/100)
def languageRandOptRadii : ℝ × ℝ := (1/20, 1/2000)

def topScored {W : Type*} (count : ℕ) (score : W → ℝ) (candidates : List W) : List W :=
  (candidates.mergeSort (fun a b => decide (score b ≤ score a))).take count

def subspaceBest (coefficientGD diagonalSearch bayesianSearch : ℝ) : ℝ :=
  max coefficientGD (max diagonalSearch bayesianSearch)

def sampleWinRate {n : ℕ} (baseline : ℝ) (scores : Fin n → ℝ) : ℝ :=
  ((Finset.univ.filter (fun i => baseline < scores i)).card : ℝ) / n

def l2SP {d : ℕ} (α : ℝ) (initial weight : Vec d) : ℝ :=
  (α / 2) * dot (weight - initial) (weight - initial)

def regularizedLoss {d : ℕ} (loss : Vec d → ℝ) (α : ℝ) (initial weight : Vec d) : ℝ :=
  loss weight + l2SP α initial weight

def entropy {d : ℕ} (p : Vec d) : ℝ := Selective.Theory.crossEntropy p p

def kl {d : ℕ} (p q : Vec d) : ℝ := ∑ i, p i * (Real.log (p i) - Real.log (q i))

def jensenShannon {d : ℕ} (p q : Vec d) : ℝ :=
  let middle := fun i => (p i + q i) / 2
  (kl p middle + kl q middle) / 2

def hardLabel {d : ℕ} (winner : Fin d) : Vec d := fun i => if i = winner then 1 else 0

def softLabel := @Recurrent.softmax

def pseudoLabelLoss {d : ℕ} (label logits : Vec d) : ℝ :=
  Selective.Theory.crossEntropy label (softLabel logits)

def meanTaskLoss {T : ℕ} (taskLoss : Fin T → ℝ) : ℝ := HRMerge.mean taskLoss

def boWarmup (tasks : ℕ) : ℕ := 2 * tasks + 1
def boBudget (singleCoefficientLanguage : Bool) : ℕ := if singleCoefficientLanguage then 20 else 50

def checkpointedBackwardCost (forward recomputation : ℝ) : ℝ := 2 * forward + recomputation
def activationElementsPerLayer (batch length hidden : ℕ) : ℕ := batch * length * hidden
def logitElements (batch length vocabulary : ℕ) : ℕ := batch * length * vocabulary
def effectiveBatch (microBatch accumulations : ℕ) : ℕ := microBatch * accumulations

def loraDelta {m r d : ℕ} (b : Matrix (Fin m) (Fin r) ℝ) (a : Matrix (Fin r) (Fin d) ℝ)
    (α : ℝ) : Matrix (Fin m) (Fin d) ℝ := HRMerge.loraUpdate b a (α / r)

end
end TaskVectorSubspace
