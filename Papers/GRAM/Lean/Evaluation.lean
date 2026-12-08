import Papers.GRAM.Lean.Training
import Mathlib.LinearAlgebra.Matrix.PosDef

/-! Mathematical definitions behind §4 and Appendices B–D.
Empirical measurements are inputs to these definitions. -/

open scoped BigOperators

namespace Gram

def passAtK [DecidableEq Y] (target : Y) (answers : List Y) (k : ℕ) : Bool :=
  (answers.take k).contains target

theorem passAtTwo_iff [DecidableEq Y] (target a b : Y) :
    passAtK target [a, b] 2 = true ↔ a = target ∨ b = target := by
  simp [passAtK, eq_comm (a := target)]

noncomputable def validityRate (valid : Fin n → Bool) : ℝ :=
  (∑ i, correctReward (valid i)) / n

def foundSolutions [DecidableEq Y] (sampled valid : Finset Y) : ℕ :=
  (sampled ∩ valid).card

noncomputable def coverage [DecidableEq Y] (sampled valid : Finset Y) : ℝ :=
  (foundSolutions sampled valid : ℝ) / valid.card

theorem coverage_le_one [DecidableEq Y] (sampled valid : Finset Y) :
    coverage sampled valid ≤ 1 := by
  by_cases hv : valid = ∅
  · simp [coverage, hv]
  · have hp : (0 : ℝ) < valid.card := by
      exact_mod_cast Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hv)
    rw [coverage, div_le_one hp]
    exact_mod_cast Finset.card_le_card (Finset.inter_subset_right (s₁ := sampled) (s₂ := valid))

noncomputable def weightedCoverage (recovered total : Fin n → ℕ) : ℝ :=
  (∑ i, (recovered i : ℝ)) / ∑ i, (total i : ℝ)

noncomputable def uniqueFraction [DecidableEq Y] (validSamples : List Y) : ℝ :=
  (validSamples.toFinset.card : ℝ) / validSamples.length

/-- Every row places one queen; the other constraints are on columns and diagonals. -/
def validQueens {n : ℕ} (column : Fin n → Fin n) : Prop :=
  Function.Injective column ∧
  ∀ i j : Fin n, i ≠ j →
    i.val + (column i).val ≠ j.val + (column j).val ∧
    (i.val : ℤ) - (column i).val ≠ j.val - (column j).val

def completesQueens {n : ℕ} (clues : Finset (Fin n × Fin n)) (column : Fin n → Fin n) : Prop :=
  validQueens column ∧ ∀ cell ∈ clues, column cell.1 = cell.2

/-- Upper-triangular edges are counted once. -/
def graphConflicts {n k : ℕ} (adj : Fin n → Fin n → Bool) (colors : Fin n → Fin k) : ℕ :=
  (Finset.univ.filter fun ij : Fin n × Fin n =>
    ij.1 < ij.2 ∧ adj ij.1 ij.2 = true ∧ colors ij.1 = colors ij.2).card

theorem graphConflicts_zero_iff {n k : ℕ} (adj : Fin n → Fin n → Bool)
    (colors : Fin n → Fin k) : graphConflicts adj colors = 0 ↔
      ∀ i j, i < j → adj i j = true → colors i ≠ colors j := by
  simp only [graphConflicts, Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem,
    Prod.forall, Finset.mem_filter, Finset.mem_univ, true_and, not_and, ne_eq]

def canonicalColors [DecidableEq C] (colors : List C) : List ℕ :=
  colors.map (fun color => colors.eraseDups.idxOf color)

example : canonicalColors [5, 3, 5, 4, 3] = [0, 1, 0, 2, 1] := by decide

def graphInput {n : ℕ} (adj : Fin n → Fin n → Bool) : List ℕ :=
  (List.finRange n).flatMap fun i =>
    ((List.finRange n).filter (i ≤ ·)).map fun j => if adj i j then 2 else 1

def graphOutput {n : ℕ} (colors : Fin n → Fin 3) : List ℕ :=
  (List.finRange n).map (fun i => 3 + (colors i).val) ++ List.replicate (n * (n + 1) / 2 - n) 0

def chromaticNumberIsThree {n : ℕ} (adj : Fin n → Fin n → Bool) : Prop :=
  (∃ colors : Fin n → Fin 3, graphConflicts adj colors = 0) ∧
  ¬ ∃ colors : Fin n → Fin 2, graphConflicts adj colors = 0

abbrev SudokuIndex := Fin 3 × Fin 3
abbrev SudokuBoard := SudokuIndex → SudokuIndex → Fin 9

def validSudoku (board : SudokuBoard) : Prop :=
  (∀ row, Function.Bijective (board row)) ∧
  (∀ col, Function.Bijective (fun row => board row col)) ∧
  (∀ br bc : Fin 3, Function.Bijective
    (fun ij : SudokuIndex => board (br, ij.1) (bc, ij.2)))

def sudokuToken (digit : Fin 9) : ℕ := digit.val + 2
def sudokuBlank : ℕ := 1

def arcTransform {R C V : Type*} (coords : R ≃ C) (colors : Equiv.Perm V)
    (grid : R → V) : C → V := fun i => colors (grid (coords.symm i))

@[simp] theorem arcTransform_inverse {R C V : Type*} (coords : R ≃ C)
    (colors : Equiv.Perm V) (grid : R → V) :
    arcTransform coords.symm colors.symm (arcTransform coords colors grid) = grid := by
  funext i
  simp [arcTransform]

def arcQuarterTurn {n : ℕ} : Equiv.Perm (Fin n × Fin n) where
  toFun := fun (i, j) => (j, i.rev)
  invFun := fun (i, j) => (j.rev, i)
  left_inv := by intro x; simp
  right_inv := by intro x; simp

def arcReflect {n : ℕ} : Equiv.Perm (Fin n × Fin n) where
  toFun := fun (i, j) => (i, j.rev)
  invFun := fun (i, j) => (i, j.rev)
  left_inv := by intro x; simp
  right_inv := by intro x; simp

noncomputable def computeBudget (perIteration : ℝ) (depth width : ℕ) : ℝ :=
  perIteration * depth * width

theorem computeBudget_exchange (perIteration : ℝ) (depth width : ℕ) :
    computeBudget perIteration depth width = computeBudget perIteration width depth := by
  unfold computeBudget
  ring

/-- Table 11 interpolates the log of compute against accuracy. -/
noncomputable def computeAtAccuracy (c₀ a₀ c₁ a₁ target : ℝ) : ℝ :=
  Real.exp (Real.log c₀ + (target - a₀) / (a₁ - a₀) * (Real.log c₁ - Real.log c₀))

theorem computeAtAccuracy_left {c₀ : ℝ} (hc : 0 < c₀) (a₀ c₁ a₁ : ℝ) :
    computeAtAccuracy c₀ a₀ c₁ a₁ a₀ = c₀ := by simp [computeAtAccuracy, Real.exp_log hc]

theorem computeAtAccuracy_right {c₁ : ℝ} (hc : 0 < c₁) (c₀ a₀ a₁ : ℝ) (ha : a₁ ≠ a₀) :
    computeAtAccuracy c₀ a₀ c₁ a₁ a₁ = c₁ := by
  unfold computeAtAccuracy
  rw [div_self (sub_ne_zero.mpr ha), one_mul]
  convert Real.exp_log hc using 2
  ring

noncomputable def sampleMean (x : Fin n → ℝ) : ℝ := (∑ i, x i) / n

noncomputable def sampleSD (x : Fin n → ℝ) : ℝ :=
  Real.sqrt ((∑ i, (x i - sampleMean x) ^ 2) / ((n - 1 : ℕ) : ℝ))

noncomputable def inceptionScore {V : Type*} [Fintype V] (classifier : Fin n → V → ℝ) : ℝ :=
  let marginal := fun v => sampleMean (fun i => classifier i v)
  Real.exp (sampleMean fun i => ∑ v,
    if classifier i v = 0 then 0 else
      classifier i v * Real.log (classifier i v / marginal v))

noncomputable def featureMean (x : Fin n → Fin d → ℝ) (j : Fin d) : ℝ :=
  sampleMean fun i => x i j

noncomputable def covariance (x : Fin n → Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  fun j k => (∑ i, (x i j - featureMean x j) * (x i k - featureMean x k)) /
    ((n - 1 : ℕ) : ℝ)

/-- The unique PSD square root can be supplied as a spectral certificate. -/
def IsPSDSquareRoot (a root : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  root.PosSemidef ∧ root * root = a

/-- Fréchet distance with a certified PSD square root for the symmetric product
of covariance matrices. `rootA` is the square root of the first covariance. -/
noncomputable def fid {n m d : ℕ} (real : Fin n → Fin d → ℝ) (generated : Fin m → Fin d → ℝ)
    (rootA : Matrix (Fin d) (Fin d) ℝ) (_hA : IsPSDSquareRoot (covariance real) rootA)
    (rootAB : Matrix (Fin d) (Fin d) ℝ)
    (_hAB : IsPSDSquareRoot (rootA * covariance generated * rootA) rootAB) : ℝ :=
  (∑ j, (featureMean real j - featureMean generated j) ^ 2) +
    ∑ j, (covariance real j j + covariance generated j j - 2 * rootAB j j)

/-- D.10 uses two principal directions, computed on the reference set. -/
noncomputable def pcaProjection (mean : Fin d → ℝ) (direction : Fin 2 → Fin d → ℝ)
    (point : Fin d → ℝ) : Fin 2 → ℝ :=
  fun i => ∑ j, direction i j * (point j - mean j)

inductive Task
  | sudoku | sudokuGeneration | arc1 | arc2 | queens8 | queens10 | coloring8 | coloring10 | mnist
  deriving DecidableEq

def Task.length : Task → ℕ
  | .sudoku | .sudokuGeneration => 81
  | .arc1 | .arc2 => 900
  | .queens8 => 8 ^ 2
  | .queens10 => 10 ^ 2
  | .coloring8 => 8 * (8 + 1) / 2
  | .coloring10 => 10 * (10 + 1) / 2
  | .mnist => 14 ^ 2

def Task.vocab : Task → ℕ
  | .sudoku | .sudokuGeneration => 11
  | .arc1 | .arc2 => 12
  | .queens8 | .queens10 | .mnist => 3
  | .coloring8 | .coloring10 => 6

noncomputable def Task.beta : Task → ℝ
  | .sudoku | .arc2 => 0.1
  | .sudokuGeneration => 0.05
  | .arc1 => 0.04
  | .queens8 => 0.07
  | .queens10 => 0.045
  | .coloring8 => 0.5
  | .coloring10 => 0.45
  | .mnist => 0.015

def Task.refinements : Task → ℕ
  | .sudoku => 6
  | _ => 4

def paperTransitions : ℕ := 3
def paperSupervisionSteps : ℕ := 16
def paperRegisters : ℕ := 16
def paperHiddenDimension : ℕ := 512
def paperAttentionHeads : ℕ := 8
def paperFeedForwardDimension : ℕ := 512

end Gram
