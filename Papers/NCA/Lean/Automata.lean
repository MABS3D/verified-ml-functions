import Papers.GRAM.Lean.Architecture
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Nat.Digits.Lemmas
import Mathlib.Data.Rat.Defs

/-! The grid law, patch vocabulary and rejection sampling of Sections 3.1 and Appendix A. -/

open scoped BigOperators

namespace NCA

abbrev Position (rows cols : ℕ) := Fin rows × Fin cols
abbrev Grid (n rows cols : ℕ) := Position rows cols → Fin n

/-- Kernel slots zero, one and two stand for displacements -1, 0 and 1. -/
def offset {side : ℕ} (i : Fin side) (slot : Fin 3) : Fin side :=
  ⟨(i.val + slot.val + (side - 1)) % side, Nat.mod_lt _ (by have := i.isLt; omega)⟩

@[simp] theorem offset_center {side : ℕ} (i : Fin side) : offset i 1 = i := by
  have hi := i.isLt
  apply Fin.ext
  change (i.val + 1 + (side - 1)) % side = i.val
  rw [show i.val + 1 + (side - 1) = i.val + side by omega, Nat.add_mod_right,
    Nat.mod_eq_of_lt hi]

def neighborhood {n rows cols : ℕ} (grid : Grid n rows cols) (i : Position rows cols)
    (dy dx : Fin 3) : Fin n :=
  grid (offset i.1 dy, offset i.2 dx)

structure Rule (n channels hidden : ℕ) where
  kernel : Fin channels → Fin n → Fin 3 → Fin 3 → ℝ
  convBias : Fin channels → ℝ
  hiddenWeight : Fin hidden → Fin channels → ℝ
  hiddenBias : Fin hidden → ℝ
  outputWeight : Fin n → Fin hidden → ℝ
  outputBias : Fin n → ℝ

abbrev PaperGrid := Grid 10 12 12
abbrev PaperRule := Rule 10 4 16

def paperContextLimit : ℕ := 2048
def paperMinimumRatio : ℚ := 1 / 2

noncomputable section

def paperTemperature : ℝ := 1 / 1000

def convFeatures {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (grid : Grid n rows cols) (i : Position rows cols) (channel : Fin channels) : ℝ :=
  rule.convBias channel +
    ∑ dy : Fin 3, ∑ dx : Fin 3, ∑ a : Fin n,
      rule.kernel channel a dy dx * Gram.oneHot (neighborhood grid i dy dx) a

theorem convFeatures_eq_lookup {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (grid : Grid n rows cols) (i : Position rows cols) (channel : Fin channels) :
    convFeatures rule grid i channel =
      rule.convBias channel + ∑ dy : Fin 3, ∑ dx : Fin 3,
        rule.kernel channel (neighborhood grid i dy dx) dy dx := by
  simp [convFeatures, Gram.oneHot, mul_ite]

def logits {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (grid : Grid n rows cols) (i : Position rows cols) : Fin n → ℝ :=
  Gram.affine rule.outputWeight rule.outputBias fun j =>
    max 0 (Gram.affine rule.hiddenWeight rule.hiddenBias (convFeatures rule grid i) j)

/-- The paper's categorical rule at a single cell, with temperature `τ`. -/
def cellProbability {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (τ : ℝ) (grid : Grid n rows cols) (i : Position rows cols) : Fin n → ℝ :=
  Gram.softmax fun a => logits rule grid i a / τ

theorem cellProbability_sum {n rows cols channels hidden : ℕ} [Nonempty (Fin n)]
    (rule : Rule n channels hidden) (τ : ℝ) (grid : Grid n rows cols) (i : Position rows cols) :
    ∑ a, cellProbability rule τ grid i a = 1 :=
  Gram.softmax_sum _

theorem cellProbability_pos {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (τ : ℝ) (grid : Grid n rows cols) (i : Position rows cols) (a : Fin n) :
    0 < cellProbability rule τ grid i a :=
  Gram.softmax_pos _ _

def gridProbability {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (τ : ℝ) (grid next : Grid n rows cols) : ℝ :=
  ∏ i, cellProbability rule τ grid i (next i)

theorem gridProbability_sum {n rows cols channels hidden : ℕ} [Nonempty (Fin n)]
    (rule : Rule n channels hidden) (τ : ℝ) (grid : Grid n rows cols) :
    ∑ next : Grid n rows cols, gridProbability rule τ grid next = 1 := by
  classical
  simpa only [Fintype.piFinset_univ, gridProbability, cellProbability_sum, Finset.prod_const_one]
    using (Finset.sum_prod_piFinset (Finset.univ : Finset (Fin n)) (cellProbability rule τ grid))

/-- Mass of each grid under the independent uniform initial draws. -/
def initialProbability {n rows cols : ℕ} (_grid : Grid n rows cols) : ℝ :=
  (1 / (n : ℝ)) ^ (rows * cols)

theorem initialProbability_sum {n rows cols : ℕ} (hn : 0 < n) :
    ∑ grid : Grid n rows cols, initialProbability grid = 1 := by
  classical
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp [initialProbability, Fintype.card_prod, nsmul_eq_mul, one_div, inv_pow, hn']

/-- The uniform initial mass times the conditional transitions along a fixed-rule trajectory. -/
def trajectoryProbability {n rows cols channels hidden steps : ℕ}
    (rule : Rule n channels hidden) (τ : ℝ) (states : Fin (steps + 1) → Grid n rows cols) : ℝ :=
  initialProbability (states 0) *
    ∏ t : Fin steps, gridProbability rule τ (states t.castSucc) (states t.succ)

theorem trajectoryProbability_zero {n rows cols channels hidden : ℕ}
    (rule : Rule n channels hidden) (τ : ℝ) (states : Fin 1 → Grid n rows cols) :
    trajectoryProbability rule τ states = initialProbability (states 0) := by
  simp [trajectoryProbability]

/-- Draws are indexed by the step and cell so every cell sees the same previous grid. -/
abbrev Draw (n rows cols : ℕ) := ℕ → Position rows cols → (Fin n → ℝ) → Fin n

def nextGrid {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (τ : ℝ) (draw : Draw n rows cols) (time : ℕ) (grid : Grid n rows cols) : Grid n rows cols :=
  fun i => draw time i (cellProbability rule τ grid i)

def stateAt {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden) (τ : ℝ)
    (draw : Draw n rows cols) (start : Grid n rows cols) : ℕ → Grid n rows cols
  | 0 => start
  | t + 1 => nextGrid rule τ draw t (stateAt rule τ draw start t)

def rollout {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden) (τ : ℝ)
    (draw : Draw n rows cols) (start : Grid n rows cols) (steps : ℕ) : List (Grid n rows cols) :=
  List.ofFn fun t : Fin (steps + 1) => stateAt rule τ draw start t.val

@[simp] theorem rollout_length {n rows cols channels hidden : ℕ} (rule : Rule n channels hidden)
    (τ : ℝ) (draw : Draw n rows cols) (start : Grid n rows cols) (steps : ℕ) :
    (rollout rule τ draw start steps).length = steps + 1 := by
  simp [rollout]

end

/-- Little-endian base-`n` token of a patch listed in row-major order. -/
def patchCode {n count : ℕ} (digits : Fin count → Fin n) : ℕ :=
  Nat.ofDigits n (List.ofFn fun i => (digits i).val)

theorem patchCode_eq_sum {n count : ℕ} (digits : Fin count → Fin n) :
    patchCode digits = ∑ i, (digits i).val * n ^ i.val := by
  induction count with
  | zero => simp [patchCode]
  | succ k ih =>
    have hhead : patchCode digits = (digits 0).val + n * patchCode (fun i => digits i.succ) := by
      rw [patchCode, List.ofFn_succ, Nat.ofDigits_cons, patchCode]
    rw [hhead, ih, Fin.sum_univ_succ, Finset.mul_sum]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => by ring

theorem patchCode_lt {n count : ℕ} (hn : 1 < n) (digits : Fin count → Fin n) :
    patchCode digits < n ^ count := by
  have hd : ∀ a ∈ List.ofFn (fun i => (digits i).val), a < n := by
    intro a ha
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
    exact (digits i).isLt
  simpa only [patchCode, List.length_ofFn] using Nat.ofDigits_lt_base_pow_length hn hd

/-- The full vocabulary contains exactly one token per length-`count` base-`n` digit list. -/
theorem patchVocabulary_bijective {n : ℕ} (hn : 1 < n) (count : ℕ) :
    Set.BijOn (Nat.ofDigits n) {ds | ds.length = count ∧ ∀ d ∈ ds, d < n}
      {token | token < n ^ count} :=
  Nat.bijOn_ofDigits hn count

/-- Coordinates are split into patch coordinates and coordinates within the patch. -/
def patchDigits {n patchSize patchRows patchCols : ℕ}
    (grid : Grid n (patchRows * patchSize) (patchCols * patchSize))
    (patch : Position patchRows patchCols) (i : Fin (patchSize * patchSize)) : Fin n :=
  let localPos := finProdFinEquiv.symm i
  grid (finProdFinEquiv (patch.1, localPos.1), finProdFinEquiv (patch.2, localPos.2))

def gridTokens {n patchSize patchRows patchCols : ℕ}
    (grid : Grid n (patchRows * patchSize) (patchCols * patchSize)) : List ℕ :=
  List.ofFn fun i : Fin (patchRows * patchCols) =>
    patchCode (patchDigits grid (finProdFinEquiv.symm i))

@[simp] theorem gridTokens_length {n patchSize patchRows patchCols : ℕ}
    (grid : Grid n (patchRows * patchSize) (patchCols * patchSize)) :
    (gridTokens grid).length = patchRows * patchCols := by
  simp [gridTokens]

theorem patchCount_eq {p patchRows patchCols : ℕ} (hp : 0 < p) :
    (patchRows * p) * (patchCols * p) / p ^ 2 = patchRows * patchCols := by
  rw [show patchRows * p * (patchCols * p) = (patchRows * patchCols) * p ^ 2 by ring]
  exact Nat.mul_div_cancel _ (pow_pos hp _)

def tokenize {n patchSize patchRows patchCols : ℕ}
    (grids : List (Grid n (patchRows * patchSize) (patchCols * patchSize))) : List ℕ :=
  grids.flatMap gridTokens

@[simp] theorem tokenize_length {n patchSize patchRows patchCols : ℕ}
    (grids : List (Grid n (patchRows * patchSize) (patchCols * patchSize))) :
    (tokenize grids).length = grids.length * (patchRows * patchCols) := by
  induction grids with
  | nil => simp [tokenize]
  | cons g gs ih => simp [tokenize, Nat.add_mul, Nat.add_comm]

def frameGrid {n patchSize patchRows patchCols : ℕ}
    (grid : Grid n (patchRows * patchSize) (patchCols * patchSize)) : List ℕ :=
  let vocab := n ^ (patchSize * patchSize)
  vocab :: (gridTokens grid ++ [vocab + 1])

@[simp] theorem frameGrid_length {n patchSize patchRows patchCols : ℕ}
    (grid : Grid n (patchRows * patchSize) (patchCols * patchSize)) :
    (frameGrid grid).length = patchRows * patchCols + 2 := by
  simp [frameGrid, Nat.add_assoc]

/-- Section 3.1's framed sequence, with the two special IDs following the patch vocabulary. -/
def framedTokens {n patchSize patchRows patchCols : ℕ}
    (grids : List (Grid n (patchRows * patchSize) (patchCols * patchSize)))
    (limit : ℕ := paperContextLimit) : List ℕ :=
  (grids.flatMap frameGrid).take limit

theorem framedTokens_length {n patchSize patchRows patchCols : ℕ}
    (grids : List (Grid n (patchRows * patchSize) (patchCols * patchSize))) (limit : ℕ) :
    (framedTokens grids limit).length =
      min limit (grids.length * (patchRows * patchCols + 2)) := by
  simp [framedTokens]

theorem paperGridTokens_length (grid : PaperGrid) :
    (gridTokens (patchSize := 2) (patchRows := 6) (patchCols := 6) grid).length = 36 := by
  simp

theorem paperPatchVocabulary : (10 : ℕ) ^ (2 ^ 2) = 10000 := by decide

def reportedFiniteCompressionBands : List (ℚ × ℚ) :=
  [(1 / 5, 3 / 10), (3 / 10, 2 / 5), (2 / 5, paperMinimumRatio)]

def reportedAlphabetSizes : Finset ℕ := {2, 10, 15}

def compressionRatio (raw compressed : List UInt8) : ℚ :=
  (compressed.length : ℚ) / raw.length

def compressionPercent (raw compressed : List UInt8) : ℚ :=
  100 * compressionRatio raw compressed

theorem compressionRatio_mem {raw compressed : List UInt8} (hraw : 0 < raw.length)
    (hcompressed : 0 < compressed.length) (hsize : compressed.length ≤ raw.length) :
    compressionRatio raw compressed ∈ Set.Ioc (0 : ℚ) 1 := by
  have hr : (0 : ℚ) < raw.length := by exact_mod_cast hraw
  exact ⟨div_pos (by exact_mod_cast hcompressed) hr,
    (div_le_iff₀ hr).2 (by simpa only [one_mul] using
      (show (compressed.length : ℚ) ≤ raw.length by exact_mod_cast hsize))⟩

theorem compressionRatio_gt_one {raw compressed : List UInt8} (hraw : 0 < raw.length) :
    1 < compressionRatio raw compressed ↔ raw.length < compressed.length := by
  have hr : (0 : ℚ) < raw.length := by exact_mod_cast hraw
  rw [compressionRatio, lt_div_iff₀ hr, one_mul]
  exact Nat.cast_lt

theorem paperCompressionThreshold (raw compressed : List UInt8) :
    paperMinimumRatio < compressionRatio raw compressed ↔
      50 < compressionPercent raw compressed := by
  unfold paperMinimumRatio compressionPercent
  constructor <;> intro h <;> linarith

structure Trial (n rows cols channels hidden : ℕ) where
  rule : Rule n channels hidden
  initial : Grid n rows cols
  draw : Draw n rows cols

structure Sample (n rows cols channels hidden : ℕ) where
  rule : Rule n channels hidden
  trajectory : List (Grid n rows cols)
  tokens : List ℕ

def firstAccepted {X : Type*} (score : X → ℚ) (threshold : ℚ) (trials : List X) : Option X :=
  trials.find? (fun x => decide (threshold < score x))

theorem firstAccepted_above {X : Type*} (score : X → ℚ) (threshold : ℚ) (trials : List X)
    (x : X) (h : firstAccepted score threshold trials = some x) : threshold < score x :=
  of_decide_eq_true (List.find?_some (p := fun y : X => decide (threshold < score y)) h)

theorem firstAccepted_iff {X : Type*} (score : X → ℚ) (threshold : ℚ) (trials : List X)
    (x : X) :
    firstAccepted score threshold trials = some x ↔
      threshold < score x ∧ ∃ before after, trials = before ++ x :: after ∧
        ∀ prior ∈ before, score prior ≤ threshold := by
  rw [firstAccepted, List.find?_eq_some_iff_append]
  simp [not_lt]

/-- Algorithm 1 on a supplied stream of trial draws. Serialization and gzip are byte oracles. -/
noncomputable def sampleComplexNCA {n p pr pc channels hidden : ℕ} (τ : ℝ) (steps : ℕ)
    (serialize : List ℕ → List UInt8) (gzip : List UInt8 → List UInt8) (threshold : ℚ)
    (trials : List (Trial n (pr * p) (pc * p) channels hidden)) :
    Option (Sample n (pr * p) (pc * p) channels hidden) :=
  firstAccepted (fun sample =>
    let raw := serialize sample.tokens
    compressionRatio raw (gzip raw)) threshold
    (trials.map fun trial =>
      let states := rollout trial.rule τ trial.draw trial.initial steps
      ⟨trial.rule, states, tokenize states⟩)

example : patchCode (n := 10) (![1, 2, 3, 4] : Fin 4 → Fin 10) = 4321 := by decide

end NCA
