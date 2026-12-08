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

noncomputable section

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

/-- Section 3.1's framed sequence, with the two special IDs following the patch vocabulary. -/
def framedTokens {n patchSize patchRows patchCols : ℕ}
    (grids : List (Grid n (patchRows * patchSize) (patchCols * patchSize)))
    (limit : ℕ := 2048) : List ℕ :=
  let vocab := n ^ (patchSize * patchSize)
  (grids.flatMap fun grid => vocab :: (gridTokens grid ++ [vocab + 1])).take limit

def compressionRatio (raw compressed : List UInt8) : ℚ :=
  (compressed.length : ℚ) / raw.length

def compressionPercent (raw compressed : List UInt8) : ℚ :=
  100 * compressionRatio raw compressed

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
