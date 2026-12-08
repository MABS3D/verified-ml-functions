import Papers.GRAM.Lean.Architecture
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.Normed.Algebra.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Data.List.MinMax
import Mathlib.Data.List.Rotate
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.MeasureTheory.Measure.MeasureSpace
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Topology.Order.Basic

open scoped BigOperators ENNReal Matrix NNReal Topology
open Filter

namespace Recurrent.MechanisticLoops
noncomputable section

abbrev attention := @Gram.attentionHead

/-- The logits in equation (1), with a shared query/key head dimension. -/
def projectedScores {t d k : ℕ} (x : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK : Matrix (Fin d) (Fin k) ℝ) : Matrix (Fin t) (Fin t) ℝ :=
  (Real.sqrt k)⁻¹ • ((x * wQ) * (x * wK)ᵀ)

theorem projectedScores_sandwich {t d k : ℕ} (x : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK : Matrix (Fin d) (Fin k) ℝ) :
    projectedScores x wQ wK = (Real.sqrt k)⁻¹ • (x * (wQ * wKᵀ) * xᵀ) := by
  simp only [projectedScores, Matrix.transpose_mul, Matrix.mul_assoc]

def rowSoftmax {t : ℕ} (scores : Matrix (Fin t) (Fin t) ℝ) : Matrix (Fin t) (Fin t) ℝ :=
  Matrix.of fun i => Gram.softmax (scores i)

def causalSoftmax {t : ℕ} (scores : Matrix (Fin t) (Fin t) ℝ) : Matrix (Fin t) (Fin t) ℝ :=
  Matrix.of fun i j =>
    if j ≤ i then Real.exp (scores i j) / ∑ k ∈ Finset.univ.filter (· ≤ i), Real.exp (scores i k)
    else 0

theorem causalSoftmax_sum {t : ℕ} (scores : Matrix (Fin t) (Fin t) ℝ) (i : Fin t) :
    ∑ j ∈ Finset.univ.filter (· ≤ i), causalSoftmax scores i j = 1 := by
  let keys := Finset.univ.filter (· ≤ i)
  have hpos : 0 < ∑ j ∈ keys, Real.exp (scores i j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, by simp [keys]⟩
  have hterm (j : Fin t) (hj : j ∈ keys) :
      causalSoftmax scores i j = Real.exp (scores i j) / ∑ k ∈ keys, Real.exp (scores i k) := by
    rw [causalSoftmax, Matrix.of_apply, if_pos (Finset.mem_filter.mp hj).2]
  change ∑ j ∈ keys, causalSoftmax scores i j = 1
  rw [Finset.sum_congr rfl hterm, ← Finset.sum_div, div_self hpos.ne']

/-- Equation (1), with the causal restriction available for the mixing experiments. -/
def projectedAttention {t d k : ℕ} (x : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK wV : Matrix (Fin d) (Fin k) ℝ) (causal : Bool := false) : Matrix (Fin t) (Fin k) ℝ :=
  let scores := projectedScores x wQ wK
  (if causal then causalSoftmax scores else rowSoftmax scores) * (x * wV)

theorem projectedAttention_eq_head {t d k : ℕ} (x : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK wV : Matrix (Fin d) (Fin k) ℝ) :
    projectedAttention x wQ wK wV = attention (x * wQ) (x * wK) (x * wV) := by
  have hrow (i : Fin t) :
      projectedScores x wQ wK i =
        fun col => (∑ j, (x * wQ) i j * (x * wK) col j) / Real.sqrt k := by
    funext col
    simp only [projectedScores, Matrix.smul_apply, Matrix.mul_apply, Matrix.transpose_apply,
      smul_eq_mul, div_eq_inv_mul]
  ext i j
  simp only [projectedAttention, Bool.false_eq_true, if_false, rowSoftmax, Matrix.of_apply,
    hrow, Matrix.mul_apply, Gram.attentionHead]

def block {E : Type*} [Add E] (n₁ n₂ n₃ n₄ attn mlp : E → E) (x : E) : E :=
  let mid := n₂ (x + attn (n₁ x))
  n₄ (mid + mlp (n₃ mid))

/-- Ouro's two extra norms in Table 1 act on the sublayer outputs. -/
def ouroBlock {E : Type*} [Add E] (n attn mlp : E → E) (x : E) : E :=
  block n id n id (n ∘ attn) (n ∘ mlp) x

def stack {E : Type*} (layers : List (E → E)) (x : E) : E :=
  layers.foldl (fun s f => f s) x

theorem stack_append {E : Type*} (a b : List (E → E)) (x : E) :
    stack (a ++ b) x = stack b (stack a x) := List.foldl_append

def cycle {E X : Type*} (layers : List (E → E)) (inject : X → E → E) (input : X) (x : E) : E :=
  stack layers (inject input x)

/-- The two halves of the input-injection matrix act on the input and latent channels. -/
def injectInput {t d : ℕ} (w : Matrix (Fin d ⊕ Fin d) (Fin d) ℝ)
    (input latent : Matrix (Fin t) (Fin d) ℝ) : Matrix (Fin t) (Fin d) ℝ :=
  Matrix.fromCols input latent * w

theorem injectInput_split {t d : ℕ} (wI wZ : Matrix (Fin d) (Fin d) ℝ)
    (input latent : Matrix (Fin t) (Fin d) ℝ) :
    injectInput (Matrix.fromRows wI wZ) input latent = input * wI + latent * wZ :=
  Matrix.fromCols_mul_fromRows _ _ _ _

def run {E : Type*} (f : E → E) (n : ℕ) (x : E) : E := f^[n] x

def shiftIndex (k j i : ℕ) : ℕ := (i + j) % k

theorem shiftIndex_succ (k j i : ℕ) : shiftIndex k (j + 1) i = shiftIndex k j (i + 1) := by
  unfold shiftIndex
  congr 1
  omega

theorem shiftIndex_wrap (k j : ℕ) : shiftIndex k j k = shiftIndex k j 0 := by
  simp [shiftIndex]

/-- Equations (6) and (7), with the prefix moved to the end of the layer list. -/
theorem rotated_apply {E : Type*} (a b : List (E → E)) (y : E) :
    stack ((a ++ b).rotate a.length) y = stack a (stack b y) := by
  rw [List.rotate_append_length_eq, stack_append]

/-- Equation (9), starting with (5) and applying the prefix to both sides in (8). -/
theorem rotated_fixed {E : Type*} (a b : List (E → E)) (z : E)
    (h : stack (a ++ b) z = z) :
    stack (b ++ a) (stack a z) = stack a z := by
  have pushed : stack a (stack (a ++ b) z) = stack a z := congrArg (stack a) h
  simpa only [stack_append] using pushed

/-- Proposition 3.1 for any cyclic rotation, including displacements beyond one loop. -/
theorem cycle_rotation_fixed {E : Type*} (layers : List (E → E)) (j : ℕ) (z : E)
    (h : stack layers z = z) :
    stack (layers.rotate j) (stack (layers.take (j % layers.length)) z) =
      stack (layers.take (j % layers.length)) z := by
  rw [List.rotate_eq_drop_append_take_mod]
  apply rotated_fixed
  rwa [List.take_append_drop]

def entropy {I : Type*} (scored : Finset I) (p : I → ℝ) : ℝ :=
  -(∑ i ∈ scored, p i * Real.log (p i))

theorem entropy_nonneg {I : Type*} (s : Finset I) (p : I → ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i) (hsum : ∑ i ∈ s, p i = 1) : 0 ≤ entropy s p := by
  have h : (∑ i ∈ s, Real.negMulLog (p i)) = entropy s p := by
    simp only [entropy, Real.negMulLog_eq_neg, Finset.sum_neg_distrib]
  rw [← h]
  exact Finset.sum_nonneg fun i hi =>
    Real.negMulLog_nonneg (hp i hi) ((Finset.single_le_sum hp hi).trans_eq hsum)

theorem entropy_le_log_card {I : Type*} (s : Finset I) (p : I → ℝ)
    (hne : s.Nonempty) (hp : ∀ i ∈ s, 0 ≤ p i) (hsum : ∑ i ∈ s, p i = 1) :
    entropy s p ≤ Real.log (s.card : ℝ) := by
  let c : ℝ := s.card
  have hc : 0 < c := by
    change (0 : ℝ) < (s.card : ℝ)
    exact_mod_cast Finset.card_pos.mpr hne
  have hw : (∑ _i ∈ s, (1 / c : ℝ)) = 1 := by
    rw [Finset.sum_const, nsmul_eq_mul]
    change c * (1 / c) = 1
    field_simp
  have hmean : (∑ i ∈ s, (1 / c : ℝ) • p i) = 1 / c := by
    simp only [smul_eq_mul, ← Finset.mul_sum, hsum, mul_one]
  have hj := Real.concaveOn_negMulLog.le_map_sum
    (fun _ _ => one_div_nonneg.mpr hc.le) hw hp
  rw [hmean] at hj
  calc
    entropy s p = c * (∑ i ∈ s, (1 / c : ℝ) • Real.negMulLog (p i)) := by
      simp only [entropy, Real.negMulLog_eq_neg, smul_eq_mul, ← Finset.mul_sum,
        Finset.sum_neg_distrib]
      field_simp
    _ ≤ c * Real.negMulLog (1 / c) := mul_le_mul_of_nonneg_left hj hc.le
    _ = Real.log c := by
      simp only [Real.negMulLog_eq_neg, Real.log_div one_ne_zero hc.ne', Real.log_one, zero_sub]
      field_simp
def mixing {n : ℕ} (a : Fin n → Fin n → ℝ) : ℝ :=
  (∑ i ∈ Finset.univ.filter (fun i : Fin n => 0 < i.val),
    entropy (Finset.univ.filter (fun j => j ≤ i)) (a i) / Real.log (i.val + 1)) /
    (n - 1 : ℕ)

theorem mixing_mem {n : ℕ} (hn : 2 ≤ n) (a : Fin n → Fin n → ℝ)
    (ha : ∀ i j, 0 ≤ a i j)
    (hs : ∀ i, ∑ j ∈ Finset.univ.filter (· ≤ i), a i j = 1) :
    mixing a ∈ Set.Icc (0 : ℝ) 1 := by
  let rows := Finset.univ.filter (fun i : Fin n => 0 < i.val)
  let keys (i : Fin n) := Finset.univ.filter (· ≤ i)
  let first : Fin n := ⟨0, by omega⟩
  have hRows : rows = Finset.univ.erase first := by
    ext i
    simp only [rows, Finset.mem_filter, Finset.mem_univ, true_and, and_true, Finset.mem_erase, ne_eq]
    rw [Fin.ext_iff]
    change 0 < i.val ↔ ¬i.val = 0
    omega
  have hCard : rows.card = n - 1 := by
    rw [hRows, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
  have hRow (i : Fin n) (hi : i ∈ rows) :
      entropy (keys i) (a i) / Real.log (i.val + 1) ∈ Set.Icc (0 : ℝ) 1 := by
    have hKeys : keys i = Finset.Iic i := by ext j; simp [keys]
    have hne : (keys i).Nonempty := ⟨i, by simp [keys]⟩
    have hl : 0 < Real.log ((i.val : ℝ) + 1) := by
      apply Real.log_pos
      have h : (0 : ℝ) < i.val := by exact_mod_cast (Finset.mem_filter.mp hi).2
      linarith
    have hle := entropy_le_log_card _ _ hne (fun j _ => ha i j) (hs i)
    rw [hKeys, Fin.card_Iic, Nat.cast_add, Nat.cast_one] at hle
    exact ⟨div_nonneg (entropy_nonneg _ _ (fun j _ => ha i j) (hs i)) hl.le,
      (div_le_iff₀ hl).mpr (by simpa only [one_mul, hKeys] using hle)⟩
  change (∑ i ∈ rows, entropy (keys i) (a i) / Real.log (i.val + 1)) /
    ((n - 1 : ℕ) : ℝ) ∈ Set.Icc (0 : ℝ) 1
  have hn' : 0 < ((n - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < n - 1 by omega)
  constructor
  · exact div_nonneg (Finset.sum_nonneg fun i hi => (hRow i hi).1) hn'.le
  · apply (div_le_iff₀ hn').2
    calc
      _ ≤ ∑ _i ∈ rows, (1 : ℝ) := Finset.sum_le_sum fun i hi => (hRow i hi).2
      _ = _ := by simp [hCard]

def sinkScore {n : ℕ} (a : Fin n → Fin n → ℝ) (k : Fin n) : ℝ :=
  (∑ i, a i k) / n

def sinkRate {h n : ℕ} (a : Fin h → Fin n → Fin n → ℝ) (k : Fin n) (τ : ℝ) : ℝ :=
  ((Finset.univ.filter fun i => τ ≤ sinkScore (a i) k).card : ℝ) / h

def meanRowEntropy {n : ℕ} (a : Fin n → Fin n → ℝ) : ℝ :=
  (∑ i, entropy Finset.univ (a i)) / n

def columnConcentration {n : ℕ} (a : Fin n → Fin n → ℝ) : ℝ :=
  1 - entropy Finset.univ (sinkScore a) / Real.log n

theorem columnConcentration_eq {n : ℕ} (a : Fin n → Fin n → ℝ) :
    columnConcentration a = 1 + (∑ j, sinkScore a j * Real.log (sinkScore a j)) / Real.log n := by
  simp only [columnConcentration, entropy, neg_div, sub_neg_eq_add]

theorem sinkScore_sum {n : ℕ} (a : Fin (n + 1) → Fin (n + 1) → ℝ)
    (h : ∀ i, ∑ j, a i j = 1) : ∑ j, sinkScore a j = 1 := by
  simp only [sinkScore, ← Finset.sum_div]
  rw [Finset.sum_comm]
  simp [h, show (n : ℝ) + 1 ≠ 0 by positivity]

theorem columnConcentration_mem {n : ℕ} (hn : 0 < n) (a : Fin (n + 1) → Fin (n + 1) → ℝ)
    (ha : ∀ i j, 0 ≤ a i j) (hs : ∀ i, ∑ j, a i j = 1) :
    columnConcentration a ∈ Set.Icc (0 : ℝ) 1 := by
  have hp : ∀ j ∈ Finset.univ, 0 ≤ sinkScore a j :=
    fun j _ => div_nonneg (Finset.sum_nonneg fun i _ => ha i j) (by positivity)
  have hlog : 0 < Real.log ((n + 1 : ℕ) : ℝ) := by
    apply Real.log_pos
    exact_mod_cast (show 1 < n + 1 by omega)
  have hne : (Finset.univ : Finset (Fin (n + 1))).Nonempty := Finset.univ_nonempty
  have hle := entropy_le_log_card _ _ hne hp (sinkScore_sum a hs)
  simp only [Finset.card_univ, Fintype.card_fin] at hle
  exact ⟨sub_nonneg.mpr ((div_le_iff₀ hlog).2 (by simpa only [one_mul] using hle)),
    sub_le_self _ (div_nonneg (entropy_nonneg _ _ hp (sinkScore_sum a hs)) hlog.le)⟩

def mean {n : ℕ} (series : Fin n → ℝ) : ℝ := (∑ i, series i) / n

def centeredTime {n : ℕ} (i : Fin n) : ℝ := (i.val : ℝ) - ((n : ℝ) - 1) / 2

def linearSlope {n : ℕ} (series : Fin n → ℝ) : ℝ :=
  (∑ i, centeredTime i * series i) / ∑ i : Fin n, centeredTime i ^ 2

def linearIntercept {n : ℕ} (series : Fin n → ℝ) : ℝ :=
  mean series - linearSlope series * (((n : ℝ) - 1) / 2)

def detrend {n : ℕ} (series : Fin n → ℝ) (i : Fin n) : ℝ :=
  series i - mean series - linearSlope series * centeredTime i

theorem detrend_eq {n : ℕ} (series : Fin n → ℝ) (i : Fin n) :
    detrend series i = series i - (linearSlope series * i.val + linearIntercept series) := by
  unfold detrend linearIntercept centeredTime
  ring

private theorem sum_centeredTime (n : ℕ) : (∑ i : Fin n, centeredTime i) = 0 := by
  have h : (∑ i : Fin n, (i.val : ℝ)) * 2 = (n : ℝ) * ((n : ℝ) - 1) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, Nat.cast_succ]
      nlinarith
  simp only [centeredTime, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  linarith

private theorem centeredTime_square_sum_pos {n : ℕ} (hn : 2 ≤ n) :
    0 < ∑ i : Fin n, centeredTime i ^ 2 := by
  refine Finset.sum_pos' (fun i _ => sq_nonneg (centeredTime i)) ?_
  refine ⟨⟨0, by omega⟩, Finset.mem_univ _, ?_⟩
  have hn' : 1 < (n : ℝ) := by exact_mod_cast (show 1 < n by omega)
  apply sq_pos_of_ne_zero
  simp only [centeredTime, Nat.cast_zero]
  linarith

/-- The fitted line minimizes the detrending objective in Algorithm 1. -/
theorem leastSquares_trend {n : ℕ} (hn : 2 ≤ n) (s : Fin n → ℝ) (a b : ℝ) :
    (∑ i, (detrend s i) ^ 2) ≤ ∑ i, (s i - (a * i.val + b)) ^ 2 := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  have hmean : (∑ _i : Fin n, mean s) = ∑ i, s i := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mean]
    field_simp
  have hr₀ : (∑ i, detrend s i) = 0 := by
    simp only [detrend, Finset.sum_sub_distrib, hmean, ← Finset.mul_sum,
      sum_centeredTime, mul_zero, sub_self]
  have hfit : linearSlope s * (∑ i : Fin n, centeredTime i ^ 2) = ∑ i, centeredTime i * s i :=
    div_mul_cancel₀ _ (centeredTime_square_sum_pos hn).ne'
  have hr₁ : (∑ i, centeredTime i * detrend s i) = 0 := by
    calc
      _ = (∑ i, centeredTime i * s i) - mean s * (∑ i : Fin n, centeredTime i) -
          linearSlope s * (∑ i : Fin n, centeredTime i ^ 2) := by
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
            exact Finset.sum_congr rfl fun i _ => by unfold detrend; ring
      _ = 0 := by rw [sum_centeredTime, hfit]; ring
  let delta (i : Fin n) := (linearSlope s - a) * centeredTime i +
    (mean s - (a * (((n : ℝ) - 1) / 2) + b))
  have hdelta (i : Fin n) : s i - (a * i.val + b) = detrend s i + delta i := by
    dsimp [delta, detrend, centeredTime]
    ring
  have horth : (∑ i, detrend s i * delta i) = 0 := by
    calc
      _ = (linearSlope s - a) * (∑ i, centeredTime i * detrend s i) +
          (mean s - (a * (((n : ℝ) - 1) / 2) + b)) * (∑ i, detrend s i) := by
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
            exact Finset.sum_congr rfl fun i _ => by dsimp [delta]; ring
      _ = 0 := by rw [hr₁, hr₀]; ring
  calc
    _ ≤ (∑ i, (detrend s i) ^ 2) + (∑ i, delta i ^ 2) :=
      le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    _ = (∑ i, (detrend s i) ^ 2) + (∑ i, delta i ^ 2) +
        2 * (∑ i, detrend s i * delta i) := by rw [horth]; ring
    _ = _ := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by rw [hdelta]; ring

def hann (n i : ℕ) : ℝ := (1 - Real.cos (2 * Real.pi * i / ((n : ℝ) - 1))) / 2

def spectralMagnitude {n : ℕ} (series : Fin n → ℝ) (k : ℕ) : ℝ :=
  let phase := fun i : Fin n => 2 * Real.pi * k * i.val / n
  let windowed := fun i : Fin n => detrend series i * hann n i.val
  Real.sqrt ((∑ i, windowed i * Real.cos (phase i)) ^ 2 +
    (∑ i, windowed i * Real.sin (phase i)) ^ 2)

/-- RFFT bins 1 through `n / 2` inclusive, with the smaller bin winning a tie. -/
def dominantNonDCBin {n : ℕ} (series : Fin n → ℝ) : Option ℕ :=
  ((List.range (n / 2)).argmax (fun k => spectralMagnitude series (k + 1))).map (· + 1)

theorem dominantNonDCBin_spec {n k : ℕ} (series : Fin n → ℝ)
    (h : dominantNonDCBin series = some k) :
    1 ≤ k ∧ k ≤ n / 2 ∧
      ∀ j, 1 ≤ j → j ≤ n / 2 → spectralMagnitude series j ≤ spectralMagnitude series k := by
  unfold dominantNonDCBin at h
  cases he : (List.range (n / 2)).argmax (fun k => spectralMagnitude series (k + 1)) with
  | none => simp [he] at h
  | some i =>
    have hk : i + 1 = k := by simpa [he] using h
    subst k
    obtain ⟨hi, hmax, _⟩ := List.argmax_eq_some_iff.mp he
    rw [List.mem_range] at hi
    refine ⟨by omega, by omega, ?_⟩
    intro j h1 hn
    have hj : j - 1 ∈ List.range (n / 2) := List.mem_range.mpr (by omega)
    simpa only [Nat.sub_add_cancel h1] using hmax _ hj

theorem dominantNonDCBin_exists {n : ℕ} (series : Fin n → ℝ) (hn : 2 ≤ n) :
    ∃ k, dominantNonDCBin series = some k := by
  unfold dominantNonDCBin
  cases he : (List.range (n / 2)).argmax (fun k => spectralMagnitude series (k + 1)) with
  | none =>
    have hz : n / 2 = 0 := by
      simpa using congrArg List.length (List.argmax_eq_none.mp he)
    omega
  | some i => exact ⟨i + 1, rfl⟩

inductive LimitingBehavior
  | fixed | orbit | slider | unknown

def correctedAmplitude {n : ℕ} (series : Fin n → ℝ) (bin : ℕ) : ℝ :=
  4 * spectralMagnitude series bin / n

def directedSlope {n : ℕ} (series : Fin n → ℝ) (normSeries : Bool) : ℝ :=
  if normSeries then -linearSlope series else linearSlope series

/-- Classification branches of Algorithm 1 after the peak selection. -/
def classify {n : ℕ} (series : Fin n → ℝ) (τ fraction : ℝ) (dominantBin : ℕ)
    (normSeries : Bool) : LimitingBehavior :=
  let close := (Finset.univ.filter fun i =>
    if normSeries then series i ≤ τ else 1 - τ ≤ series i).card
  if fraction * n ≤ close then .fixed
  else if τ / 2 ≤ correctedAmplitude series dominantBin ∧ 2 ≤ dominantBin then .orbit
  else if τ / n < directedSlope series normSeries then .slider else .unknown

structure Behavior where
  label : LimitingBehavior
  frequency : ℝ
  amplitude : ℝ
  slope : ℝ

/-- Algorithm 1 on a final window with the reference firing already excluded. -/
def classifyTrajectory {n : ℕ} (series : Fin n → ℝ) (τ fraction : ℝ)
    (normSeries : Bool) : Option Behavior := do
  let k ← dominantNonDCBin series
  return ⟨classify series τ fraction k normSeries, (k : ℝ) / n,
    correctedAmplitude series k, directedSlope series normSeries⟩

section Diagnostics

def euclideanNorm {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (dotProduct x x)

def cosine {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  dotProduct x y / (euclideanNorm x * euclideanNorm y)

/-- Per-token similarity to the final recurrence at the same virtual-layer phase. -/
def phaseCosine {r k t d : ℕ} (states : Fin (r + 1) → Fin k → Fin t → Fin d → ℝ)
    (recurrence : Fin (r + 1)) (layer : Fin k) (token : Fin t) : ℝ :=
  cosine (states recurrence layer token) (states (Fin.last r) layer token)

/-- Appendix C uses a non-affine LayerNorm on the token mean before the affine probe. -/
def linearProbe {t d : ℕ} (states : Fin t → Fin d → ℝ)
    (weight : Fin d → ℝ) (bias ε : ℝ) : ℝ :=
  let pooled := fun j => mean (fun i => states i j)
  let centered := fun j => pooled j - mean pooled
  let variance := mean (fun j => (centered j) ^ 2)
  dotProduct weight (fun j => centered j / Real.sqrt (variance + ε)) + bias

def logitLens {d v : ℕ} (norm : (Fin d → ℝ) → Fin d → ℝ)
    (unembed : Matrix (Fin v) (Fin d) ℝ) (state : Fin d → ℝ) : Fin v → ℝ :=
  unembed.mulVec (norm state)

def tokenLogProb {v : ℕ} (logits : Fin v → ℝ) (target : Fin v) : ℝ :=
  logits target - Real.log (∑ j, Real.exp (logits j))

def optionLogScore {t v : ℕ} (logits : Fin t → Fin v → ℝ) (targets : Fin t → Fin v) : ℝ :=
  ∑ i, tokenLogProb (logits i) (targets i)

def optionAccuracy {samples choices : ℕ} (scores : Fin samples → Fin choices → ℝ)
    (answers : Fin samples → Fin choices) : ℝ :=
  mean fun i => if (List.finRange choices).argmax (scores i) = some (answers i) then 1 else 0

end Diagnostics

section AttentionBound
variable {R : Type*} [NormedRing R]

def bilinear (tr : R → R) (k x : R) : R := x * k * tr x

theorem bilinear_bound (tr : R → R) (k x y : R) (b : ℝ)
    (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b) (htx : ‖tr x‖ = ‖x‖)
    (htd : ‖tr x - tr y‖ = ‖x - y‖) :
    ‖bilinear tr k x - bilinear tr k y‖ ≤ 2 * b * ‖k‖ * ‖x - y‖ := by
  have h₀ : bilinear tr k x - bilinear tr k y =
      (x - y) * k * tr x + y * k * (tr x - tr y) := by
    simp only [bilinear, sub_mul, mul_sub]
    abel
  have h₁ : ‖(x - y) * k * tr x‖ ≤ (‖x - y‖ * ‖k‖) * b := by
    refine (norm_mul_le _ _).trans ?_
    rw [htx]
    exact mul_le_mul (norm_mul_le _ _) hx (norm_nonneg _) (by positivity)
  have h₂ : ‖y * k * (tr x - tr y)‖ ≤ b * ‖k‖ * ‖x - y‖ := by
    refine (norm_mul_le _ _).trans ?_
    rw [htd]
    apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    exact (norm_mul_le _ _).trans (mul_le_mul_of_nonneg_right hy (norm_nonneg _))
  rw [h₀]
  refine (norm_add_le _ _).trans ((add_le_add h₁ h₂).trans ?_)
  nlinarith

variable [NormedSpace ℝ R]

def scaledScores (tr : R → R) (k : R) (d : ℝ) (x : R) : R :=
  (Real.sqrt d)⁻¹ • bilinear tr k x

theorem scaled_scores_bound (tr : R → R) (k x y : R) (d b : ℝ) (hd : 0 < d)
    (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b) (htx : ‖tr x‖ = ‖x‖)
    (htd : ‖tr x - tr y‖ = ‖x - y‖) :
    ‖scaledScores tr k d x - scaledScores tr k d y‖ ≤
      (2 * b * ‖k‖ / Real.sqrt d) * ‖x - y‖ := by
  have hi : 0 ≤ (Real.sqrt d)⁻¹ := (inv_pos.mpr (Real.sqrt_pos.mpr hd)).le
  unfold scaledScores
  rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg hi]
  calc
    _ ≤ (Real.sqrt d)⁻¹ * (2 * b * ‖k‖ * ‖x - y‖) :=
      mul_le_mul_of_nonneg_left (bilinear_bound tr k x y b hx hy htx htd) hi
    _ = _ := by rw [div_eq_mul_inv]; ring

/-- Proposition 3.2 and Eqs. (10)–(12), given the selected softmax Lipschitz bound. -/
theorem attention_bound {S : Type*} [NormedAddCommGroup S]
    (soft : R → S) (L : ℝ) (hL : 0 ≤ L)
    (hs : ∀ u v, ‖soft u - soft v‖ ≤ L * ‖u - v‖)
    (tr : R → R) (k x y : R) (d b : ℝ) (hd : 0 < d)
    (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b) (htx : ‖tr x‖ = ‖x‖)
    (htd : ‖tr x - tr y‖ = ‖x - y‖) :
    ‖soft (scaledScores tr k d x) - soft (scaledScores tr k d y)‖ ≤
      L * (2 * b * ‖k‖ / Real.sqrt d) * ‖x - y‖ := by
  refine (hs _ _).trans ?_
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (scaled_scores_bound tr k x y d b hd hx hy htx htd) hL

end AttentionBound

section FrobeniusBound

open scoped Matrix.Norms.Frobenius

theorem projectedScores_sub {t d k : ℕ} (x y : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK : Matrix (Fin d) (Fin k) ℝ) :
    projectedScores x wQ wK - projectedScores y wQ wK =
      (Real.sqrt k)⁻¹ • ((x - y) * (wQ * wKᵀ) * xᵀ + y * (wQ * wKᵀ) * (x - y)ᵀ) := by
  simp only [projectedScores_sandwich, ← smul_sub]
  congr 1
  simp only [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub]
  abel

/-- Equation (10), instantiated at the two matrices of projected logits. -/
theorem softmax_step_bound {t d k : ℕ} (x y : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK : Matrix (Fin d) (Fin k) ℝ) (L : ℝ≥0)
    (hSoft : LipschitzWith L (rowSoftmax (t := t))) :
    ‖rowSoftmax (projectedScores x wQ wK) - rowSoftmax (projectedScores y wQ wK)‖ ≤
      L * ‖projectedScores x wQ wK - projectedScores y wQ wK‖ := by
  simpa only [dist_eq_norm] using hSoft.dist_le_mul (projectedScores x wQ wK) (projectedScores y wQ wK)

/-- Equation (11) for rectangular states and projection matrices with Frobenius norms. -/
theorem projectedScores_bound {t d k : ℕ} (x y : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK : Matrix (Fin d) (Fin k) ℝ) (b : ℝ) (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b) :
    ‖projectedScores x wQ wK - projectedScores y wQ wK‖ ≤
      (2 * b * ‖wQ * wKᵀ‖ / Real.sqrt k) * ‖x - y‖ := by
  let m := wQ * wKᵀ
  have h₁ : ‖(x - y) * m * xᵀ‖ ≤ (‖x - y‖ * ‖m‖) * b := by
    refine (Matrix.frobenius_norm_mul _ _).trans ?_
    rw [Matrix.frobenius_norm_transpose]
    exact mul_le_mul (Matrix.frobenius_norm_mul _ _) hx (norm_nonneg _) (by positivity)
  have h₂ : ‖y * m * (x - y)ᵀ‖ ≤ b * ‖m‖ * ‖x - y‖ := by
    refine (Matrix.frobenius_norm_mul _ _).trans ?_
    rw [Matrix.frobenius_norm_transpose]
    exact mul_le_mul_of_nonneg_right
      ((Matrix.frobenius_norm_mul _ _).trans (mul_le_mul_of_nonneg_right hy (norm_nonneg _)))
      (norm_nonneg _)
  have hsum : ‖(x - y) * m * xᵀ + y * m * (x - y)ᵀ‖ ≤ 2 * b * ‖m‖ * ‖x - y‖ := by
    refine (norm_add_le _ _).trans ((add_le_add h₁ h₂).trans ?_)
    ring_nf
    exact le_rfl
  have hi : 0 ≤ (Real.sqrt k)⁻¹ := by positivity
  rw [projectedScores_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg hi]
  calc
    _ ≤ (Real.sqrt k)⁻¹ * (2 * b * ‖m‖ * ‖x - y‖) := mul_le_mul_of_nonneg_left hsum hi
    _ = _ := by unfold m; rw [div_eq_mul_inv]; ring

/-- Equation (12) and Proposition 3.2 at the projections used by equation (1). -/
theorem projectedAttention_bound {t d k : ℕ} (x y : Matrix (Fin t) (Fin d) ℝ)
    (wQ wK : Matrix (Fin d) (Fin k) ℝ) (b : ℝ) (hx : ‖x‖ ≤ b) (hy : ‖y‖ ≤ b)
    (L : ℝ≥0) (hSoft : LipschitzWith L (rowSoftmax (t := t))) :
    ‖rowSoftmax (projectedScores x wQ wK) - rowSoftmax (projectedScores y wQ wK)‖ ≤
      L * (2 * b * ‖wQ * wKᵀ‖ / Real.sqrt k) * ‖x - y‖ := by
  refine (softmax_step_bound x y wQ wK L hSoft).trans ?_
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (projectedScores_bound x y wQ wK b hx hy) L.coe_nonneg

end FrobeniusBound

def dynamics {E X : Type*} [Add E] (linear : E → E) (inject : X → E)
    (residual : E → X → E) (x : E) (e : X) : E :=
  linear x + inject e + residual x e

/-- Equation (4) in column-vector coordinates, including the nonlinear residual. -/
def matrixDynamics {d : ℕ} (a b : Matrix (Fin d) (Fin d) ℝ)
    (residual : (Fin d → ℝ) → (Fin d → ℝ) → Fin d → ℝ)
    (x e : Fin d → ℝ) : Fin d → ℝ :=
  dynamics a.mulVec b.mulVec residual x e

/-- The radius uses complex eigenvalues even for a real state map. -/
def matrixSpectralRadius {d : ℕ} (a : Matrix (Fin d) (Fin d) ℝ) : ℝ≥0∞ :=
  spectralRadius ℂ (a.map Complex.ofReal)

/-- Proposition 3.3's deterministic implication from a uniform edge bound. -/
theorem eventually_stable (radius : ℕ → ℝ) (bound : ℝ) (hbound : bound < 1)
    (h : ∀ᶠ n in atTop, radius n ≤ bound) : ∀ᶠ n in atTop, radius n < 1 :=
  h.mono (fun _ hn => hn.trans_lt hbound)

theorem stable_edge (radius : ℕ → ℝ) (edge : ℝ) (h : Tendsto radius atTop (𝓝 edge))
    (he : edge < 1) : ∀ᶠ n in atTop, radius n < 1 := h.eventually_lt_const he

theorem gaussian_edge_lt_one (d σ radius : ℝ) (hd : 0 < d)
    (hEdge : radius ≤ σ * Real.sqrt d) (hσ : σ < 1 / Real.sqrt d) :
    radius < 1 :=
  hEdge.trans_lt ((lt_div_iff₀ (Real.sqrt_pos.mpr hd)).mp hσ)

/-- Almost-sure eventual linear stability from an almost-sure circular-law radius limit. -/
theorem stable_edge_ae {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (radius : Ω → ℕ → ℝ) (edge : ℝ)
    (h : ∀ᵐ ω ∂μ, Tendsto (radius ω) atTop (𝓝 edge)) (he : edge < 1) :
    ∀ᵐ ω ∂μ, ∀ᶠ n in atTop, radius ω n < 1 :=
  h.mono (fun _ hw => stable_edge _ edge hw he)

theorem residual_can_reverse_stability (x : ℝ) :
    dynamics (fun _ : ℝ => 0) (fun _ : Unit => 0) (fun y _ => 2 * y) x () = 2 * x := by
  simp [dynamics]

end
end Recurrent.MechanisticLoops
