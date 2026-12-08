import Papers.GRAM.Lean.Training
import Papers.HRMerge.Lean.Diagnostics
import Papers.SelectiveLatentThinking.Lean.SelectiveTheory

/-! Response-only SFT, fixed update budgets and the measured generation metrics. -/

namespace LongCoTSFT
open scoped BigOperators
noncomputable section

/-- Equation (1). The scored set contains response positions. -/
def responseNLL {tokens : ℕ} (scored : Finset (Fin tokens)) (probability : Fin tokens → ℝ) : ℝ :=
  -(∑ i ∈ scored, Real.log (probability i))

def responseCrossEntropy {V : Type*} [Fintype V] {tokens : ℕ}
    (scored : Finset (Fin tokens)) (logits : Fin tokens → V → ℝ) (target : Fin tokens → V) : ℝ :=
  ∑ i ∈ scored, Gram.crossEntropy (logits i) (target i)

theorem responseCrossEntropy_eq_nll {V : Type*} [Fintype V] {tokens : ℕ}
    (scored : Finset (Fin tokens)) (logits : Fin tokens → V → ℝ) (target : Fin tokens → V) :
    responseCrossEntropy scored logits target =
      responseNLL scored (fun i => Gram.softmax (logits i) (target i)) := by
  simp [responseCrossEntropy, responseNLL, Gram.crossEntropy_eq_neg_log, Finset.sum_neg_distrib]

def meanResponseLoss {V : Type*} [Fintype V] {tokens : ℕ}
    (scored : Finset (Fin tokens)) (logits : Fin tokens → V → ℝ) (target : Fin tokens → V) : ℝ :=
  Gram.seqCrossEntropy logits target scored

def updateBudget (epochs uniqueSamples : ℕ) : ℕ := epochs * uniqueSamples

def epochGrid : List ℕ := (List.range 9).map (fun i => 2 ^ i)
def sampleGrid : List ℕ := (List.range 9).map (fun i => 200 * 2 ^ i)
def maxBudget : ℕ := 51200
def trainingGrid : List (ℕ × ℕ) :=
  (epochGrid.product sampleGrid).filter (fun pair => updateBudget pair.1 pair.2 ≤ maxBudget)

set_option maxRecDepth 4096 in
theorem trainingGrid_count : trainingGrid.length = 45 := by decide

theorem equalBudget_examples :
    updateBudget 1 51200 = maxBudget ∧ updateBudget 16 3200 = maxBudget ∧
      updateBudget 128 400 = maxBudget ∧ updateBudget 256 200 = maxBudget := by decide

theorem nestedTrainingSplits {A : Type*} {small large : ℕ}
    (data : List A) (h : small ≤ large) : (data.take small).IsPrefix (data.take large) := by
  have ht : (data.take large).take small = data.take small := by
    rw [List.take_take, Nat.min_eq_left h]
  exact ⟨(data.take large).drop small, by rw [← ht, List.take_append_drop]⟩

def boolCount {n : ℕ} (test : Fin n → Bool) : ℕ :=
  (Finset.univ.filter (fun i => test i)).card

def rate (count total : ℕ) : ℝ := (count : ℝ) / total

theorem boolCount_le_size {n : ℕ} (test : Fin n → Bool) : boolCount test ≤ n := by
  simpa only [boolCount, Finset.card_univ, Fintype.card_fin] using
    Finset.card_le_card (Finset.filter_subset (fun i : Fin n => test i) Finset.univ)

def accuracyAt {questions attempts : ℕ} (success : Fin questions → Fin attempts → Bool) : ℝ :=
  HRMerge.mean (fun q => rate (boolCount (success q)) attempts)

def passAt {questions attempts : ℕ} (success : Fin questions → Fin attempts → Bool) : ℝ :=
  HRMerge.mean (fun q => if 0 < boolCount (success q) then 1 else 0)

theorem accuracyAt_le_passAt {questions attempts : ℕ}
    (success : Fin questions → Fin attempts → Bool) : accuracyAt success ≤ passAt success := by
  change (∑ q, rate (boolCount (success q)) attempts) / (questions : ℝ) ≤
    (∑ q, if 0 < boolCount (success q) then (1 : ℝ) else 0) / (questions : ℝ)
  apply div_le_div_of_nonneg_right (Finset.sum_le_sum fun q _ => ?_) (by positivity)
  by_cases h : 0 < boolCount (success q)
  · rw [if_pos h]
    have hn : (0 : ℝ) < attempts := by
      exact_mod_cast h.trans_le (boolCount_le_size (success q))
    exact (div_le_one hn).2 (by exact_mod_cast boolCount_le_size (success q))
  · have hz : boolCount (success q) = 0 := by omega
    simp [rate, hz]

def terminationRate {n : ℕ} (ended : Fin n → Bool) : ℝ := rate (boolCount ended) n

def terminatedAccuracy {n : ℕ} (correct ended : Fin n → Bool) : ℝ :=
  rate (boolCount (fun i => correct i && ended i)) (boolCount ended)

def terminatedWrongCount {n : ℕ} (correct ended : Fin n → Bool) : ℕ :=
  boolCount (fun i => ended i && !correct i)

theorem conditionalRate_factorization {total ended joint : ℕ}
    (h : joint ≤ ended) :
    rate joint total = rate ended total * rate joint ended := by
  by_cases he : ended = 0
  · have hj : joint = 0 := by omega
    simp [rate, he, hj]
  · have he' : (ended : ℝ) ≠ 0 := by exact_mod_cast he
    by_cases hn : total = 0
    · simp [rate, hn]
    · have hn' : (total : ℝ) ≠ 0 := by exact_mod_cast hn
      simp only [rate]
      field_simp

theorem jointAccuracy_eq_termination_mul_conditional {n : ℕ} (correct ended : Fin n → Bool) :
    rate (boolCount (fun i => correct i && ended i)) n =
      terminationRate ended * terminatedAccuracy correct ended := by
  apply conditionalRate_factorization
  apply Finset.card_le_card
  intro i hi
  have hc := (Finset.mem_filter.mp hi).2
  cases hb : ended i <;> simp [hb] at hc ⊢

def scoredTokenAccuracy {tokens : ℕ} {V : Type*} [DecidableEq V]
    (scored : Finset (Fin tokens)) (winner target : Fin tokens → V) : ℝ :=
  rate (scored.filter (fun i => winner i = target i)).card scored.card

def firstAccuracyCrossing (epochs : List ℕ) (accuracy : ℕ → ℝ) (threshold : ℝ) : Option ℕ :=
  epochs.find? (fun epoch => decide (threshold ≤ accuracy epoch))

def nextTokenEntropy {vocab : ℕ} (probability : Fin vocab → ℝ) : ℝ :=
  Recurrent.Selective.Theory.crossEntropy probability probability

def validationEntropy {vocab tokens : ℕ} (probability : Fin tokens → Fin vocab → ℝ) : ℝ :=
  HRMerge.mean (fun i => nextTokenEntropy (probability i))

def equalBenchmarkMean {n : ℕ} (scores : Fin n → ℝ) : ℝ := HRMerge.mean scores

def memorizationCondition (tokenAccuracy threshold : ℝ) : Prop := threshold ≤ tokenAccuracy

def scoreChange (initial finalScore : ℝ) : ℝ := finalScore - initial

def warmupSteps (budget : ℕ) : ℕ := budget / 10

def learningRate (peak : ℝ) (budget step : ℕ) : ℝ :=
  NCA.cosineWarmup peak step (warmupSteps budget) budget

def evaluationAttempts (gpqa : Bool) : ℕ := if gpqa then 4 else 16
def generationBudget : ℕ := 30000

def gpqaTable5Total : ℕ := 198 * evaluationAttempts true
theorem gpqaTable5Total_eq : gpqaTable5Total = 792 := by decide

def reportedSampling (olmo : Bool) : ℝ × ℕ × ℝ :=
  (3/5, if olmo then 50 else 20, 19/20)

end
end LongCoTSFT
