import Papers.ScalingPastMemorization.Lean.Scores

/-! Common finite-population metrics for selective question answering. -/

namespace SelectiveQA
open scoped BigOperators
noncomputable section

inductive Outcome
  | correct
  | wrong
  | abstained
  deriving DecidableEq, Repr

abbrev meanOn := @ScalingPastMemorization.meanOn

def indicator (b : Bool) : ℝ := if b then 1 else 0

def count {I : Type*} (selected : Finset I) (test : I → Bool) : ℕ :=
  (selected.filter (fun i => test i)).card

def outcomeCount {I : Type*} (selected : Finset I) (outcome : I → Outcome) (value : Outcome) : ℕ :=
  count selected (fun i => decide (outcome i = value))

def fraction (numerator denominator : ℕ) : ℝ := (numerator : ℝ) / denominator

def share {I : Type*} (selected : Finset I) (test : I → Bool) : ℝ :=
  fraction (count selected test) selected.card

theorem count_eq_sum {I : Type*} (selected : Finset I) (test : I → Bool) :
    (count selected test : ℝ) = ∑ i ∈ selected, indicator (test i) := by
  simp [count, indicator]

theorem share_eq_mean {I : Type*} (selected : Finset I) (test : I → Bool) :
    share selected test = meanOn selected (fun i => indicator (test i)) := by
  rw [share, fraction, count_eq_sum]
  rfl

theorem count_le_card {I : Type*} (selected : Finset I) (test : I → Bool) :
    count selected test ≤ selected.card := Finset.card_le_card (Finset.filter_subset _ _)

theorem share_bounds {I : Type*} (selected : Finset I) (test : I → Bool) :
    0 ≤ share selected test ∧ share selected test ≤ 1 := by
  have hh : (count selected test : ℝ) ≤ selected.card := by exact_mod_cast count_le_card selected test
  by_cases hn : selected.card = 0
  · simp [share, fraction, hn]
  · have hpos : (0 : ℝ) < selected.card := by exact_mod_cast Nat.pos_of_ne_zero hn
    exact ⟨div_nonneg (by positivity) hpos.le, (div_le_one hpos).2 hh⟩

theorem share_complement {I : Type*} (selected : Finset I) (h : selected.Nonempty)
    (test : I → Bool) : share selected test + share selected (fun i => !test i) = 1 := by
  have hn : (selected.card : ℝ) ≠ 0 := by exact_mod_cast h.card_pos.ne'
  simp only [share_eq_mean, ScalingPastMemorization.meanOn, ← add_div, ← Finset.sum_add_distrib]
  have hsum : (∑ i ∈ selected, (indicator (test i) + indicator (!test i))) = selected.card := by
    calc
      _ = ∑ _i ∈ selected, (1 : ℝ) := Finset.sum_congr rfl fun i _ => by
        cases h' : test i <;> norm_num [indicator, h']
      _ = _ := by simp
  rw [hsum, div_self hn]

theorem outcome_count_partition {I : Type*} (selected : Finset I) (outcome : I → Outcome) :
    outcomeCount selected outcome .correct + outcomeCount selected outcome .wrong +
      outcomeCount selected outcome .abstained = selected.card := by
  have h : (outcomeCount selected outcome .correct : ℝ) + outcomeCount selected outcome .wrong +
      outcomeCount selected outcome .abstained = selected.card := by
    simp only [outcomeCount, count_eq_sum, ← Finset.sum_add_distrib]
    calc
      _ = ∑ _i ∈ selected, (1 : ℝ) := Finset.sum_congr rfl fun i _ => by
        cases outcome i <;> simp [indicator]
      _ = _ := by simp
  exact_mod_cast h

def rankByConfidence {I : Type*} (score : I → ℝ) (tieOrder : List I) : List I :=
  tieOrder.mergeSort (fun a b => decide (score b ≤ score a))

def standardize {I : Type*} (center scale feature : I → ℝ) : I → ℝ :=
  fun i => (feature i - center i) / (if scale i = 0 then 1 else scale i)

def binaryLogitLoss (logit : ℝ) (correct : Bool) : ℝ :=
  Real.log (1 + Real.exp logit) - indicator correct * logit

def acceptedCount (correct wrong : ℕ) : ℕ := correct + wrong

def coverage (total correct wrong : ℕ) : ℝ := fraction (acceptedCount correct wrong) total

def risk (correct wrong : ℕ) : ℝ := fraction wrong (acceptedCount correct wrong)

def answered {I : Type*} (selected : Finset I) (outcome : I → Outcome) : Finset I :=
  selected.filter (fun i => outcome i ≠ .abstained)

def totalUtility (rewardCorrect penaltyWrong rewardAbstain : ℝ) : Outcome → ℝ
  | .correct => rewardCorrect
  | .wrong => -penaltyWrong
  | .abstained => rewardAbstain

end
end SelectiveQA
