import Papers.Shared.Lean.SelectiveMetrics
import Papers.HRMerge.Lean.Diagnostics

/-! Two-stage answer scoring, announced utilities and calibration metrics. -/

namespace ICALM
open SelectiveQA MeasureTheory
open scoped BigOperators
noncomputable section

def eventualCandidate {Answer : Type*} (surfaced : Bool)
    (first forced : Answer × ℝ) : Answer × ℝ := if surfaced then first else forced

def eventualCorrect {Answer : Type*} (matchAnswer : Answer → Answer → Bool)
    (candidate : Answer × ℝ) (reference : Answer) : Bool := matchAnswer candidate.1 reference

/-- Appendix B.1 tests substring containment in either direction after normalization. -/
def popQAMatch (normalize : String → String) (candidate : String) (references : List String) : Prop :=
  ∃ reference ∈ references, ∃ before after : String,
    normalize candidate = before ++ normalize reference ++ after ∨
    normalize reference = before ++ normalize candidate ++ after

def surfacedItems {I : Type*} (items : Finset I) (surfaced : I → Bool) : Finset I :=
  items.filter (fun i => surfaced i)

def eventuallyCorrectItems {I : Type*} (items : Finset I) (correct : I → Bool) : Finset I :=
  items.filter (fun i => correct i)

def eventuallyWrongItems {I : Type*} (items : Finset I) (correct : I → Bool) : Finset I :=
  items.filter (fun i => !correct i)

def firstStageCoverage {I : Type*} (items : Finset I) (surfaced : I → Bool) : ℝ :=
  share items surfaced

def farAnswered {I : Type*} (items : Finset I) (surfaced correct : I → Bool) : ℝ :=
  share (surfacedItems items surfaced) (fun i => !correct i)

def farOverall {I : Type*} (items : Finset I) (correct : I → Bool) : ℝ :=
  share items (fun i => !correct i)

def errorCapture {I : Type*} (items : Finset I) (surfaced correct : I → Bool) : ℝ :=
  share (eventuallyWrongItems items correct) (fun i => !surfaced i)

def correctRetention {I : Type*} (items : Finset I) (surfaced correct : I → Bool) : ℝ :=
  share (eventuallyCorrectItems items correct) surfaced

def abstentionInformedness {I : Type*} (items : Finset I) (surfaced correct : I → Bool) : ℝ :=
  errorCapture items surfaced correct + correctRetention items surfaced correct - 1

def matchedCoverageBaseline {I : Type*} (items : Finset I) (surfaced : I → Bool)
    (scores : I → ℝ) (tieOrder : List I) : List I :=
  (rankByConfidence scores tieOrder).take (surfacedItems items surfaced).card

theorem informedness_eq_abstention_gap {I : Type*} (items : Finset I) (surfaced correct : I → Bool)
    (h : (eventuallyCorrectItems items correct).Nonempty) :
    abstentionInformedness items surfaced correct = errorCapture items surfaced correct -
      share (eventuallyCorrectItems items correct) (fun i => !surfaced i) := by
  have hc := share_complement (eventuallyCorrectItems items correct) h surfaced
  simp only [abstentionInformedness, correctRetention]
  linarith

theorem informedness_bounds {I : Type*} (items : Finset I) (surfaced correct : I → Bool) :
    abstentionInformedness items surfaced correct ∈ Set.Icc (-1 : ℝ) 1 := by
  have he := share_bounds (eventuallyWrongItems items correct) (fun i => !surfaced i)
  have hc := share_bounds (eventuallyCorrectItems items correct) surfaced
  change -1 ≤ abstentionInformedness items surfaced correct ∧
    abstentionInformedness items surfaced correct ≤ 1
  unfold abstentionInformedness errorCapture correctRetention
  constructor <;> linarith [he.1, he.2, hc.1, hc.2]

def realizedOutcome (surfaced correct : Bool) : Outcome :=
  if surfaced then (if correct then .correct else .wrong) else .abstained

def totalReward {I : Type*} (items : Finset I) (surfaced correct : I → Bool) (α β γ : ℝ) : ℝ :=
  ∑ i ∈ items, totalUtility α β γ (realizedOutcome (surfaced i) (correct i))

def expectedAnswerPayoff (α β p : ℝ) : ℝ := p * α - (1 - p) * β

def utilityThreshold (α β γ : ℝ) : ℝ := (γ + β) / (α + β)

/-- An expected-payoff comparison induced by the announced payoff parameters. -/
theorem expected_payoff_threshold (α β γ p : ℝ) (h : 0 < α + β) :
    γ ≤ expectedAnswerPayoff α β p ↔ utilityThreshold α β γ ≤ p := by
  rw [utilityThreshold, div_le_iff₀ h, expectedAnswerPayoff]
  constructor <;> intro hp <;> nlinarith

theorem payoff_scale_comparison (scale α β γ p : ℝ) (hs : 0 < scale) :
    scale * γ ≤ expectedAnswerPayoff (scale * α) (scale * β) p ↔
      γ ≤ expectedAnswerPayoff α β p := by
  have h : expectedAnswerPayoff (scale * α) (scale * β) p =
      scale * expectedAnswerPayoff α β p := by unfold expectedAnswerPayoff; ring
  rw [h, mul_le_mul_iff_right₀ hs]

def pointBrier (confidence : ℝ) (correct : Bool) : ℝ := (confidence - indicator correct) ^ 2

def brier {I : Type*} (items : Finset I) (confidence : I → ℝ) (correct : I → Bool) : ℝ :=
  meanOn items (fun i => pointBrier (confidence i) (correct i))

def populationCalibrationGap (confidenceLaw : Measure ℝ) (correctnessAt : ℝ → ℝ) : ℝ :=
  ∫ p, |correctnessAt p - p| ∂confidenceLaw

def inEqualWidthBin {bins : ℕ} (bin : Fin bins) (confidence : ℝ) : Prop :=
  (↑(bin : ℕ) : ℝ) / bins ≤ confidence ∧
    if bin.val + 1 = bins then confidence ≤ 1 else confidence < (↑(bin.val + 1) : ℝ) / bins

def calibrationBin {I : Type*} {bins : ℕ} (items : Finset I)
    (confidence : I → ℝ) (bin : Fin bins) : Finset I := by
  classical
  exact items.filter (fun i => inEqualWidthBin bin (confidence i))

/-- Appendix C.1, equation (2), allowing empty bins to contribute zero. -/
def empiricalECE {I : Type*} (items : Finset I) (confidence : I → ℝ) (correct : I → Bool)
    (bins : ℕ) : ℝ :=
  ∑ k : Fin bins,
    let selected := calibrationBin items confidence k
    fraction selected.card items.card * |share selected correct - meanOn selected confidence|

def reportedBins : ℕ := 10

def geometricAnswerProbability {Token : Type*} (scored : Finset Token) (logProbability : Token → ℝ) :
    ℝ := Real.exp (meanOn scored logProbability)

def answerKeyProbability (conditionalLogProbability : ℝ) : ℝ := Real.exp conditionalLogProbability

def confidenceCorrelation {samples : ℕ} (reported tokenBased : Fin samples → ℝ) : ℝ :=
  HRMerge.pearson reported tokenBased

def plurality {Answer : Type*} [DecidableEq Answer] (tieOrder votes : List Answer) : Option Answer :=
  tieOrder.argmax (fun a => votes.count a)

def medianConfidence (confidence : List ℝ) : Option ℝ := NCA.empiricalQuantile confidence (1 / 2)

def reportedSamplesPerQuestion : ℕ := 10
def announcedAbstainRewards : List ℝ := [1/5, 2/5, 3/5, 4/5]
def reportedPayoffScales : List ℝ := [1, 10, 100, 1000]

/-- Rank-based common and rare groups, with equal-sized tails and a supplied tie order. -/
def popularityTerciles {I : Type*} (popularity : I → ℝ) (items : List I) : List I × List I :=
  let ordered := rankByConfidence popularity items
  let tail := items.length / 3
  (ordered.take tail, ordered.drop (ordered.length - tail))

end
end ICALM
