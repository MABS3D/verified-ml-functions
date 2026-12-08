import Papers.Shared.Lean.SelectiveMetrics
import Papers.Shared.Lean.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! Behavioral decomposition, accuracy training and confidence-ranked abstention. -/

namespace TAPS
open SelectiveQA
open scoped BigOperators
noncomputable section

def answeredCoverage {I : Type*} (total : ℕ) (accepted : Finset I) : ℝ :=
  fraction accepted.card total

def answeredRisk {I : Type*} (accepted : Finset I) (errors : I → Bool) : ℝ :=
  share accepted errors

def riskCoverageIntegral (curve : ℝ → ℝ) : ℝ := ∫ x in (0 : ℝ)..1, curve x

def errorsBefore {I : Type*} (questions : Finset I) (beforeCorrect : I → Bool) : ℝ :=
  ∑ i ∈ questions, indicator (!beforeCorrect i)

def errorsAfter {I : Type*} (questions : Finset I) (after : I → Outcome) : ℝ :=
  ∑ i ∈ questions, indicator (decide (after i = .wrong))

def transitionCount {I : Type*} (questions : Finset I) (beforeCorrect : I → Bool)
    (after : I → Outcome) (initial : Bool) (finalOutcome : Outcome) : ℝ :=
  ∑ i ∈ questions, indicator (decide (beforeCorrect i = initial ∧ after i = finalOutcome))

/-- Equation (3), counted over a common set of questions. -/
theorem error_transition_decomposition {I : Type*} (questions : Finset I)
    (beforeCorrect : I → Bool) (after : I → Outcome) :
    errorsAfter questions after =
      errorsBefore questions beforeCorrect -
        (transitionCount questions beforeCorrect after false .correct -
          transitionCount questions beforeCorrect after true .wrong) -
        transitionCount questions beforeCorrect after false .abstained := by
  simp only [errorsAfter, errorsBefore, transitionCount, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by
    cases beforeCorrect i <;> cases after i <;> simp [indicator]

def baselineRisk (errors questions : ℝ) : ℝ := errors / questions

def answeringGain (corrected broken c questions : ℝ) : ℝ :=
  (corrected - broken) / (c * questions)

def distinguishingGain (rejectedErrors c questions : ℝ) : ℝ :=
  rejectedErrors / ((1 - c) * questions)

def decomposedRisk (c questions before corrected broken rejectedErrors : ℝ) : ℝ :=
  baselineRisk before questions / c - answeringGain corrected broken c questions -
    (1 - c) / c * distinguishingGain rejectedErrors c questions

/-- Equation (4) requires nonempty accepted and rejected groups. -/
theorem decomposedRisk_eq (c questions before corrected broken rejectedErrors : ℝ)
    (hc : 0 < c) (hc' : c < 1) (hn : 0 < questions) :
    decomposedRisk c questions before corrected broken rejectedErrors =
      (before - (corrected - broken) - rejectedErrors) / (c * questions) := by
  have hnot : 1 - c ≠ 0 := by linarith
  unfold decomposedRisk baselineRisk answeringGain distinguishingGain
  field_simp [hc.ne', hn.ne', hnot]

theorem observed_risk_decomposition {I : Type*} (questions : Finset I)
    (beforeCorrect : I → Bool) (after : I → Outcome) {c : ℝ} (hc : 0 < c) (hc' : c < 1)
    (hn : questions.Nonempty) :
    errorsAfter questions after / (c * questions.card) =
      decomposedRisk c questions.card (errorsBefore questions beforeCorrect)
        (transitionCount questions beforeCorrect after false .correct)
        (transitionCount questions beforeCorrect after true .wrong)
        (transitionCount questions beforeCorrect after false .abstained) := by
  have hn' : 0 < (questions.card : ℝ) := by exact_mod_cast hn.card_pos
  rw [decomposedRisk_eq _ _ _ _ _ _ hc hc' hn', error_transition_decomposition]

def accuracyReward (validCorrect : Bool) : ℝ :=
  if validCorrect then 1 else -1

def postHocAnswer {Answer : Type*} (threshold score : ℝ) (candidate : Answer) : Option Answer :=
  if threshold ≤ score then some candidate else none

theorem postHocAnswer_some {Answer : Type*} (threshold score : ℝ) (candidate : Answer)
    (h : threshold ≤ score) : postHocAnswer threshold score candidate = some candidate := by
  simp [postHocAnswer, h]

def truthRLReward (abstentionReward : ℝ) : Outcome → ℝ :=
  totalUtility 1 1 abstentionReward

def rewardSweep : List ℝ := [-1, -9/10, -3/4, -1/2, 0]
def mainTruthRewards : List ℝ := [-1/2, 0, 1/2]

/-- The UCPO group guard described in Appendix C.2. -/
def ucpoGroupAdvantages {I : Type*} (group : Finset I) (outcome : I → Outcome)
    (advantages : I → ℝ) : I → ℝ :=
  if 0 < outcomeCount group outcome .correct ∧ 0 < outcomeCount group outcome .wrong
    then advantages else fun _ => 0

def vanillaConfidence {I : Type*} (answerTokens : Finset I) (conditionalLogProb : I → ℝ) : ℝ :=
  meanOn answerTokens conditionalLogProb

def labelLogLikelihood {I : Type*} (labelTokens : Finset I) (conditionalLogProb : I → ℝ) : ℝ :=
  ∑ i ∈ labelTokens, conditionalLogProb i

def pTrue (trueLogLikelihood falseLogLikelihood : ℝ) : ℝ :=
  Real.exp trueLogLikelihood / (Real.exp trueLogLikelihood + Real.exp falseLogLikelihood)

theorem pTrue_range (trueLogLikelihood falseLogLikelihood : ℝ) :
    0 < pTrue trueLogLikelihood falseLogLikelihood ∧ pTrue trueLogLikelihood falseLogLikelihood < 1 := by
  have ht := Real.exp_pos trueLogLikelihood
  have hf := Real.exp_pos falseLogLikelihood
  exact ⟨div_pos ht (by positivity), (div_lt_one (by positivity)).2 (by linarith)⟩

def clusterProbability {clusters : ℕ} (size : Fin clusters → ℕ) (valid : ℕ) (c : Fin clusters) : ℝ :=
  fraction (size c) valid

def semanticEntropy {clusters : ℕ} (size : Fin clusters → ℕ) (valid : ℕ) : ℝ :=
  -(∑ c, clusterProbability size valid c * Real.log (clusterProbability size valid c))

def semanticConfidence {clusters : ℕ} (size : Fin clusters → ℕ) (valid : ℕ) : ℝ :=
  -semanticEntropy size valid

def correctnessProbe {d : ℕ} (weights : Recurrent.Vec d) (bias : ℝ) (feature : Recurrent.Vec d) : ℝ :=
  Recurrent.sigmoid (Recurrent.dot weights feature + bias)

def probeLogLoss {I : Type*} {d : ℕ} (items : Finset I) (feature : I → Recurrent.Vec d)
    (correct : I → Bool) (weights : Recurrent.Vec d) (bias : ℝ) : ℝ :=
  meanOn items (fun i => binaryLogitLoss (Recurrent.dot weights (feature i) + bias) (correct i))

def ridgeProbeObjective {I : Type*} {d : ℕ} (items : Finset I) (feature : I → Recurrent.Vec d)
    (correct : I → Bool) (weights : Recurrent.Vec d) (bias penalty : ℝ) : ℝ :=
  probeLogLoss items feature correct weights bias + penalty * (∑ i, weights i ^ 2)

def probeRegularizationGrid : List ℝ := [1/1000, 1/100, 1/10, 1, 10]

def commonValid {I Method : Type*} (questions : Finset I) (methods : Finset Method)
    (valid : Method → I → Bool) : Finset I := by
  classical
  exact questions.filter (fun i => ∀ m ∈ methods, valid m i)

def nativeMetrics (total correct wrong : ℕ) : ℕ × ℝ × ℝ :=
  (acceptedCount correct wrong, coverage total correct wrong, risk correct wrong)

def matchedAnswers {I : Type*} (score : I → ℝ) (tieOrder : List I) (k : ℕ) : List I :=
  (rankByConfidence score tieOrder).take k

theorem matchedAnswers_length {I : Type*} (score : I → ℝ) (tieOrder : List I) {k : ℕ}
    (h : k ≤ tieOrder.length) : (matchedAnswers score tieOrder k).length = k := by
  simp [matchedAnswers, rankByConfidence, Nat.min_eq_left h]

def prefixRisk {I : Type*} (ranked : List I) (errors : I → Bool) (k : ℕ) : ℝ :=
  ((ranked.take k).map (fun i => indicator (errors i))).sum / k

def prefixCoverage (total k : ℕ) : ℝ := fraction k total

def riskAtMatchedCoverage {I : Type*} (score : I → ℝ) (tieOrder : List I) (errors : I → Bool)
    (correct wrong : ℕ) : ℝ :=
  prefixRisk (rankByConfidence score tieOrder) errors (acceptedCount correct wrong)

def empiricalAURC {I : Type*} (ranked : List I) (errors : I → Bool) : ℝ :=
  ((List.range ranked.length).map (fun idx => prefixRisk ranked errors (idx + 1))).sum / ranked.length

def answerAccuracy {I : Type*} (questions : Finset I) (errors : I → Bool) : ℝ :=
  1 - answeredRisk questions errors

def distinguishingAUROC {I : Type*} (positives negatives : Finset I) (score : I → ℝ) : ℝ :=
  (∑ i ∈ positives, ∑ j ∈ negatives, ScalingPastMemorization.aucPair (score i) (score j)) /
    ((positives.card : ℝ) * negatives.card)

def distinguishingAUROCOn {I : Type*} (questions : Finset I) (errors : I → Bool) (score : I → ℝ) : ℝ :=
  distinguishingAUROC (questions.filter fun i => !errors i) (questions.filter fun i => errors i) score

def judgeAgreement {I : Type*} (questions : Finset I) (human judge : I → Outcome) : ℝ :=
  share questions (fun i => decide (human i = judge i))

def judgeFalseAcceptance {I : Type*} (questions : Finset I) (human judge : I → Outcome) : ℕ :=
  count questions (fun i => decide (human i ≠ .correct ∧ judge i = .correct))

def judgeFalseRejection {I : Type*} (questions : Finset I) (human judge : I → Outcome) : ℕ :=
  count questions (fun i => decide (human i = .correct ∧ judge i ≠ .correct))

def judgeWrongAbstentionSwap {I : Type*} (questions : Finset I) (human judge : I → Outcome) : ℕ :=
  count questions (fun i => decide ((human i = .wrong ∧ judge i = .abstained) ∨
    (human i = .abstained ∧ judge i = .wrong)))

def postHocNativeAnswers {I : Type*} (questions : Finset I) (native : I → Outcome)
    (score : I → ℝ) (threshold : ℝ) : Finset I := by
  classical
  exact (answered questions native).filter (fun i => threshold ≤ score i)

theorem postHoc_native_coverage_cap {I : Type*} (questions : Finset I) (native : I → Outcome)
    (score : I → ℝ) (threshold : ℝ) :
    answeredCoverage questions.card (postHocNativeAnswers questions native score threshold) ≤
      answeredCoverage questions.card (answered questions native) := by
  classical
  unfold answeredCoverage fraction
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast Finset.card_le_card (by
    simpa only [postHocNativeAnswers] using Finset.filter_subset
      (fun i => threshold ≤ score i) (answered questions native))

end
end TAPS
