import Papers.Shared.Lean.SelectiveMetrics
import Papers.Shared.Lean.Basic

/-! The two source paths, hidden-state pooling and four-cell selective answering. -/

namespace SABER
open SelectiveQA
open scoped BigOperators
noncomputable section

inductive Side
  | pk
  | ck
  deriving DecidableEq, Repr

abbrev Cell := Bool × Bool

def sourceAnswers {Q C Prompt Answer : Type*} (generate : Prompt → Answer)
    (promptPK : Q → Prompt) (promptCK : Q → C → Prompt) (query : Q) (context : C) : Answer × Answer :=
  (generate (promptPK query), generate (promptCK query context))

def sourceLabels {Answer Gold : Type*} (matchAnswer : Answer → Gold → Bool)
    (candidate : Answer × Answer) (gold : Gold) : Cell :=
  (matchAnswer candidate.1 gold, matchAnswer candidate.2 gold)

/-- Appendix B.2 with a caller-provided Unicode tokenizer and normalizer. -/
def aliasMatch (normalize : String → List String) (answer : String) (aliases : List String) : Prop :=
  ∃ aliasText ∈ aliases, normalize aliasText ≠ [] ∧
    (normalize answer = normalize aliasText ∨
      ∃ (before after : List String), normalize answer = before ++ normalize aliasText ++ after)

def selfPrior {Q Prompt Layer Feature : Type*}
    (hidden : Layer → Prompt → Feature) (priorPrompt : Q → Prompt) (layer : Layer) (query : Q) : Feature :=
  hidden layer (priorPrompt query)

def traceState {Q C Trace Prompt Layer Token : Type*} {d : ℕ}
    (hidden : Layer → Prompt → Token → Recurrent.Vec d)
    (evaluation : Q → C → Trace → Prompt) (layer : Layer) (query : Q) (context : C)
    (trace : Trace) (reasoningSpan : Finset Token) : Recurrent.Vec d :=
  fun i => meanOn reasoningSpan (fun token => hidden layer (evaluation query context trace) token i)

def pooledConditional {traces d : ℕ} (state : Fin traces → Recurrent.Vec d) : Recurrent.Vec d :=
  fun i => HRMerge.mean (fun k => state k i)

def jointFeature {P H : Type*} (prior : P → ℝ) (conditional : H → ℝ) : P ⊕ H → ℝ :=
  Sum.elim prior conditional

def pairedFeatures {P H : Type*} (prior : P → ℝ) (pk ck : H → ℝ) : (P ⊕ H) ⊕ (P ⊕ H) → ℝ :=
  Sum.elim (jointFeature prior pk) (jointFeature prior ck)

def reliabilityBeliefs {Input : Type*} (pkProbe ckProbe : Input → ℝ) (features : Input) : ℝ × ℝ :=
  (pkProbe features, ckProbe features)

def affine {input output : ℕ} (weight : Recurrent.Mat output input) (bias : Recurrent.Vec output)
    (feature : Recurrent.Vec input) : Recurrent.Vec output :=
  Recurrent.mv weight feature + bias

def relu {d : ℕ} (x : Recurrent.Vec d) : Recurrent.Vec d := fun i => max 0 (x i)

def probeLogit {input first second : ℕ}
    (w1 : Recurrent.Mat first input) (b1 : Recurrent.Vec first)
    (w2 : Recurrent.Mat second first) (b2 output : Recurrent.Vec second)
    (outputBias : ℝ) (feature : Recurrent.Vec input) : ℝ :=
  Recurrent.dot output (relu (affine w2 b2 (relu (affine w1 b1 feature)))) + outputBias

def independentProbeLoss {I : Type*} (items : Finset I) (label : I → Cell) (logits : I → ℝ × ℝ) :
    ℝ × ℝ :=
  (meanOn items (fun i => binaryLogitLoss (logits i).1 (label i).1),
    meanOn items (fun i => binaryLogitLoss (logits i).2 (label i).2))

def predictedCell (threshold pk ck : ℝ) : Cell := (decide (threshold ≤ pk), decide (threshold ≤ ck))

def strongerSide (tie : Side) (pk ck : ℝ) : Side :=
  if ck < pk then .pk else if pk < ck then .ck else tie

/-- Only the cell with two sub-threshold beliefs is eligible for abstention. -/
def route (allowAbstention : Bool) (tie : Side) (threshold pk ck : ℝ) : Option Side :=
  if allowAbstention then
    if threshold ≤ max pk ck then some (strongerSide tie pk ck) else none
  else some (strongerSide tie pk ck)

theorem route_accepts_iff (tie : Side) (threshold pk ck : ℝ) :
    (route true tie threshold pk ck).isSome = true ↔ threshold ≤ max pk ck := by
  by_cases h : threshold ≤ max pk ck <;> simp [route, h]

theorem route_coverage_monotone (tie : Side) {low high pk ck : ℝ} (h : low ≤ high) :
    (route true tie high pk ck).isSome = true → (route true tie low pk ck).isSome = true := by
  rw [route_accepts_iff, route_accepts_iff]
  exact fun hc => h.trans hc

theorem route_context_only (abstain : Bool) (tie : Side) {threshold pk ck : ℝ}
    (hp : pk < threshold) (hc : threshold ≤ ck) : route abstain tie threshold pk ck = some .ck := by
  have hlt : pk < ck := hp.trans_le hc
  have hmax : threshold ≤ max pk ck := hc.trans (le_max_right _ _)
  cases abstain <;> simp [route, hmax, strongerSide, hlt, not_lt_of_gt hlt]

def routedAnswer {Answer : Type*} (candidate : Answer × Answer) (decision : Option Side) : Option Answer :=
  decision.map (fun side => match side with | .pk => candidate.1 | .ck => candidate.2)

def thresholdGrid : List ℝ := (List.range 19).map (fun i => ((i : ℝ) + 1) / 20)
def reportedThreshold : ℝ := 1/2
def reportedTraces : ℕ := 3

def cellItems {I : Type*} (items : Finset I) (labels : I → Cell) (cell : Cell) : Finset I :=
  items.filter (fun i => labels i = cell)

def cellFrequency {I : Type*} (items : Finset I) (labels : I → Cell) (cell : Cell) : ℝ :=
  fraction (cellItems items labels cell).card items.card

def accuracy {I : Type*} (items : Finset I) (correct : I → Bool) : ℝ := share items correct

def contextFaithfulness {I : Type*} (items : Finset I) (labels : I → Cell) (correct : I → Bool) : ℝ :=
  accuracy (cellItems items labels (false, true)) correct

def knowledgeFaithfulness {I : Type*} (items : Finset I) (labels : I → Cell) (correct : I → Bool) : ℝ :=
  accuracy (cellItems items labels (true, false)) correct

def macroFaithfulness (context knowledge : ℝ) : ℝ := (context + knowledge) / 2

def utility : Outcome → ℝ := totalUtility 1 1 0

def selectiveScore {I : Type*} (items : Finset I) (result : I → Outcome) : ℝ :=
  meanOn items (fun i => utility (result i))

theorem selectiveScore_eq_count {I : Type*} (items : Finset I) (result : I → Outcome) :
    selectiveScore items result =
      ((outcomeCount items result .correct : ℝ) - outcomeCount items result .wrong) / items.card := by
  have hu (i : I) : utility (result i) =
      indicator (decide (result i = .correct)) - indicator (decide (result i = .wrong)) := by
    cases result i <;> simp [utility, totalUtility, indicator]
  simp only [selectiveScore, ScalingPastMemorization.meanOn, hu, outcomeCount, count_eq_sum,
    Finset.sum_sub_distrib]

def selectiveCoverage {I : Type*} (items : Finset I) (result : I → Outcome) : ℝ :=
  coverage items.card (outcomeCount items result .correct) (outcomeCount items result .wrong)

def riskOnAnswered {I : Type*} (items : Finset I) (result : I → Outcome) : ℝ :=
  risk (outcomeCount items result .correct) (outcomeCount items result .wrong)

def abstentionF1 {I : Type*} [DecidableEq I] (abstained gold : Finset I) : ℝ :=
  (2 * ((abstained ∩ gold).card : ℝ)) / (abstained.card + gold.card : ℕ)

def goldAbstentions {I : Type*} (items : Finset I) (truth : I → Cell) : Finset I :=
  cellItems items truth (false, false)

def sourceOracleAccuracy {I : Type*} (items : Finset I) (truth : I → Cell) : ℝ :=
  share items (fun i => (truth i).1 || (truth i).2)

/-- Appendix E.4 keeps the accuracy paired with the method selected by MFS. -/
def bestBaselineByMFS {Method : Type*} (methods : List Method)
    (metrics : Method → ℝ × ℝ) : Option (Method × (ℝ × ℝ)) :=
  (methods.argmax fun method => (metrics method).2).map fun method => (method, metrics method)

def percentagePointChange (current reference : ℝ × ℝ) : ℝ × ℝ :=
  (100 * (current.1 - reference.1), 100 * (current.2 - reference.2))

end
end SABER
