import Papers.Shared.Lean.SelectiveMetrics
import Papers.Shared.Lean.Basic
import Mathlib.Data.Matrix.Mul

/-! MARVEL's training targets, token-level LoRA routing and abstention metrics. -/

namespace MARVEL
open SelectiveQA Matrix
open scoped BigOperators
noncomputable section

def taskDataset {Q A : Type*} (queries : List (Q × A)) : List (Q × A) := queries

def abstentionDataset {Q R : Type*} (queries : List Q) (reason : R) : List (Q × R) :=
  queries.map (fun q => (q, reason))

/-- The correctness label comes from the frozen task expert on the validation split. -/
def routerDataset {Q A R : Type*} (items : List (Q × A × Bool)) (reason : R) : List (Q × (A ⊕ R)) :=
  items.map fun (query, target, correct) => (query, if correct then .inl target else .inr reason)

def combinedBank {T A E : Type*} (task : T → E) (abstention : A → E) : T ⊕ A → E :=
  Sum.elim task abstention

def loraExpert {d hidden rank : ℕ} (base : Matrix (Fin d) (Fin hidden) ℝ)
    (b : Matrix (Fin d) (Fin rank) ℝ) (a : Matrix (Fin rank) (Fin hidden) ℝ) :
    Matrix (Fin d) (Fin hidden) ℝ :=
  base + b * a

def loraForward {d hidden rank : ℕ} (base : Matrix (Fin d) (Fin hidden) ℝ)
    (b : Matrix (Fin d) (Fin rank) ℝ) (a : Matrix (Fin rank) (Fin hidden) ℝ)
    (x : Recurrent.Vec hidden) : Recurrent.Vec d :=
  base *ᵥ x + b *ᵥ (a *ᵥ x)

theorem loraForward_eq {d hidden rank : ℕ} (base : Matrix (Fin d) (Fin hidden) ℝ)
    (b : Matrix (Fin d) (Fin rank) ℝ) (a : Matrix (Fin rank) (Fin hidden) ℝ) (x : Recurrent.Vec hidden) :
    loraExpert base b a *ᵥ x = loraForward base b a x := by
  rw [loraExpert, Matrix.add_mulVec, loraForward, Matrix.mulVec_mulVec]

def loraRank : ℕ := 16
def loraAlpha : ℝ := 32
def loraScale (alpha : ℝ) (rank : ℕ) : ℝ := alpha / rank

def topK {n : ℕ} (scores : Recurrent.Vec n) (k : ℕ) : List (Fin n) :=
  (rankByConfidence scores (List.finRange n)).take k

theorem topK_length {n : ℕ} (scores : Recurrent.Vec n) (k : ℕ) :
    (topK scores k).length = min k n := by
  simp [topK, rankByConfidence]

def routerLogits {experts hidden : ℕ} (router : Matrix (Fin experts) (Fin hidden) ℝ)
    (x : Recurrent.Vec hidden) : Recurrent.Vec experts := router *ᵥ x

/-- Apply the full softmax before masking the probability vector to its top k entries. -/
def routerWeights {experts hidden : ℕ} (router : Matrix (Fin experts) (Fin hidden) ℝ)
    (x : Recurrent.Vec hidden) (k : ℕ) : Recurrent.Vec experts :=
  let probabilities := Recurrent.softmax (routerLogits router x)
  fun i => if i ∈ topK probabilities k then probabilities i else 0

def harmonizedForward {E : Type*} [Fintype E] {d hidden : ℕ}
    (base : Matrix (Fin d) (Fin hidden) ℝ) (delta : E → Matrix (Fin d) (Fin hidden) ℝ)
    (α : E → ℝ) (x : Recurrent.Vec hidden) : Recurrent.Vec d :=
  fun o => (base *ᵥ x) o + ∑ i, α i * (delta i *ᵥ x) o

def routedLoRAForward {experts d hidden rank : ℕ}
    (base : Matrix (Fin d) (Fin hidden) ℝ) (router : Matrix (Fin experts) (Fin hidden) ℝ)
    (b : Fin experts → Matrix (Fin d) (Fin rank) ℝ)
    (a : Fin experts → Matrix (Fin rank) (Fin hidden) ℝ)
    (k : ℕ) (x : Recurrent.Vec hidden) : Recurrent.Vec d :=
  harmonizedForward base (fun i => b i * a i) (routerWeights router x k) x

/-- The printed pair-sum, with an explicit interpretation of the implicit j and k indices. -/
def printedForward {E Task Abstain : Type*} [Fintype E] {d hidden : ℕ}
    (base : Matrix (Fin d) (Fin hidden) ℝ) (task : Task → Matrix (Fin d) (Fin hidden) ℝ)
    (abstain : Abstain → Matrix (Fin d) (Fin hidden) ℝ)
    (pair : E → Task × Abstain) (α : E → ℝ) (x : Recurrent.Vec hidden) : Recurrent.Vec d :=
  harmonizedForward base (fun i => task (pair i).1 + abstain (pair i).2) α x

theorem zero_routing_keeps_base {E : Type*} [Fintype E] {d hidden : ℕ}
    (base : Matrix (Fin d) (Fin hidden) ℝ) (delta : E → Matrix (Fin d) (Fin hidden) ℝ)
    (x : Recurrent.Vec hidden) : harmonizedForward base delta (fun _ => 0) x = base *ᵥ x := by
  funext o
  simp [harmonizedForward]

theorem routedLoRAForward_zero_k {experts d hidden rank : ℕ}
    (base : Matrix (Fin d) (Fin hidden) ℝ) (router : Matrix (Fin experts) (Fin hidden) ℝ)
    (b : Fin experts → Matrix (Fin d) (Fin rank) ℝ)
    (a : Fin experts → Matrix (Fin rank) (Fin hidden) ℝ) (x : Recurrent.Vec hidden) :
    routedLoRAForward base router b a 0 x = base *ᵥ x := by
  unfold routedLoRAForward
  have zero : routerWeights router x 0 = fun _ => 0 := by
    funext i
    simp [routerWeights, topK]
  rw [zero, zero_routing_keeps_base]

def meanRoutingWeight {Token Layer E : Type*} (tokens : Finset Token) (layers : Finset Layer)
    (weights : Token → Layer → E → ℝ) (expert : E) : ℝ :=
  meanOn (tokens ×ˢ layers) fun pair => weights pair.1 pair.2 expert

def effectiveReliability {I : Type*} (items : Finset I) (result : I → Outcome) : ℝ :=
  meanOn items (fun i => totalUtility 1 1 0 (result i))

def reliableAccuracy {I : Type*} (items : Finset I) (result : I → Outcome) : ℝ :=
  let correct := outcomeCount items result .correct
  fraction correct (acceptedCount correct (outcomeCount items result .wrong))

/-- Correct answers and appropriate abstentions, as in the metric cited in Section 3. -/
def abstentionAccuracy {I : Type*} (items : Finset I) (result : I → Outcome)
    (shouldAbstain : I → Bool) : ℝ :=
  share items (fun i => decide (result i = .correct ∨ result i = .abstained ∧ shouldAbstain i))

def abstentionRate {I : Type*} (items : Finset I) (result : I → Outcome) : ℝ :=
  share items (fun i => decide (result i = .abstained))

def overAbstentionRate {I : Type*} (contrast : Finset I) (result : I → Outcome) : ℝ :=
  abstentionRate contrast result

def meanCategoryAbstention {Category I : Type*} (categories : Finset Category)
    (items : Category → Finset I) (result : I → Outcome) : ℝ :=
  meanOn categories (fun c => abstentionRate (items c) result)

def effectiveBatch (perDevice accumulation devices : ℕ) : ℕ := perDevice * accumulation * devices

/-- The data-merging baselines in §3 concatenate the records selected for their scope. -/
def mergeTrainingData {Example : Type*} (refusalBanks : List (List Example))
    (task routing : List Example) : List Example :=
  refusalBanks.flatten ++ task ++ routing

def fixedWeightMerge {Expert : Type*} [Fintype Expert] {d h : ℕ}
    (weights : Expert → ℝ) (updates : Expert → Matrix (Fin d) (Fin h) ℝ) :
    Matrix (Fin d) (Fin h) ℝ :=
  ∑ e, weights e • updates e

/-- The regularized calibration fit described in §3, with predictions supplied per expert. -/
def calibrationRidgeObjective {examples experts : ℕ} (prediction : Recurrent.Mat examples experts)
    (target : Recurrent.Vec examples) (weight : Recurrent.Vec experts) (penalty : ℝ) : ℝ :=
  (∑ i, (Recurrent.mv prediction weight i - target i) ^ 2) + penalty * (∑ e, (weight e) ^ 2)

/-- One causal language-model target from the SFT implementation described in Appendix A.3. -/
def tokenNll {vocabulary : ℕ} (logits : Recurrent.Vec vocabulary) (target : Fin vocabulary) : ℝ :=
  Real.log (∑ token, Real.exp (logits token)) - logits target

theorem tokenNll_eq_neg_log_softmax {vocabulary : ℕ}
    (logits : Recurrent.Vec vocabulary) (target : Fin vocabulary) :
    tokenNll logits target = -Real.log (Recurrent.softmax logits target) := by
  letI : Nonempty (Fin vocabulary) := ⟨target⟩
  have hs : 0 < ∑ token, Real.exp (logits token) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  unfold tokenNll Recurrent.softmax
  rw [Real.log_div (Real.exp_ne_zero _) hs.ne', Real.log_exp]
  ring

def causalTokenNll {steps vocabulary : ℕ} (observed : Finset (Fin steps))
    (logits : Fin steps → Recurrent.Vec vocabulary) (nextToken : Fin steps → Fin vocabulary) : ℝ :=
  meanOn observed (fun position => tokenNll (logits position) (nextToken position))

def shiftedTokenNll {steps vocabulary : ℕ} (logits : Fin (steps + 1) → Recurrent.Vec vocabulary)
    (tokens : Fin (steps + 1) → Fin vocabulary) (isObserved : Fin (steps + 1) → Bool) : ℝ :=
  causalTokenNll (Finset.univ.filter fun position => isObserved position.succ = true)
    (fun position => logits position.castSucc) (fun position => tokens position.succ)

def expertSampleCounts : ℕ × ℕ := (200, 800)
def routingSampleCount : ℕ := 50
def expertSchedule : ℕ × ℕ := (60, 10)
def expertMaximumTokens : ℕ := 2048
def expertBatch : ℕ × ℕ := (2, 4)
def routerBatch : ℕ × ℕ := (1, 4)
def routerEpochs : ℕ := 1
def routerLearningRate : ℝ := 1 / 100000

end
end MARVEL
