import Papers.EpistemicDistillation.Lean.Distillation
import Papers.Shared.Lean.SelectiveMetrics

/-! EvidentialRAG, equations (1)–(28). Finite aligned claims and reported metrics. -/

namespace EvidentialRAG
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

def frame {Claim : Type*} (aligned : Finset Claim) : Finset Claim := aligned

def concentration {m : ℕ} (evidence : Vec m) : Vec m := fun j => evidence j + 1
def strength {m : ℕ} (evidence : Vec m) : ℝ := ∑ j, concentration evidence j
def predictive {m : ℕ} (evidence : Vec m) : Vec m := fun j => concentration evidence j / strength evidence

structure Mass (m : ℕ) where
  singleton : Vec m
  ignorance : ℝ

def massTotal {m : ℕ} (x : Mass m) : ℝ := (∑ j, x.singleton j) + x.ignorance

def evidenceMass {m : ℕ} (evidence : Vec m) : Mass m :=
  ⟨fun j => evidence j / strength evidence, (m : ℝ) / strength evidence⟩

theorem evidence_normalized {m : ℕ} (ev : Vec m) (h : strength ev ≠ 0) :
    massTotal (evidenceMass ev) = 1 := by
  unfold massTotal evidenceMass
  simp only
  rw [← Finset.sum_div, ← add_div]
  have hs : (∑ j, ev j) + (m : ℝ) = strength ev := by
    simp [strength, concentration, Finset.sum_add_distrib]
  rw [hs, div_self h]

def conflict {m : ℕ} (a b : Mass m) : ℝ :=
  ∑ r, ∑ s ∈ Finset.univ.erase r, a.singleton r * b.singleton s

def alignedSupport {m : ℕ} (a b : Mass m) (j : Fin m) : ℝ :=
  a.singleton j * b.singleton j + a.singleton j * b.ignorance + a.ignorance * b.singleton j

def jointIgnorance {m : ℕ} (a b : Mass m) : ℝ := a.ignorance * b.ignorance

theorem conflict_decomposition {m : ℕ} (a b : Mass m) :
    conflict a b + (∑ j, a.singleton j * b.singleton j) =
      (∑ j, a.singleton j) * (∑ j, b.singleton j) := by
  unfold conflict
  rw [← Finset.sum_add_distrib, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro r _
  rw [Finset.mul_sum]
  exact Finset.sum_erase_add _ _ (Finset.mem_univ r)

theorem conjunctive_mass_partition {m : ℕ} (a b : Mass m) :
    jointIgnorance a b + conflict a b + (∑ j, alignedSupport a b j) =
      massTotal a * massTotal b := by
  simp only [alignedSupport, jointIgnorance, massTotal, Finset.sum_add_distrib,
    ← Finset.sum_mul, ← Finset.mul_sum]
  have h := conflict_decomposition a b
  linear_combination h

theorem transfer_in_unit_interval {m : ℕ} (a b : Mass m) (transfer : ℝ)
    (ha : massTotal a = 1) (hb : massTotal b = 1)
    (hu : 0 ≤ jointIgnorance a b) (hk : 0 ≤ conflict a b)
    (hn : 0 ≤ ∑ j, alignedSupport a b j) (h0 : 0 ≤ transfer) (h1 : transfer ≤ 1) :
    0 ≤ jointIgnorance a b + transfer * conflict a b ∧
      jointIgnorance a b + transfer * conflict a b ≤ 1 := by
  have hp := conjunctive_mass_partition a b
  rw [ha, hb, one_mul] at hp
  have upper := mul_le_mul_of_nonneg_right h1 hk
  simp only [one_mul] at upper
  exact ⟨add_nonneg hu (mul_nonneg h0 hk), by linarith⟩

def fusePair {m : ℕ} (transfer : ℝ) (a b : Mass m) : Mass m :=
  let u := jointIgnorance a b + transfer * conflict a b
  let n := ∑ j, alignedSupport a b j
  ⟨fun j => if n > 0 then (1 - u) * alignedSupport a b j / n else 0, u⟩

theorem fusePair_normalized {m : ℕ} (transfer : ℝ) (a b : Mass m)
    (h : 0 < ∑ j, alignedSupport a b j) : massTotal (fusePair transfer a b) = 1 := by
  unfold fusePair massTotal
  simp only [h, if_true]
  rw [← Finset.sum_div, ← Finset.mul_sum]
  field_simp [h.ne']
  ring

def combine {m : ℕ} (transfer : ℝ) (initial : Mass m) (rest : List (Mass m)) : Mass m :=
  rest.foldl (fusePair transfer) initial

def globalUncertainty {m : ℕ} (transfer : ℝ) (initial : Mass m) (rest : List (Mass m)) : ℝ :=
  (combine transfer initial rest).ignorance

def averageConflict {k m : ℕ} (mass : Fin k → Mass m) : ℝ :=
  2 / ((k : ℝ) * ((k : ℝ) - 1)) * ∑ r, ∑ s ∈ Finset.univ.filter (fun s => r < s), conflict (mass r) (mass s)

inductive Route
  | direct
  | conflictAware
  | abstention
  deriving DecidableEq, Repr

def route (u low high : ℝ) : Route :=
  if u < low then .direct else if u < high then .conflictAware else .abstention

theorem threshold_routes (low high : ℝ) (h : low ≤ high) :
    route low low high = (if low < high then Route.conflictAware else Route.abstention) ∧
      route high low high = .abstention := by simp [route, not_lt.mpr h]

def exactMatch {I Answer : Type*} [DecidableEq Answer] (items : Finset I)
    (normalizedPrediction normalizedTruth : I → Answer) : ℝ :=
  SelectiveQA.share items fun i => decide (normalizedPrediction i = normalizedTruth i)

def precisionRecall (common prediction reference : ℕ) : ℝ × ℝ :=
  ((common : ℝ) / prediction, (common : ℝ) / reference)

def harmonic (p r : ℝ) : ℝ := 2 * p * r / (p + r)

def rougeL (lcs prediction reference : ℕ) (β : ℝ) : ℝ :=
  let (p, r) := precisionRecall lcs prediction reference
  (1 + β ^ 2) * r * p / (r + β ^ 2 * p)

def cosine {d : ℕ} (x y : Vec d) : ℝ :=
  dot x y / (Real.sqrt (dot x x) * Real.sqrt (dot y y))

def bertPrecision {p r d : ℕ} (prediction : Mat p d) (reference : Mat r d) : ℝ :=
  mean (uniform p) fun i => sSup (Set.range fun j => cosine (prediction i) (reference j))

def bertRecall {p r d : ℕ} (prediction : Mat p d) (reference : Mat r d) : ℝ :=
  bertPrecision reference prediction

def hallucinationRate {I : Type*} (items : Finset I) (hallucinated : I → Bool) : ℝ :=
  SelectiveQA.share items hallucinated

def conflictResolutionRate {I : Type*} (conflicting : Finset I) (resolved : I → Bool) : ℝ :=
  SelectiveQA.share conflicting resolved

def refusalScores {I : Type*} (items : Finset I) (refused warranted : I → Bool) : ℝ × ℝ :=
  precisionRecall (SelectiveQA.count items fun i => refused i && warranted i)
    (SelectiveQA.count items refused) (SelectiveQA.count items warranted)

abbrev expectedCalibrationError := @EpistemicDistillation.calibrationError
def singletonConfidence {m : ℕ} (mass : Mass m) : ℝ := sSup (Set.range mass.singleton)
def relativeCost (latency baseline : ℝ) : ℝ := latency / baseline
def callCount (evaluatorBatches generationCalls : ℕ) : ℕ := evaluatorBatches + generationCalls
def batchedRAGCallCount (chunks : ℕ) : ℕ × ℕ := (chunks + 1, callCount (if chunks = 0 then 0 else 1) 1)
def pairedDifference {n : ℕ} (first second : Vec n) : Vec n := first - second
def bootstrapMeanDifference {n draws : ℕ} (first second : Vec n) (draw : Fin draws → Fin n) : ℝ :=
  mean (uniform draws) (fun i => pairedDifference first second (draw i))
def cohenKappa (observed expected : ℝ) : ℝ := (observed - expected) / (1 - expected)

def agreementCorrelation {n : ℕ} (evidence rating : Vec n) : ℝ :=
  covariance (uniform n) evidence rating /
    Real.sqrt (populationVariance (uniform n) evidence * populationVariance (uniform n) rating)

def reportedPolicy : ℝ × ℝ × ℝ := (3/5, 35/100, 65/100)
def reportedBins : ℕ := 15
def reportedRetrievalCount : ℕ := 5

end
end EvidentialRAG
