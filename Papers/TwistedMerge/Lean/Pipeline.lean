import Papers.TwistedMerge.Lean.Certification
import Papers.TwistedMerge.Lean.Merging
import Papers.TwistedMerge.Lean.Lifts

/-! Candidate admission and data roles for Algorithms 1 and 2. -/

namespace TwistedMerge
noncomputable section

inductive CandidateKind
  | ordinary
  | synchronized
  | corrected
  | projective
  | branch
  deriving DecidableEq, Repr

structure CandidateReport (Predictor : Type*) where
  predictor : Predictor
  kind : CandidateKind
  status : Status
  pairwisePass : Bool := false
  strictPass : Bool := false
  arithmeticPass : Bool := false
  constructed : Bool := false
  invariantReadoutPass : Bool := false
  representationPass : Bool := false
  noncommutingPass : Bool := false

def admits {M : Type*} (r : CandidateReport M) : Bool :=
  match r.kind with
  | .ordinary => true
  | .synchronized => r.pairwisePass && r.strictPass
  | .corrected => r.status == .trivial && r.strictPass
  | .projective => r.status == .nontrivialOnComplex && r.arithmeticPass &&
      r.constructed && r.strictPass && r.invariantReadoutPass
  | .branch => r.constructed && r.representationPass && r.noncommutingPass && r.invariantReadoutPass

theorem projective_admission_requires_all {M : Type*} (r : CandidateReport M)
    (hk : r.kind = .projective) (h : admits r = true) :
    r.status = .nontrivialOnComplex ∧ r.arithmeticPass = true ∧ r.constructed = true ∧
      r.strictPass = true ∧ r.invariantReadoutPass = true := by
  simp only [admits, hk, Bool.and_eq_true, beq_iff_eq] at h
  tauto

theorem uncertified_projective_rejected {M : Type*} (r : CandidateReport M)
    (hk : r.kind = .projective) (hs : r.status = .uncertified) : admits r = false := by
  simp [admits, hk, hs]

theorem branch_admission_requires_representation {M : Type*} (r : CandidateReport M)
    (hk : r.kind = .branch) (h : admits r = true) :
    r.constructed = true ∧ r.representationPass = true ∧ r.noncommutingPass = true ∧
      r.invariantReadoutPass = true := by
  simp only [admits, hk, Bool.and_eq_true] at h
  tauto

def eligiblePredictors {M : Type*} (reports : List (CandidateReport M)) : List M :=
  (reports.filter admits).map CandidateReport.predictor

structure PipelineSpec (Data Checkpoint Complex Fit Predictor Evaluation : Type*) where
  freeze : Data → Complex
  fit : List Checkpoint → Complex → Data → Fit
  ordinary : List Checkpoint → Data → List Predictor
  certify : List Checkpoint → Complex → Fit → Data → List (CandidateReport Predictor)
  validationRisk : Data → Predictor → ℝ
  evaluateTest : Data → Predictor → Evaluation

structure PipelineResult (Complex Predictor Evaluation : Type*) where
  complex : Complex
  selected : Option Predictor
  diagnostics : List (CandidateReport Predictor)
  test : Option Evaluation

def pipeline {Data Checkpoint Complex Fit Predictor Evaluation : Type*}
    (spec : PipelineSpec Data Checkpoint Complex Fit Predictor Evaluation) (roles : DataRoles Data)
    (checkpoints : List Checkpoint) : PipelineResult Complex Predictor Evaluation :=
  let fixed := spec.freeze roles.complexConstruction
  let fitted := spec.fit checkpoints fixed roles.alignment
  let reports := spec.certify checkpoints fixed fitted roles.certification
  let candidates := spec.ordinary checkpoints roles.selection ++ eligiblePredictors reports
  let selected := selectCandidate candidates (spec.validationRisk roles.selection)
  ⟨fixed, selected, reports, roles.test.bind fun test => selected.map (spec.evaluateTest test)⟩

theorem pipeline_selection_test_independent {Data Checkpoint Complex Fit Predictor Evaluation : Type*}
    (spec : PipelineSpec Data Checkpoint Complex Fit Predictor Evaluation) (roles : DataRoles Data)
    (checkpoints : List Checkpoint) (test : Option Data) :
    (pipeline spec {roles with test := test} checkpoints).selected =
      (pipeline spec roles checkpoints).selected := rfl

theorem pipeline_selection_minimal {Data Checkpoint Complex Fit Predictor Evaluation : Type*}
    [DecidableEq Predictor] (spec : PipelineSpec Data Checkpoint Complex Fit Predictor Evaluation)
    (roles : DataRoles Data) (checkpoints : List Checkpoint) {m : Predictor}
    (h : (pipeline spec roles checkpoints).selected = some m) :
    let reports := (pipeline spec roles checkpoints).diagnostics
    let candidates := spec.ordinary checkpoints roles.selection ++ eligiblePredictors reports
    m ∈ candidates ∧ ∀ x ∈ candidates, spec.validationRisk roles.selection m ≤
      spec.validationRisk roles.selection x :=
  selected_risk_min _ _ h

end
end TwistedMerge
