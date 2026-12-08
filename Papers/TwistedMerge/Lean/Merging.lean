import Papers.TwistedMerge.Lean.Descent
import Papers.HRMerge.Lean.Diagnostics
import Papers.Shared.Lean.Basic
import Papers.Shared.Lean.SelectiveMetrics

/-! Synchronization, fixed-chart model candidates and invariant readout. -/

namespace TwistedMerge
open scoped BigOperators
noncomputable section

def gaugeChangedEdges {V G : Type*} [Group G] (edge : V → V → G) (a : V → G) (i j : V) : G :=
  (a i)⁻¹ * edge i j * a j

theorem gauge_changed_triangle {V G : Type*} [Group G] (edge : V → V → G)
    (a : V → G) (i j k : V) :
    triangle (gaugeChangedEdges edge a) i j k = (a i)⁻¹ * triangle edge i j k * a i := by
  unfold triangle gaugeChangedEdges
  group

def synchronizedEdge {V G : Type*} [Group G] (gauge : V → G) (i j : V) : G :=
  (gauge i)⁻¹ * gauge j

theorem synchronized_triangle {V G : Type*} [Group G] (gauge : V → G) (i j k : V) :
    triangle (synchronizedEdge gauge) i j k = 1 := by
  unfold triangle synchronizedEdge
  group

theorem root_synchronization {V G : Type*} [Group G] (edge : V → V → G) (root i j : V)
    (h : triangle edge root i j = 1) : synchronizedEdge (edge root) i j = edge i j := by
  have hp := triangle_factor edge root i j
  rw [h, one_mul] at hp
  unfold synchronizedEdge
  rw [← hp]
  group

def chartDifference {W : Type*} [AddGroup W] (expert base : W) : W := expert - base

theorem difference_common_chart {R W : Type*} [Semiring R] [AddCommGroup W] [Module R W]
    (a : W →ₗ[R] W) (expert base : W) :
    chartDifference (a expert) (a base) = a (chartDifference expert base) := by
  simp [chartDifference]

theorem difference_independent_chart {R W : Type*} [Semiring R] [AddCommGroup W] [Module R W]
    (a₀ : W →ₗ[R] W) (w : W) (h : a₀ w ≠ w) (a : W →ₗ[R] W) :
    chartDifference w (a₀ w) ≠ a (chartDifference w w) := by
  simpa [chartDifference, sub_ne_zero] using Ne.symm h

def reluVector {h : ℕ} (x : Recurrent.Vec h) : Recurrent.Vec h := fun i => max 0 (x i)

def mlp {d h n : ℕ} (w₁ : Recurrent.Mat h n) (b₁ : Recurrent.Vec h)
    (w₂ : Recurrent.Mat d h) (b₂ : Recurrent.Vec d) (x : Recurrent.Vec n) : Recurrent.Vec d :=
  Recurrent.mv w₂ (reluVector (Recurrent.mv w₁ x + b₁)) + b₂

def monomialAction {h : ℕ} (p : Equiv.Perm (Fin h)) (s x : Recurrent.Vec h) : Recurrent.Vec h :=
  fun i => s i * x (p i)

theorem relu_monomial {h : ℕ} (p : Equiv.Perm (Fin h)) (s x : Recurrent.Vec h)
    (hs : ∀ i, 0 ≤ s i) : reluVector (monomialAction p s x) = monomialAction p s (reluVector x) := by
  funext i
  simp [reluVector, monomialAction, mul_max_of_nonneg _ _ (hs i)]

def monomialFirst {h n : ℕ} (p : Equiv.Perm (Fin h)) (s : Recurrent.Vec h)
    (w : Recurrent.Mat h n) : Recurrent.Mat h n := fun i j => s i * w (p i) j

def monomialSecond {d h : ℕ} (p : Equiv.Perm (Fin h)) (s : Recurrent.Vec h)
    (w : Recurrent.Mat d h) : Recurrent.Mat d h := fun i j => w i (p j) / s j

theorem mlp_monomial_invariant {d h n : ℕ} (p : Equiv.Perm (Fin h)) (s : Recurrent.Vec h)
    (hs : ∀ i, 0 < s i) (w₁ : Recurrent.Mat h n) (b₁ : Recurrent.Vec h)
    (w₂ : Recurrent.Mat d h) (b₂ : Recurrent.Vec d) (x : Recurrent.Vec n) :
    mlp (monomialFirst p s w₁) (monomialAction p s b₁) (monomialSecond p s w₂) b₂ x =
      mlp w₁ b₁ w₂ b₂ x := by
  have hfirst : Recurrent.mv (monomialFirst p s w₁) x + monomialAction p s b₁ =
      monomialAction p s (Recurrent.mv w₁ x + b₁) := by
    funext i
    simp [monomialFirst, monomialAction, Recurrent.mv, Recurrent.dot, mul_add, Finset.mul_sum, mul_assoc]
  simp only [mlp, hfirst, relu_monomial p s _ (fun i => (hs i).le)]
  congr 1
  funext o
  let z := reluVector (Recurrent.mv w₁ x + b₁)
  change (∑ i, (w₂ o (p i) / s i) * (s i * z (p i))) = ∑ i, w₂ o i * z i
  calc
    _ = ∑ i, w₂ o (p i) * z (p i) := Finset.sum_congr rfl fun i _ => by field_simp [(hs i).ne']
    _ = _ := Equiv.sum_comp p (fun i => w₂ o i * z i)

def denseAdapter {d r n : ℕ} (b : Matrix (Fin d) (Fin r) ℝ) (a : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin d) (Fin n) ℝ := b * a

theorem adapter_gauge_invariant {d r n : ℕ} (b : Matrix (Fin d) (Fin r) ℝ)
    (a : Matrix (Fin r) (Fin n) ℝ) (q qi : Matrix (Fin r) (Fin r) ℝ)
    (hq : q * qi = 1) : denseAdapter (b * q) (qi * a) = denseAdapter b a := by
  rw [denseAdapter, denseAdapter, Matrix.mul_assoc b, ← Matrix.mul_assoc q qi, hq, Matrix.one_mul]

def chartAverage {I W : Type*} [AddCommGroup W] [Module ℝ W] (items : Finset I) (w : I → W) : W :=
  (1 / (items.card : ℝ)) • ∑ i ∈ items, w i

def soupFamily {I : Type*} [DecidableEq I] (items : Finset I) : Finset (Finset I) :=
  items.powerset.filter Finset.Nonempty

def greedySoupStep {I : Type*} [DecidableEq I] (risk : Finset I → ℝ) (chosen : Finset I) (i : I) :
    Finset I := if risk (insert i chosen) ≤ risk chosen then insert i chosen else chosen

def greedySoup {I : Type*} [DecidableEq I] (risk : Finset I → ℝ) (initial : Finset I)
    (order : List I) : Finset I := order.foldl (greedySoupStep risk) initial

theorem greedySoupStep_monotone {I : Type*} [DecidableEq I] (risk : Finset I → ℝ) (chosen : Finset I) (i : I) :
    risk (greedySoupStep risk chosen i) ≤ risk chosen := by
  unfold greedySoupStep
  split <;> first | assumption | exact le_rfl

theorem greedySoup_monotone {I : Type*} [DecidableEq I] (risk : Finset I → ℝ) (initial : Finset I)
    (order : List I) : risk (greedySoup risk initial order) ≤ risk initial := by
  induction order generalizing initial with
  | nil => exact le_rfl
  | cons i rest ih =>
    exact (ih (greedySoupStep risk initial i)).trans (greedySoupStep_monotone risk initial i)

theorem validation_envelope {M : Type*} (trueRisk estimatedRisk : M → ℝ) (estimate choice : M)
    (ε : ℝ) (hfit : estimatedRisk estimate ≤ estimatedRisk choice)
    (he : |trueRisk estimate - estimatedRisk estimate| ≤ ε)
    (hc : |trueRisk choice - estimatedRisk choice| ≤ ε) :
    trueRisk estimate ≤ trueRisk choice + 2 * ε := by
  linarith [(abs_le.mp he).2, (abs_le.mp hc).1]

theorem greedySoup_oracle_bound {I : Type*} [DecidableEq I] (trueRisk estimatedRisk : Finset I → ℝ)
    (initial : Finset I) (order : List I) (candidate : I) (ε : ℝ)
    (hinit : estimatedRisk initial ≤ estimatedRisk {candidate})
    (hgate : |trueRisk (greedySoup estimatedRisk initial order) -
      estimatedRisk (greedySoup estimatedRisk initial order)| ≤ ε)
    (hbest : |trueRisk {candidate} - estimatedRisk {candidate}| ≤ ε) :
    trueRisk (greedySoup estimatedRisk initial order) ≤ trueRisk {candidate} + 2 * ε :=
  validation_envelope trueRisk estimatedRisk _ _ ε ((greedySoup_monotone _ _ _).trans hinit) hgate hbest

theorem rejected_soup_bound {I : Type*} [DecidableEq I] (trueRisk estimatedRisk : Finset I → ℝ)
    (chosen : Finset I) (i : I) (ε τ : ℝ)
    (h : estimatedRisk chosen + τ < estimatedRisk (insert i chosen))
    (hchosen : |trueRisk chosen - estimatedRisk chosen| ≤ ε)
    (hnew : |trueRisk (insert i chosen) - estimatedRisk (insert i chosen)| ≤ ε) :
    trueRisk chosen + τ - 2*ε ≤ trueRisk (insert i chosen) := by
  linarith [(abs_le.mp hchosen).2, (abs_le.mp hnew).1]

structure LiftChecks where
  rankAdmissible : Bool
  constructed : Bool
  invariantReadout : Bool
  validated : Bool

def LiftChecks.accepts (checks : LiftChecks) : Bool :=
  checks.rankAdmissible && checks.constructed && checks.invariantReadout && checks.validated

def admittedCandidates {M : Type*} [DecidableEq M] (base sync projective branch : Finset M) : Finset M :=
  base ∪ sync ∪ projective ∪ branch

def selectCandidate {M : Type*} (admitted : List M) (validationRisk : M → ℝ) : Option M :=
  admitted.argmax (fun m => -(validationRisk m))

theorem selected_risk_min {M : Type*} [DecidableEq M] (admitted : List M) (validationRisk : M → ℝ) {m : M}
    (h : selectCandidate admitted validationRisk = some m) :
    m ∈ admitted ∧ ∀ x ∈ admitted, validationRisk m ≤ validationRisk x := by
  obtain ⟨hm, hx, _⟩ := List.argmax_eq_some_iff.mp h
  exact ⟨hm, fun x hm' => neg_le_neg_iff.mp (hx x hm')⟩

@[simp] theorem candidate_fallback {M : Type*} [DecidableEq M] (base sync : Finset M) :
    admittedCandidates base sync ∅ ∅ = base ∪ sync := by simp [admittedCandidates]

def alignmentCost (edges faces : ℕ) (perEdge perTriangle : ℝ) : ℝ :=
  edges * perEdge + faces * perTriangle

def validationCost (candidates : ℕ) (perCandidate : ℝ) : ℝ := candidates * perCandidate

def invariantReadout {G W Y : Type*} [Group G] (holonomy : Subgroup G)
    (ρ : G →* Equiv.Perm W) (pool : W → Y) : Prop :=
  ∀ g ∈ holonomy, ∀ w, pool (ρ g w) = pool w

theorem pooled_path_independent {G W Y : Type*} [Group G] (holonomy : Subgroup G)
    (ρ : G →* Equiv.Perm W) (pool : W → Y) (hp : invariantReadout holonomy ρ pool)
    (p q : W → W) (h : ∃ g ∈ holonomy, q = (ρ g) ∘ p) :
    pool ∘ q = pool ∘ p := by
  obtain ⟨g, hg, rfl⟩ := h
  funext w
  exact hp g hg (p w)

def branchMean {I : Type*} [Fintype I] (feature : I → ℝ) : ℝ :=
  (∑ i, feature i) / Fintype.card I

theorem branchMean_permutation {I : Type*} [Fintype I] (feature : I → ℝ) (perm : Equiv.Perm I) :
    branchMean (feature ∘ perm) = branchMean feature := by
  simp only [branchMean, Function.comp_apply]
  rw [Equiv.sum_comp perm feature]

def negativeFaceRate {F : Type*} (faces : Finset F) (sign : F → ℝ) : ℝ :=
  SelectiveQA.share faces (fun f => decide (sign f = -1))

def pairedLossGap {I : Type*} (items : Finset I) (candidate baseline : I → ℝ) : ℝ :=
  SelectiveQA.meanOn items (fun i => candidate i - baseline i)

def determinationScore {I : Type*} (items : Finset I) (measured predicted : I → ℝ) : ℝ :=
  let center := SelectiveQA.meanOn items measured
  1 - (∑ i ∈ items, (measured i - predicted i)^2) / (∑ i ∈ items, (measured i - center)^2)

def leaveSettingOut {I S : Type*} [DecidableEq S] (items : Finset I) (setting : I → S) (held : S) :
    Finset I × Finset I := (items.filter (fun i => setting i ≠ held), items.filter (fun i => setting i = held))

def frobeniusSquared {d n : ℕ} (a : Matrix (Fin d) (Fin n) ℝ) : ℝ :=
  ∑ i, ∑ j, (a i j)^2

def gramRank {d r : ℕ} (b : Matrix (Fin d) (Fin r) ℝ) :
    Matrix (Fin r) (Fin r) ℝ := b.transpose * b

theorem gramRank_gauge {d r : ℕ} (b : Matrix (Fin d) (Fin r) ℝ)
    (q : Matrix (Fin r) (Fin r) ℝ) : gramRank (b*q) = q.transpose * gramRank b * q := by
  simp only [gramRank, Matrix.transpose_mul, Matrix.mul_assoc]

def synchronizationObjective {V : Type*} {r : ℕ} (edges : Finset (V × V))
    (transition : V → V → Matrix (Fin r) (Fin r) ℝ) (chart : V → Matrix (Fin r) (Fin r) ℝ)
    (anchor : V) (weight : ℝ) : ℝ :=
  (∑ e ∈ edges, frobeniusSquared (chart e.1 - transition e.1 e.2 * chart e.2)) +
    weight ^ 2 * frobeniusSquared (chart anchor - 1)

def pairedGroupMean {G I : Type*} (groups : Finset G) (members : G → Finset I)
    (candidate baseline : I → ℝ) : ℝ :=
  SelectiveQA.meanOn groups (fun g => pairedLossGap (members g) candidate baseline)

end
end TwistedMerge
