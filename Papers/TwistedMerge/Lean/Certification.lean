import Papers.TwistedMerge.Lean.Descent
import Papers.HRMerge.Lean.Theory
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
import Mathlib.Topology.MetricSpace.HausdorffDistance

/-! Distances, structural gates and error control for a frozen comparison complex. -/

namespace TwistedMerge
open MeasureTheory
open scoped BigOperators ENNReal
noncomputable section

def defect {X : Type*} [PseudoMetricSpace X] (boundaries : Set X) (c : X) : ℝ :=
  Metric.infDist c boundaries

theorem defect_lower_bound {X : Type*} [PseudoMetricSpace X] {boundaries : Set X}
    (c : X) {b : X} (hb : b ∈ boundaries) : defect boundaries c ≤ dist c b :=
  Metric.infDist_le_dist_of_mem hb

theorem defect_stable {X : Type*} [PseudoMetricSpace X] (boundaries : Set X)
    (c estimate : X) (ε : ℝ) (h : dist estimate c ≤ ε) :
    |defect boundaries estimate - defect boundaries c| ≤ ε := by
  have hp := Metric.infDist_le_infDist_add_dist (s := boundaries) (x := estimate) (y := c)
  have hn := Metric.infDist_le_infDist_add_dist (s := boundaries) (x := c) (y := estimate)
  rw [dist_comm c estimate] at hn
  unfold defect
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem defect_as_inf {E X : Type*} [PseudoMetricSpace X] [Nonempty E]
    (boundary : E → X) (c : X) : defect (Set.range boundary) c = ⨅ b, dist c (boundary b) := by
  rw [defect, Metric.infDist_eq_iInf, iInf_range']

def euclideanBoundary {V : Type*} (K : Comparison V) [Fintype K.Edge] [Fintype K.Face]
    (b : EuclideanSpace ℝ K.Edge) : EuclideanSpace ℝ K.Face :=
  WithLp.toLp 2 (K.delta1 (WithLp.ofLp b))

def euclideanDefect {V : Type*} (K : Comparison V) [Fintype K.Edge] [Fintype K.Face]
    (c : EuclideanSpace ℝ K.Face) : ℝ :=
  defect (Set.range (euclideanBoundary K)) c

def harmonicSpace {E D B : Type*} [AddCommGroup E] [AddCommGroup D] [AddCommGroup B]
    [Module ℝ E] [Module ℝ D] [Module ℝ B] (d₂ : E →ₗ[ℝ] D) (d₁star : E →ₗ[ℝ] B) :
    Submodule ℝ E := d₂.ker ⊓ d₁star.ker

theorem defect_eq_norm_projection_residual {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (B : Submodule ℝ E) [B.HasOrthogonalProjection] (c : E) :
    defect (B : Set E) c = ‖c - B.starProjection c‖ := by
  rw [defect, Metric.infDist_eq_iInf, Submodule.starProjection_minimal (U := B) c]
  simp only [dist_eq_norm]
  rfl

theorem defect_eq_harmonic_norm {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (B H : Submodule ℝ E) [B.HasOrthogonalProjection] [H.HasOrthogonalProjection] (c : E)
    (hclosedSplit : c = B.starProjection c + H.starProjection c) :
    defect (B : Set E) c = ‖H.starProjection c‖ := by
  rw [defect_eq_norm_projection_residual]
  congr 1
  nth_rw 1 [hclosedSplit]
  abel

theorem hodge_spans {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (B Z : Submodule ℝ E) [B.HasOrthogonalProjection] [Z.HasOrthogonalProjection] (hBZ : B ≤ Z) :
    B ⊔ (B.orthogonal ⊓ Z) ⊔ Z.orthogonal = ⊤ := by
  rw [Submodule.sup_orthogonal_inf_of_hasOrthogonalProjection hBZ, Submodule.sup_orthogonal_of_hasOrthogonalProjection]

theorem closed_defect_eq_harmonic_norm {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (B Z : Submodule ℝ E) [B.HasOrthogonalProjection] [(B.orthogonal ⊓ Z).HasOrthogonalProjection]
    (hBZ : B ≤ Z) (c : E) (hc : c ∈ Z) :
    defect (B : Set E) c = ‖(B.orthogonal ⊓ Z).starProjection c‖ := by
  have hB : B.starProjection c ∈ B := (B.orthogonalProjectionOnto c).property
  have hpart : c - B.starProjection c ∈ B.orthogonal ⊓ Z :=
    ⟨B.sub_starProjection_mem_orthogonal c, Z.sub_mem hc (hBZ hB)⟩
  have horth : B.starProjection c ∈ (B.orthogonal ⊓ Z).orthogonal :=
    Submodule.orthogonal_le inf_le_left (B.le_orthogonal_orthogonal hB)
  have he := (B.orthogonal ⊓ Z).eq_starProjection_of_mem_orthogonal'
    hpart horth (sub_add_cancel c (B.starProjection c)).symm
  rw [defect_eq_norm_projection_residual, he]

theorem defect_zero_iff_boundary {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (B : Submodule ℝ E) [B.HasOrthogonalProjection] (c : E) :
    defect (B : Set E) c = 0 ↔ c ∈ B := by
  rw [defect_eq_norm_projection_residual, norm_eq_zero, sub_eq_zero]
  constructor
  · intro h
    rw [h]
    exact (B.orthogonalProjectionOnto c).property
  · intro h
    exact (B.starProjection_eq_self_iff.mpr h).symm

theorem defect_coboundary_invariant {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (B : Submodule ℝ E) [B.HasOrthogonalProjection] (c b : E) (hb : b ∈ B) :
    defect (B : Set E) (c + b) = defect (B : Set E) c := by
  rw [defect_eq_norm_projection_residual, defect_eq_norm_projection_residual, map_add,
    B.starProjection_eq_self_iff.mpr hb]
  congr 1
  abel

def triangleErrorBound (M σ : ℝ) : ℝ := 3 * M ^ 2 * σ + 3 * M * σ ^ 2 + σ ^ 3

theorem triple_expansion {R : Type*} [Ring R] (x y z u v w : R) :
    (x + u) * (y + v) * (z + w) - x * y * z =
      u*y*z + x*v*z + x*y*w + u*v*z + u*y*w + x*v*w + u*v*w := by
  noncomm_ring

private theorem triple_norm_bound {R : Type*} [NormedRing R] {x y z : R} {a b c : ℝ}
    (hx : ‖x‖ ≤ a) (hy : ‖y‖ ≤ b) (hz : ‖z‖ ≤ c) :
    ‖x * y * z‖ ≤ a * b * c := by
  have ha := (norm_nonneg x).trans hx
  have hab : ‖x * y‖ ≤ a * b :=
    (norm_mul_le x y).trans (mul_le_mul hx hy (norm_nonneg y) ha)
  exact (norm_mul_le (x * y) z).trans (mul_le_mul hab hz (norm_nonneg z)
    ((norm_nonneg (x * y)).trans hab))

theorem triangle_perturbation {R : Type*} [NormedRing R] (x y z u v w : R) (M σ : ℝ)
    (hx : ‖x‖ ≤ M) (hy : ‖y‖ ≤ M) (hz : ‖z‖ ≤ M)
    (hu : ‖u‖ ≤ σ) (hv : ‖v‖ ≤ σ) (hw : ‖w‖ ≤ σ) :
    ‖(x + u) * (y + v) * (z + w) - x * y * z‖ ≤ triangleErrorBound M σ := by
  rw [triple_expansion]
  have hb₁ := triple_norm_bound hu hy hz
  have hb₂ := triple_norm_bound hx hv hz
  have hb₃ := triple_norm_bound hx hy hw
  have hb₄ := triple_norm_bound hu hv hz
  have hb₅ := triple_norm_bound hu hy hw
  have hb₆ := triple_norm_bound hx hv hw
  have hb₇ := triple_norm_bound hu hv hw
  calc
    _ ≤ ‖u*y*z‖ + ‖x*v*z‖ + ‖x*y*w‖ + ‖u*v*z‖ + ‖u*y*w‖ + ‖x*v*w‖ + ‖u*v*w‖ := by
      linarith only [
        norm_add_le (u*y*z) (x*v*z),
        norm_add_le (u*y*z + x*v*z) (x*y*w),
        norm_add_le (u*y*z + x*v*z + x*y*w) (u*v*z),
        norm_add_le (u*y*z + x*v*z + x*y*w + u*v*z) (u*y*w),
        norm_add_le (u*y*z + x*v*z + x*y*w + u*v*z + u*y*w) (x*v*w),
        norm_add_le (u*y*z + x*v*z + x*y*w + u*v*z + u*y*w + x*v*w) (u*v*w)]
    _ ≤ (σ*M*M) + (M*σ*M) + (M*M*σ) + (σ*σ*M) + (σ*M*σ) + (M*σ*σ) + (σ*σ*σ) := by
      linarith
    _ = _ := by unfold triangleErrorBound; ring

def projectedErrorBound (lipschitz M σ : ℝ) : ℝ := lipschitz * triangleErrorBound M σ

theorem projected_error_bound {X Y : Type*} [PseudoMetricSpace X] [PseudoMetricSpace Y]
    (projection : X → Y) (L M σ : ℝ) (hL : 0 ≤ L)
    (hprojection : ∀ a b, dist (projection a) (projection b) ≤ L * dist a b)
    (a b : X) (h : dist a b ≤ triangleErrorBound M σ) :
    dist (projection a) (projection b) ≤ projectedErrorBound L M σ :=
  (hprojection a b).trans (mul_le_mul_of_nonneg_left h hL)

structure Bounds where
  lower : ℝ
  upper : ℝ

def confidenceBounds (estimate ε : ℝ) : Bounds := ⟨max 0 (estimate - ε), estimate + ε⟩

def Bounds.Contains (bounds : Bounds) (value : ℝ) : Prop := bounds.lower ≤ value ∧ value ≤ bounds.upper

inductive Status
  | trivial
  | nontrivialOnComplex
  | uncertified
  deriving DecidableEq, Repr

def marginDecision (gatesPassed : Bool) (bounds : Bounds) (a b : ℝ) : Status :=
  if gatesPassed then
    if bounds.upper ≤ a then .trivial
    else if b ≤ bounds.lower then .nontrivialOnComplex
    else .uncertified
  else .uncertified

theorem confidenceBounds_contains {estimate trueDefect ε : ℝ} (hn : 0 ≤ trueDefect)
    (h : |estimate - trueDefect| ≤ ε) : (confidenceBounds estimate ε).Contains trueDefect := by
  obtain ⟨hl, hu⟩ := abs_le.mp h
  exact ⟨max_le hn (by linarith), by change trueDefect ≤ estimate + ε; linarith⟩

theorem margin_validity (bounds : Bounds) (truth a b : ℝ) (gates : Bool)
    (hcov : bounds.Contains truth) :
    (marginDecision gates bounds a b = .trivial → truth ≤ a) ∧
    (marginDecision gates bounds a b = .nontrivialOnComplex → b ≤ truth) := by
  cases gates
  · simp [marginDecision]
  · by_cases hu : bounds.upper ≤ a
    · simp [marginDecision, hu, hcov.2.trans hu]
    · by_cases hl : b ≤ bounds.lower
      · simp [marginDecision, hu, hl, hl.trans hcov.1]
      · simp [marginDecision, hu, hl]

theorem margin_separated {estimate truth ε a b : ℝ} (hab : a < b)
    (h : |estimate - truth| ≤ ε) :
    (truth ≤ a - 2*ε → marginDecision true (confidenceBounds estimate ε) a b = .trivial) ∧
    (b + 2*ε ≤ truth → marginDecision true (confidenceBounds estimate ε) a b = .nontrivialOnComplex) := by
  obtain ⟨he₁, he₂⟩ := abs_le.mp h
  constructor
  · intro ht
    have hu : estimate + ε ≤ a := by linarith
    simp [marginDecision, confidenceBounds, hu]
  · intro ht
    have hl : b ≤ estimate - ε := by linarith
    have hε := (abs_nonneg _).trans h
    have hu : ¬estimate + ε ≤ a := by linarith
    have hmax := hl.trans (le_max_right 0 (estimate - ε))
    simp [marginDecision, confidenceBounds, hu, hmax]

theorem separated_threshold {estimate truth ε gap τ : ℝ}
    (h : |estimate - truth| ≤ ε) (h₁ : ε < τ) (h₂ : τ < gap - ε) :
    (truth = 0 → estimate < τ) ∧ (gap ≤ truth → τ < estimate) := by
  obtain ⟨hl, hu⟩ := abs_le.mp h
  constructor <;> intro ht <;> linarith

/-- Finite averaging of fixed-complex conditional failure bounds. -/
theorem frozen_failure_average {K : Type*} [Fintype K] (mass failure : K → ℝ) (δ : ℝ)
    (hn : ∀ k, 0 ≤ mass k) (hm : ∑ k, mass k = 1) (hf : ∀ k, failure k ≤ δ) :
    ∑ k, mass k * failure k ≤ δ := by
  calc
    _ ≤ ∑ k, mass k * δ := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hf k) (hn k)
    _ = δ := by rw [← Finset.sum_mul, hm, one_mul]

theorem family_failure_mass {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] (μ : Measure Ω)
    (estimate : Ω → J → ℝ) (truth ε : J → ℝ) (budget : J → ℝ≥0∞)
    (hn : ∀ j, 0 ≤ truth j)
    (hf : ∀ j, μ {ω | ε j < |estimate ω j - truth j|} ≤ budget j) :
    μ {ω | ∃ j, ¬(confidenceBounds (estimate ω j) (ε j)).Contains (truth j)} ≤ ∑ j, budget j := by
  let bad (j : J) : Set Ω := {ω | ε j < |estimate ω j - truth j|}
  have hi : μ (⋃ j, bad j) ≤ ∑ j, budget j := by
    refine (measure_iUnion_le bad).trans ?_
    rw [tsum_fintype]
    exact Finset.sum_le_sum fun j _ => hf j
  refine (measure_mono ?_).trans hi
  rintro ω ⟨j, hj⟩
  apply Set.mem_iUnion.mpr
  refine ⟨j, ?_⟩
  change ε j < |estimate ω j - truth j|
  exact lt_of_not_ge (fun h => hj (confidenceBounds_contains (hn j) h))

theorem family_simultaneous {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (estimate : Ω → J → ℝ) (truth ε : J → ℝ) (budget : J → ℝ≥0∞)
    (hn : ∀ j, 0 ≤ truth j)
    (hf : ∀ j, μ {ω | ε j < |estimate ω j - truth j|} ≤ budget j)
    (hm : MeasurableSet {ω | ∃ j, ¬(confidenceBounds (estimate ω j) (ε j)).Contains (truth j)}) :
    1 - (∑ j, budget j) ≤ μ {ω | ∀ j, (confidenceBounds (estimate ω j) (ε j)).Contains (truth j)} := by
  have hc : {ω | ∀ j, (confidenceBounds (estimate ω j) (ε j)).Contains (truth j)} =
      {ω | ∃ j, ¬(confidenceBounds (estimate ω j) (ε j)).Contains (truth j)}ᶜ := by
    ext ω
    simp
  rw [hc]
  exact HRMerge.success_mass_at_least μ hm (family_failure_mass μ estimate truth ε budget hn hf)

def rmsOn {I : Type*} (items : Finset I) (value : I → ℝ) : ℝ :=
  Real.sqrt ((∑ i ∈ items, value i ^ 2) / items.card)

def rmsIfPresent {I : Type*} (items : Finset I) (value : I → ℝ) : Option ℝ :=
  if items.Nonempty then some (rmsOn items value) else none

def inverseError {V G : Type*} [Group G] (edges : Finset (V × V)) (d : G → G → ℝ)
    (edge : V → V → G) : Option ℝ :=
  rmsIfPresent edges (fun ij => d (edge ij.2 ij.1 * edge ij.1 ij.2) 1)

theorem inverseError_exact {V G : Type*} [Group G] (edges : Finset (V × V)) (d : G → G → ℝ)
    (hd : d 1 1 = 0) (edge : V → V → G) (hg : inverseConsistent edge) (he : edges.Nonempty) :
    inverseError edges d edge = some 0 := by
  have hi (i j : V) : edge j i * edge i j = 1 := by rw [hg i j, inv_mul_cancel]
  simp [inverseError, rmsIfPresent, he, rmsOn, hi, hd]

def projectionError {V G : Type*} (edges : Finset (V × V)) (d : G → G → ℝ)
    (edge projected : V → V → G) : Option ℝ :=
  rmsIfPresent edges (fun ij => d (edge ij.1 ij.2) (projected ij.1 ij.2))

def centralityError {V G : Type*} [Group G] [PseudoMetricSpace G]
    (faces : Finset (V × V × V)) (coefficients : Set G) (projected : V → V → G) : Option ℝ :=
  rmsIfPresent faces (fun f => defect coefficients (triangle projected f.1 f.2.1 f.2.2))

def projectedResidual {V G A : Type*} [Group G] (edge : V → V → G) (π : G → Option A)
    (i j k : V) : Option A := π (triangle edge i j k)

def closureError {V A : Type*} [CommGroup A] (tetrahedra : Finset (V × V × V × V))
    (dA : A → A → ℝ) (cochain : V → V → V → A) : ℝ :=
  rmsOn tetrahedra (fun t => dA (centralDelta2 cochain t.1 t.2.1 t.2.2.1 t.2.2.2) 1)

@[simp] theorem closureError_empty {V A : Type*} [CommGroup A]
    (dA : A → A → ℝ) (cochain : V → V → V → A) : closureError ∅ dA cochain = 0 := by
  simp [closureError, rmsOn]

def centralCoboundaryError {V A : Type*} [CommGroup A] (faces : Finset (V × V × V))
    (dA : A → A → ℝ) (cochain : V → V → V → A) : Option ℝ :=
  if faces.Nonempty then some (⨅ b : V → V → A,
    rmsOn faces (fun f => dA (cochain f.1 f.2.1 f.2.2) (centralDelta1 b f.1 f.2.1 f.2.2)))
  else none

def gateLe (value : Option ℝ) (threshold : ℝ) : Bool :=
  value.any (fun v => decide (v ≤ threshold))

def structuralGates (inverse projection central : Option ℝ) (closure : ℝ) (coefficientsKnown : Bool)
    (invLimit projLimit centLimit closedLimit : ℝ) : Bool :=
  coefficientsKnown && gateLe inverse invLimit && gateLe projection projLimit &&
    gateLe central centLimit && decide (closure ≤ closedLimit)

def certificate (gates : Bool) (error : Option ℝ) (radius a b : ℝ) : Status :=
  (error.map (fun x => marginDecision gates (confidenceBounds x radius) a b)).getD .uncertified

def reportedPhaseTolerance : ℝ := 3 / 10000
def reportedConfidenceMargin : ℝ := 1 / 4

def rootConfidence (nearest runnerUp : ℝ) : ℝ :=
  (runnerUp - nearest) / max runnerUp (1 / 10^12)

/-- A vertex potential shifts an edge cochain by the degree-zero coboundary. -/
def shiftByPotential {V A : Type*} [AddCommGroup A] (edge : V → V → A) (potential : V → A)
    (i j : V) : A := edge i j + (potential j - potential i)

theorem face_sum_shiftByPotential {V A : Type*} [AddCommGroup A]
    (edge : V → V → A) (potential : V → A) (i j k : V) :
    shiftByPotential edge potential j k - shiftByPotential edge potential i k +
      shiftByPotential edge potential i j = edge j k - edge i k + edge i j := by
  unfold shiftByPotential
  abel

theorem log_scalar_triangle {a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    Real.log (a*b/c) = Real.log b - Real.log c + Real.log a := by
  rw [Real.log_div (mul_pos ha hb).ne' hc.ne', Real.log_mul ha.ne' hb.ne']
  ring

abbrev lastVertexDistinct (p : Equiv.Perm (Fin 3)) : Prop :=
  p 0 < max (p 0) (p 1) ∧ max (p 0) (p 1) < max (max (p 0) (p 1)) (p 2)

theorem lastVertexDistinct_iff : ∀ p : Equiv.Perm (Fin 3), lastVertexDistinct p ↔ p = 1 := by
  intro p
  constructor
  · intro h
    have h01 : p 0 < p 1 := (lt_max_iff.mp h.1).resolve_left (lt_irrefl _)
    have hnext : p 1 < max (p 1) (p 2) := by simpa only [max_eq_right h01.le] using h.2
    have h12 : p 1 < p 2 := (lt_max_iff.mp hnext).resolve_left (lt_irrefl _)
    have h0 : p 0 = 0 := by apply Fin.ext; omega
    have h1 : p 1 = 1 := by apply Fin.ext; omega
    have h2 : p 2 = 2 := by apply Fin.ext; omega
    apply Equiv.ext
    intro i
    fin_cases i
    · exact h0
    · exact h1
    · exact h2
  · rintro rfl
    decide

theorem barycentric_face_evaluation {A : Type*} [AddCommGroup A] (value : A) :
    (∑ p : Equiv.Perm (Fin 3), (↑(Equiv.Perm.sign p) : ℤ) •
      (if lastVertexDistinct p then value else 0)) = value := by
  simp_rw [lastVertexDistinct_iff]
  rw [Finset.sum_eq_single 1]
  · simp
  · intro p _ hp
    simp [hp]
  · simp

end
end TwistedMerge
