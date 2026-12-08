import Papers.TwistedMerge.Lean.Descent
import Mathlib.CategoryTheory.Limits.Shapes.WidePullbacks
import Mathlib.CategoryTheory.Sites.SheafCohomology.Basic
import Mathlib.LinearAlgebra.Matrix.GeneralLinearGroup.Projective
import Mathlib.Topology.Closure

/-! Cover overlaps and the comparison maps used by the geometric interpretations. -/

namespace TwistedMerge
open CategoryTheory CategoryTheory.Limits
noncomputable section

universe u v w w'

structure LearningCover {C : Type u} [Category.{v} C] (J : GrothendieckTopology C)
    (X : C) (I : Type w) where
  domain : I → C
  leg : ∀ i, domain i ⟶ X
  covers : Sieve.generate (Presieve.ofArrows domain leg) ∈ J X

section Overlaps
variable {C : Type u} [Category.{v} C] {J : GrothendieckTopology C} {X : C} {I : Type w}

def overlap {p : ℕ} (U : LearningCover J X I) (indices : Fin (p+1) → I)
    [HasWidePullback X (fun i => U.domain (indices i)) (fun i => U.leg (indices i))] : C :=
  widePullback X (fun i => U.domain (indices i)) (fun i => U.leg (indices i))

/-- The pullback morphism for any indexing map, giving the nerve faces and degeneracies. -/
def overlapMap {p q : ℕ} (U : LearningCover J X I) (indices : Fin (p+1) → I)
    (h : Fin (q+1) → Fin (p+1))
    [HasWidePullback X (fun i => U.domain (indices i)) (fun i => U.leg (indices i))]
    [HasWidePullback X (fun i => U.domain (indices (h i))) (fun i => U.leg (indices (h i)))] :
    overlap U indices ⟶ overlap U (fun i => indices (h i)) :=
  WidePullback.lift (WidePullback.base (fun i => U.leg (indices i)))
    (fun j => WidePullback.π (fun i => U.leg (indices i)) (h j))
    (fun j => WidePullback.π_arrow (fun i => U.leg (indices i)) (h j))

abbrev LocalModelSheaf (J : GrothendieckTopology C) := Sheaf J (Type w)

abbrev siteCohomology (F : Sheaf J AddCommGrpCat.{w}) [HasSheafify J AddCommGrpCat.{w}]
    [HasExt.{w'} (Sheaf J AddCommGrpCat.{w})] (degree : ℕ) : Type w' := F.H degree

end Overlaps

/-- Effectivity is an input about the chosen stack and cover. -/
def EffectiveDescent {Datum Global : Type*} (strict : Datum → Prop)
    (restrictsTo : Global → Datum → Prop) : Prop :=
  ∀ d, strict d → ∃ x, restrictsTo x d

theorem glues_after_central_repair {V A G Global : Type*} [CommGroup A] [Group G]
    (ι : A →* G) (hinj : Function.Injective ι) (hcentral : ∀ (x : G) a, Commute x (ι a))
    (edge : V → V → G) (c : V → V → V → A) (faces : Set (V × V × V))
    (hc : ∀ i j k, (i, j, k) ∈ faces → triangle edge i j k = ι (c i j k))
    (correction : V → V → A)
    (hb : ∀ i j k, (i, j, k) ∈ faces → centralDelta1 correction i j k = (c i j k)⁻¹)
    (restrictsTo : Global → (V → V → G) → Prop)
    (effective : EffectiveDescent (fun g => strictDescent g faces) restrictsTo) :
    ∃ global, restrictsTo global (correctEdges ι correction edge) :=
  effective _ ((central_repair_iff ι hinj hcentral correction edge c faces hc).2 hb)

structure CentralExtension (A G P : Type*) [CommGroup A] [Group G] [Group P] where
  scalar : A →* G
  project : G →* P
  injective : Function.Injective scalar
  central : ∀ (x : G) a, Commute x (scalar a)
  exact_kernel : ∀ x, project x = 1 ↔ ∃ a, scalar a = x
  surjective : Function.Surjective project

/-- The scalar extension 1 → Kˣ → GL → PGL → 1 for a positive matrix dimension. -/
def matrixCentralExtension (n K : Type*) [Fintype n] [DecidableEq n] [Nonempty n] [Field K] :
    CentralExtension Kˣ (Matrix.GeneralLinearGroup n K) (Matrix.ProjGenLinGroup n K) where
  scalar := Matrix.GeneralLinearGroup.scalar n
  project := Matrix.ProjGenLinGroup.mk
  injective := by
    intro a b h
    obtain ⟨i⟩ := (inferInstance : Nonempty n)
    apply Units.ext
    have he := congrArg (fun m : Matrix.GeneralLinearGroup n K => (m : Matrix n n K) i i) h
    simpa [Matrix.scalar] using he
  central x a := (Matrix.GeneralLinearGroup.scalar_commute a x).symm
  exact_kernel g := by
    rw [Matrix.ProjGenLinGroup.mk_eq_one, Matrix.GeneralLinearGroup.center_eq_range_scalar]
    rfl
  surjective := Matrix.ProjGenLinGroup.mk_surjective

theorem central_lift_residual {A G P V : Type*} [CommGroup A] [Group G] [Group P]
    (ext : CentralExtension A G P) (lift : V → V → G) (i j k : V)
    (h : ext.project (lift i j) * ext.project (lift j k) = ext.project (lift i k)) :
    ∃! a, ext.scalar a = triangle lift i j k := by
  have hp : ext.project (triangle lift i j k) = 1 := by
    simp [triangle, h]
  obtain ⟨a, ha⟩ := (ext.exact_kernel _).1 hp
  exact ⟨a, ha, fun b hb => ext.injective (hb.trans ha.symm)⟩

theorem matrix_projective_lift_residual {n K V : Type*} [Fintype n] [DecidableEq n] [Nonempty n] [Field K]
    (lift : V → V → Matrix.GeneralLinearGroup n K) (i j k : V)
    (h : Matrix.ProjGenLinGroup.mk (lift i j) * Matrix.ProjGenLinGroup.mk (lift j k) =
      Matrix.ProjGenLinGroup.mk (lift i k)) :
    ∃! a : Kˣ, Matrix.GeneralLinearGroup.scalar n a = triangle lift i j k :=
  central_lift_residual (matrixCentralExtension n K) lift i j k h

/-- Inputs of the fixed-cover to site comparison in the projective-lifting theorem. -/
structure SiteLiftComparison (Cech Site Torsor : Type*) [AddCommGroup Cech] [AddCommGroup Site] where
  compare : Cech →+ Site
  fixedCoverClass : Torsor → Cech
  admissibleRefinedLift : Torsor → Prop
  obstructionCriterion : ∀ t, compare (fixedCoverClass t) = 0 ↔ admissibleRefinedLift t

def nTorsion (A : Type*) [AddCommGroup A] (n : ℕ) : AddSubgroup A where
  carrier := {x | n • x = 0}
  zero_mem' := by simp
  add_mem' ha hb := by change _ • (_ + _) = _; rw [nsmul_add, ha, hb, add_zero]
  neg_mem' ha := by change _ • (-_) = _; rw [smul_neg, ha, neg_zero]

/-- Br' is the torsion in the specified second sheaf cohomology group. -/
def cohomologicalBrauer (H2 : Type*) [AddCommGroup H2] : AddSubgroup H2 where
  carrier := {x | ∃ n : ℕ, 0 < n ∧ n • x = 0}
  zero_mem' := ⟨1, Nat.one_pos, by simp⟩
  add_mem' := by
    rintro a b ⟨m, hm, ha⟩ ⟨n, hn, hb⟩
    refine ⟨m*n, Nat.mul_pos hm hn, ?_⟩
    have hma : (m*n) • a = 0 := by
      calc
        _ = n • (m • a) := by rw [smul_smul, Nat.mul_comm]
        _ = 0 := by simp [ha]
    have hnb : (m*n) • b = 0 := by
      calc
        _ = m • (n • b) := by rw [smul_smul]
        _ = 0 := by simp [hb]
    change (m*n) • (a+b) = 0
    rw [nsmul_add, hma, hnb, add_zero]
  neg_mem' := by
    rintro a ⟨n, hn, h⟩
    exact ⟨n, hn, by rw [smul_neg, h, neg_zero]⟩

def multiplicationBy (A : Type*) [AddCommGroup A] (n : ℕ) : A →+ A where
  toFun x := n • x
  map_zero' := nsmul_zero n
  map_add' x y := nsmul_add x y n

abbrev picardMod (P : Type*) [AddCommGroup P] (n : ℕ) :=
  P ⧸ (multiplicationBy P n).range

/-- The Kummer short exact sequence, with the comparison supplied by the étale site. -/
structure KummerSequence (Pic MuCohom Brauer : Type*) [AddCommGroup Pic]
    [AddCommGroup MuCohom] [AddCommGroup Brauer] (n : ℕ) where
  includePic : picardMod Pic n →+ MuCohom
  toBrauer : MuCohom →+ nTorsion Brauer n
  injective : Function.Injective includePic
  exact_middle : includePic.range = toBrauer.ker
  surjective : Function.Surjective toBrauer

theorem kummer_image_zero_iff {Pic MuCohom Brauer : Type*}
    [AddCommGroup Pic] [AddCommGroup MuCohom] [AddCommGroup Brauer] {n : ℕ}
    (seq : KummerSequence Pic MuCohom Brauer n) (x : MuCohom) :
    seq.toBrauer x = 0 ↔ x ∈ seq.includePic.range := by
  rw [seq.exact_middle, AddMonoidHom.mem_ker]

def coarseRealization {Parameters Functions : Type*} [TopologicalSpace Functions]
    (realize : Parameters → Functions) : Set Functions := closure (Set.range realize)

def actionArrow {Parameters Gauge : Type*} [SMul Gauge Parameters] (x y : Parameters) :=
  {g : Gauge // g • x = y}

theorem action_arrow_comp {Parameters Gauge : Type*} [Group Gauge] [MulAction Gauge Parameters]
    {x y z : Parameters} (a : actionArrow (Gauge := Gauge) x y) (b : actionArrow (Gauge := Gauge) y z) :
    ∃ c : actionArrow (Gauge := Gauge) x z, c.val = b.val * a.val := by
  exact ⟨⟨b.val * a.val, by rw [mul_smul, a.property, b.property]⟩, rfl⟩

def cartanLerayE2 {Coefficients : Type*} (chartCohomology : ℕ → Coefficients)
    (groupCohomology : ℕ → Coefficients → Type*) (p q : ℕ) : Type _ :=
  groupCohomology p (chartCohomology q)

/-- The degree-two Cartan–Leray comparison after the two vanishing rows are supplied. -/
structure DegreeTwoComparison (H1Chart H2Chart H2Stack H2Group : Type*)
    [AddCommGroup H2Stack] [AddCommGroup H2Group] where
  chartH1Vanishes : Subsingleton H1Chart
  chartH2Vanishes : Subsingleton H2Chart
  edgeIsomorphism : H2Stack ≃+ H2Group
  groupCohomTorsion : ∀ x : H2Group, ∃ n : ℕ, 0 < n ∧ n • x = 0

def brauer_degree_two_equiv {H1 H2 Stack GroupCohom : Type*}
    [AddCommGroup Stack] [AddCommGroup GroupCohom]
    (comparison : DegreeTwoComparison H1 H2 Stack GroupCohom) :
    cohomologicalBrauer Stack ≃+ GroupCohom where
  toFun x := comparison.edgeIsomorphism x
  invFun x := ⟨comparison.edgeIsomorphism.symm x, by
    obtain ⟨n, hn, he⟩ := comparison.groupCohomTorsion x
    exact ⟨n, hn, by rw [← map_nsmul, he, map_zero]⟩⟩
  left_inv x := Subtype.ext (comparison.edgeIsomorphism.symm_apply_apply x)
  right_inv := comparison.edgeIsomorphism.apply_symm_apply
  map_add' := fun x y => comparison.edgeIsomorphism.map_add x.val y.val

end
end TwistedMerge
