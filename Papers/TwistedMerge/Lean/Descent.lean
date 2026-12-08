import Mathlib.GroupTheory.QuotientGroup.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic

/-! Ordered finite comparison complexes and exact central descent. -/

namespace TwistedMerge
open scoped BigOperators

/-- Only tuples with common comparison data contribute cochain coordinates. -/
structure Comparison (V : Type*) where
  vertices : Set V
  edges : Set (V × V)
  faces : Set (V × V × V)
  tetrahedra : Set (V × V × V × V)
  endpoints : ∀ {i j}, (i, j) ∈ edges → i ∈ vertices ∧ j ∈ vertices
  faceEdges : ∀ {i j k}, (i, j, k) ∈ faces → (j, k) ∈ edges ∧ (i, k) ∈ edges ∧ (i, j) ∈ edges
  tetraFaces : ∀ {i j k l}, (i, j, k, l) ∈ tetrahedra →
    (j, k, l) ∈ faces ∧ (i, k, l) ∈ faces ∧ (i, j, l) ∈ faces ∧ (i, j, k) ∈ faces

namespace Comparison
variable {V A : Type*}

abbrev Edge (K : Comparison V) := ↥K.edges
abbrev Face (K : Comparison V) := ↥K.faces
abbrev Tetrahedron (K : Comparison V) := ↥K.tetrahedra

abbrev C1 (K : Comparison V) (A : Type*) := K.Edge → A
abbrev C2 (K : Comparison V) (A : Type*) := K.Face → A
abbrev C3 (K : Comparison V) (A : Type*) := K.Tetrahedron → A

def delta1 (K : Comparison V) [AddCommGroup A] : K.C1 A →+ K.C2 A where
  toFun b f :=
    let i := f.val.1
    let j := f.val.2.1
    let k := f.val.2.2
    let h := K.faceEdges f.property
    b ⟨(j, k), h.1⟩ - b ⟨(i, k), h.2.1⟩ + b ⟨(i, j), h.2.2⟩
  map_zero' := by ext f; rcases f with ⟨⟨i, j, k⟩, hf⟩; simp
  map_add' x y := by
    funext f
    rcases f with ⟨⟨i, j, k⟩, hf⟩
    change (_ + _) - (_ + _) + (_ + _) = ((_ - _ + _) + (_ - _ + _) : A)
    abel

def delta2 (K : Comparison V) [AddCommGroup A] : K.C2 A →+ K.C3 A where
  toFun c t :=
    let i := t.val.1
    let j := t.val.2.1
    let k := t.val.2.2.1
    let l := t.val.2.2.2
    let h := K.tetraFaces t.property
    c ⟨(j, k, l), h.1⟩ - c ⟨(i, k, l), h.2.1⟩ + c ⟨(i, j, l), h.2.2.1⟩ -
      c ⟨(i, j, k), h.2.2.2⟩
  map_zero' := by ext t; rcases t with ⟨⟨i, j, k, l⟩, ht⟩; simp
  map_add' x y := by
    funext t
    rcases t with ⟨⟨i, j, k, l⟩, ht⟩
    change (_ + _) - (_ + _) + (_ + _) - (_ + _) = ((_ - _ + _ - _) + (_ - _ + _ - _) : A)
    abel

@[simp] theorem delta2_delta1 (K : Comparison V) [AddCommGroup A] (b : K.C1 A) :
    K.delta2 (K.delta1 b) = 0 := by
  funext t
  rcases t with ⟨⟨i, j, k, l⟩, ht⟩
  change (_ - _ + _) - (_ - _ + _) + (_ - _ + _) - (_ - _ + _) = (0 : A)
  abel

def cycles (K : Comparison V) (A : Type*) [AddCommGroup A] : AddSubgroup (K.C2 A) := K.delta2.ker

def boundaries (K : Comparison V) (A : Type*) [AddCommGroup A] : AddSubgroup (K.C2 A) := K.delta1.range

def exactCycles (K : Comparison V) (A : Type*) [AddCommGroup A] : K.C1 A →+ K.cycles A :=
  K.delta1.codRestrict _ (fun b => K.delta2_delta1 b)

def H2 (K : Comparison V) (A : Type*) [AddCommGroup A] := K.cycles A ⧸ (K.exactCycles A).range

instance (K : Comparison V) [AddCommGroup A] : AddCommGroup (K.H2 A) :=
  inferInstanceAs (AddCommGroup (K.cycles A ⧸ (K.exactCycles A).range))

def classOf (K : Comparison V) [AddCommGroup A] (c : K.cycles A) : K.H2 A :=
  QuotientAddGroup.mk' _ c

theorem classOf_eq_zero_iff (K : Comparison V) [AddCommGroup A] (c : K.cycles A) :
    K.classOf c = 0 ↔ (c : K.C2 A) ∈ K.boundaries A := by
  change (c : K.cycles A ⧸ (K.exactCycles A).range) = 0 ↔ (c : K.C2 A) ∈ K.boundaries A
  rw [QuotientAddGroup.eq_zero_iff]
  constructor
  · rintro ⟨b, hb⟩
    exact ⟨b, congrArg Subtype.val hb⟩
  · rintro ⟨b, hb⟩
    exact ⟨b, Subtype.ext hb⟩

/-- A downward-closed availability test frozen before edge fitting. -/
def frozenSimplex [DecidableEq V] (score : Finset V → ℝ) (threshold : ℕ → ℝ)
    (available : Finset V → Prop) (s : Finset V) : Prop :=
  ∀ t ⊆ s, t.Nonempty → threshold (t.card - 1) ≤ score t ∧ available t

theorem frozenSimplex_downward [DecidableEq V] {score : Finset V → ℝ} {threshold : ℕ → ℝ}
    {available : Finset V → Prop} {s t : Finset V} (h : t ⊆ s)
    (availableS : frozenSimplex score threshold available s) : frozenSimplex score threshold available t :=
  fun _ hu hn => availableS _ (hu.trans h) hn

/-- The full Čech tuple complex allows all ordered tuples, including repetitions. -/
def full (V : Type*) : Comparison V where
  vertices := Set.univ
  edges := Set.univ
  faces := Set.univ
  tetrahedra := Set.univ
  endpoints := fun _ => ⟨trivial, trivial⟩
  faceEdges := fun _ => ⟨trivial, trivial, trivial⟩
  tetraFaces := fun _ => ⟨trivial, trivial, trivial, trivial⟩

theorem full_cocycles_exact [AddCommGroup A] (apex : V) (c : (full V).cycles A) :
    (full V).classOf c = 0 := by
  rw [classOf_eq_zero_iff]
  refine ⟨fun e => c.val ⟨(apex, e.val.1, e.val.2), trivial⟩, ?_⟩
  funext f
  rcases f with ⟨⟨i, j, k⟩, hf⟩
  have hc : (full V).delta2 c.val = 0 := c.property
  have ht := congrFun hc (⟨(apex, i, j, k), trivial⟩ : (full V).Tetrahedron)
  change c.val ⟨(i, j, k), trivial⟩ - c.val ⟨(apex, j, k), trivial⟩ +
    c.val ⟨(apex, i, k), trivial⟩ - c.val ⟨(apex, i, j), trivial⟩ = 0 at ht
  change c.val ⟨(apex, j, k), trivial⟩ - c.val ⟨(apex, i, k), trivial⟩ +
    c.val ⟨(apex, i, j), trivial⟩ = c.val ⟨(i, j, k), hf⟩
  rw [← sub_eq_zero]
  rw [show c.val ⟨(apex, j, k), trivial⟩ - c.val ⟨(apex, i, k), trivial⟩ +
    c.val ⟨(apex, i, j), trivial⟩ - c.val ⟨(i, j, k), hf⟩ =
    -(c.val ⟨(i, j, k), trivial⟩ - c.val ⟨(apex, j, k), trivial⟩ +
    c.val ⟨(apex, i, k), trivial⟩ - c.val ⟨(apex, i, j), trivial⟩) by abel, ht, neg_zero]

structure Inclusion (K L : Comparison V) : Prop where
  vertices : K.vertices ⊆ L.vertices
  edges : K.edges ⊆ L.edges
  faces : K.faces ⊆ L.faces
  tetrahedra : K.tetrahedra ⊆ L.tetrahedra

def restrict1 {K L : Comparison V} (h : Inclusion K L) [AddCommGroup A] : L.C1 A →+ K.C1 A where
  toFun b e := b ⟨e, h.edges e.property⟩
  map_zero' := rfl
  map_add' _ _ := rfl

def restrict2 {K L : Comparison V} (h : Inclusion K L) [AddCommGroup A] : L.C2 A →+ K.C2 A where
  toFun c f := c ⟨f, h.faces f.property⟩
  map_zero' := rfl
  map_add' _ _ := rfl

def restrict3 {K L : Comparison V} (h : Inclusion K L) [AddCommGroup A] : L.C3 A →+ K.C3 A where
  toFun a t := a ⟨t, h.tetrahedra t.property⟩
  map_zero' := rfl
  map_add' _ _ := rfl

theorem restrict_delta1 {K L : Comparison V} [AddCommGroup A] (h : Inclusion K L) (b : L.C1 A) :
    restrict2 h (L.delta1 b) = K.delta1 (restrict1 h b) := by
  funext f
  rcases f with ⟨⟨i, j, k⟩, hf⟩
  rfl

theorem restrict_delta2 {K L : Comparison V} [AddCommGroup A] (h : Inclusion K L) (c : L.C2 A) :
    restrict3 h (L.delta2 c) = K.delta2 (restrict2 h c) := by
  funext t
  rcases t with ⟨⟨i, j, k, l⟩, ht⟩
  rfl

def restrictCycle {K L : Comparison V} [AddCommGroup A] (h : Inclusion K L) :
    L.cycles A →+ K.cycles A :=
  ((restrict2 h).comp (L.cycles A).subtype).codRestrict _ (fun c => by
    change K.delta2 (restrict2 h c.val) = 0
    rw [← restrict_delta2, show L.delta2 c.val = 0 from c.property, map_zero])

def restrictH2 {K L : Comparison V} [AddCommGroup A] (h : Inclusion K L) : L.H2 A →+ K.H2 A :=
  QuotientAddGroup.map (L.exactCycles A).range (K.exactCycles A).range (restrictCycle h) (by
    rintro _ ⟨b, rfl⟩
    refine ⟨restrict1 h b, Subtype.ext ?_⟩
    exact (restrict_delta1 h b).symm)

theorem restrict_class {K L : Comparison V} [AddCommGroup A] (h : Inclusion K L) (c : L.cycles A) :
    restrictH2 h (L.classOf c) = K.classOf (restrictCycle h c) := rfl

end Comparison

def fullCoboundary {V A : Type*} [AddCommGroup A] {n : ℕ}
    (c : (Fin (n+1) → V) → A) (simplex : Fin (n+2) → V) : A :=
  ∑ i : Fin (n+2), ((-1 : ℤ) ^ i.val) • c (fun j => simplex (i.succAbove j))

private theorem prepend_drop {V : Type*} {n : ℕ} (a : V) (simplex : Fin (n+2) → V)
    (i : Fin (n+2)) :
    (fun j : Fin (n+2) => (Fin.cons a simplex : Fin (n+3) → V) (i.succ.succAbove j)) =
      (Fin.cons a (fun j => simplex (i.succAbove j)) : Fin (n+2) → V) := by
  funext j
  refine Fin.cases ?_ (fun k => ?_) j
  · simp
  · simp

/-- In every positive degree, insertion of a vertex contracts the full tuple complex. -/
theorem full_positive_degree_exact {V A : Type*} [AddCommGroup A] {n : ℕ} (apex : V)
    (c : (Fin (n+2) → V) → A) (h : ∀ s, fullCoboundary c s = 0) :
    ∃ b : (Fin (n+1) → V) → A, ∀ simplex, fullCoboundary b simplex = c simplex := by
  let b : (Fin (n+1) → V) → A := fun s => c (Fin.cons apex s)
  refine ⟨b, fun simplex => ?_⟩
  have hs := h (Fin.cons apex simplex)
  rw [fullCoboundary, Fin.sum_univ_succ] at hs
  simp only [Fin.val_zero, pow_zero, one_zsmul, Fin.zero_succAbove, Fin.cons_succ] at hs
  simp_rw [prepend_drop, Fin.val_succ, pow_succ, mul_neg_one, neg_zsmul, Finset.sum_neg_distrib] at hs
  have hz : c simplex - fullCoboundary b simplex = 0 := by
    rw [sub_eq_add_neg, fullCoboundary]
    exact hs
  exact (sub_eq_zero.mp hz).symm

/-- Comparison contexts, local models and a transition table, provided on a fixed complex. -/
structure DescentData (V Model Context Transition Coeff : Type*) where
  complex : Comparison V
  localModel : ↥complex.vertices → Model
  edgeContext : complex.Edge → Context
  faceContext : complex.Face → Context
  tetraContext : complex.Tetrahedron → Context
  transition : complex.Edge → Transition
  coefficients : Set Coeff

structure DataRoles (Data : Type*) where
  complexConstruction : Data
  alignment : Data
  certification : Data
  selection : Data
  test : Option Data

section Groups
variable {V G A : Type*} [Group G]

def inverseConsistent (g : V → V → G) : Prop := ∀ i j, g j i = (g i j)⁻¹

def triangle (g : V → V → G) (i j k : V) : G := g i j * g j k * (g i k)⁻¹

def cycleProduct (g : V → V → G) : V → List V → G
  | _, [] => 1
  | i, j :: rest => g i j * cycleProduct g j rest

theorem triangle_loop (g : V → V → G) (h : inverseConsistent g) (i j k : V) :
    triangle g i j k = cycleProduct g i [j, k, i] := by
  simp [triangle, cycleProduct, h i k, mul_assoc]

theorem triangle_factor (g : V → V → G) (i j k : V) :
    g i j * g j k = triangle g i j k * g i k := by
  simp [triangle, mul_assoc]

theorem twisted_tetrahedron (g : V → V → G) (i j k l : V) :
    triangle g i j k * triangle g i k l =
      g i j * triangle g j k l * (g i j)⁻¹ * triangle g i j l := by
  unfold triangle
  group

variable [CommGroup A]

def centralDelta1 (a : V → V → A) (i j k : V) : A := a j k * (a i k)⁻¹ * a i j

def centralDelta2 (c : V → V → V → A) (i j k l : V) : A :=
  c j k l * (c i k l)⁻¹ * c i j l * (c i j k)⁻¹

theorem central_delta1_loop (a : V → V → A) (h : inverseConsistent a) (i j k : V) :
    centralDelta1 a i j k = a i j * a j k * a k i := by
  rw [centralDelta1, h i k]
  ac_rfl

theorem central_tetrahedron (g : V → V → G) (ι : A →* G) (hinj : Function.Injective ι)
    (hcentral : ∀ (x : G) a, Commute x (ι a)) (c : V → V → V → A) (i j k l : V)
    (hijk : triangle g i j k = ι (c i j k)) (hikl : triangle g i k l = ι (c i k l))
    (hjkl : triangle g j k l = ι (c j k l)) (hijl : triangle g i j l = ι (c i j l)) :
    centralDelta2 c i j k l = 1 := by
  have he := twisted_tetrahedron g i j k l
  rw [hijk, hikl, hjkl, hijl, (hcentral (g i j) (c j k l)).eq] at he
  have hex : c i j k * c i k l = c j k l * c i j l := by
    apply hinj
    simp only [map_mul]
    simpa [mul_assoc] using he
  unfold centralDelta2
  calc
    _ = (c j k l * c i j l) * (c i k l)⁻¹ * (c i j k)⁻¹ := by ac_rfl
    _ = 1 := by rw [← hex]; group

def correctEdges (ι : A →* G) (a : V → V → A) (g : V → V → G) (i j : V) : G := ι (a i j) * g i j

theorem corrected_triangle (ι : A →* G) (hcentral : ∀ (x : G) a, Commute x (ι a))
    (a : V → V → A) (g : V → V → G) (i j k : V) :
    triangle (correctEdges ι a g) i j k = ι (centralDelta1 a i j k) * triangle g i j k := by
  have hh := (hcentral (g i j * g j k * (g i k)⁻¹) (a i k)).inv_right
  unfold triangle correctEdges centralDelta1
  rw [mul_inv_rev, map_mul, map_mul, map_inv]
  calc
    _ = (ι (a i j) * ι (a j k)) * (g i j * g j k * (g i k)⁻¹) * (ι (a i k))⁻¹ := by
      simp only [mul_assoc]
      rw [← mul_assoc (g i j) (ι (a j k)), (hcentral (g i j) (a j k)).eq, mul_assoc]
    _ = (ι (a i j) * ι (a j k)) * ((ι (a i k))⁻¹ * (g i j * g j k * (g i k)⁻¹)) := by
      rw [mul_assoc, hh.eq]
    _ = _ := by
      have horder := congrArg ι
        (show a i j * a j k * (a i k)⁻¹ = a j k * (a i k)⁻¹ * a i j by ac_rfl)
      simp only [map_mul, map_inv] at horder
      rw [← mul_assoc, horder]

def strictDescent (g : V → V → G) (faces : Set (V × V × V)) : Prop :=
  ∀ i j k, (i, j, k) ∈ faces → triangle g i j k = 1

theorem central_repair_iff (ι : A →* G) (hinj : Function.Injective ι)
    (hcentral : ∀ (x : G) a, Commute x (ι a)) (a : V → V → A) (g : V → V → G)
    (c : V → V → V → A) (faces : Set (V × V × V))
    (hc : ∀ i j k, (i, j, k) ∈ faces → triangle g i j k = ι (c i j k)) :
    strictDescent (correctEdges ι a g) faces ↔
      ∀ i j k, (i, j, k) ∈ faces → centralDelta1 a i j k = (c i j k)⁻¹ := by
  have h (i j k) (hm : (i, j, k) ∈ faces) :
      triangle (correctEdges ι a g) i j k = 1 ↔ centralDelta1 a i j k = (c i j k)⁻¹ := by
    rw [corrected_triangle ι hcentral, hc i j k hm, ← map_mul, ← map_one ι, hinj.eq_iff]
    exact mul_eq_one_iff_eq_inv
  exact ⟨fun hs i j k hm => (h i j k hm).1 (hs i j k hm), fun hs i j k hm => (h i j k hm).2 (hs i j k hm)⟩

def commutator (a b : G) : G := a * b * a⁻¹ * b⁻¹

theorem commutator_eq_one_iff (a b : G) : commutator a b = 1 ↔ Commute a b := by
  change a * b * a⁻¹ * b⁻¹ = 1 ↔ a * b = b * a
  constructor
  · intro h
    calc
      a * b = (a * b * a⁻¹ * b⁻¹) * (b * a) := by group
      _ = b * a := by rw [h, one_mul]
  · intro h
    rw [h]
    group

end Groups

section Tetrahedral
variable {A : Type*} [AddCommGroup A]

/-- Edges 01, 02, 03, 12, 13, 23 and faces 012, 013, 023, 123. -/
def tetraBoundaryMap (e : Fin 6 → A) : Fin 4 → A :=
  ![e 3 - e 1 + e 0, e 4 - e 2 + e 0, e 5 - e 2 + e 1, e 5 - e 4 + e 3]

def tetraDifferential (c : Fin 4 → A) : A := c 3 - c 2 + c 1 - c 0

theorem tetra_exact_iff_closed (c : Fin 4 → A) :
    (∃ e, tetraBoundaryMap e = c) ↔ tetraDifferential c = 0 := by
  constructor
  · rintro ⟨e, rfl⟩
    simp [tetraDifferential, tetraBoundaryMap]
    abel
  · intro h
    refine ⟨![0, 0, 0, c 0, c 1, c 2], ?_⟩
    funext i
    fin_cases i <;> simp [tetraBoundaryMap]
    rw [← sub_eq_zero]
    rw [show c 2 - c 1 + c 0 - c 3 = -tetraDifferential c by unfold tetraDifferential; abel, h, neg_zero]

def tetraWitness : Fin 4 → ZMod 2 := ![1, 0, 0, 0]

theorem tetra_witness_not_closed : tetraDifferential tetraWitness ≠ 0 := by decide

theorem tetra_witness_not_exact : ¬ ∃ e, tetraBoundaryMap e = tetraWitness :=
  fun h => tetra_witness_not_closed ((tetra_exact_iff_closed _).1 h)

/-- Remove one face by extending the three remaining values to a closed solid. -/
def fillMissingFace (c : Fin 4 → A) (f : Fin 4) : Fin 4 → A :=
  Function.update c f (![c 3 - c 2 + c 1, c 0 - c 3 + c 2, c 3 + c 1 - c 0, c 2 - c 1 + c 0] f)

theorem fillMissingFace_agrees (c : Fin 4 → A) {f i : Fin 4} (hi : i ≠ f) :
    fillMissingFace c f i = c i := by simp [fillMissingFace, hi]

theorem fillMissingFace_closed (c : Fin 4 → A) (f : Fin 4) :
    tetraDifferential (fillMissingFace c f) = 0 := by
  fin_cases f <;> simp [tetraDifferential, fillMissingFace, Function.update] <;> abel

theorem deleting_a_face_kills (c : Fin 4 → A) (f : Fin 4) :
    ∃ e, ∀ i, i ≠ f → tetraBoundaryMap e i = c i := by
  obtain ⟨e, he⟩ := (tetra_exact_iff_closed _).2 (fillMissingFace_closed c f)
  exact ⟨e, fun i hi => by rw [he, fillMissingFace_agrees c hi]⟩

/-- An oriented subdivision keeps the old boundary evaluation if the new pieces sum to it. -/
theorem subdivision_evaluation (old x y z remainder : A) (h : x + y + z = old) :
    remainder + x + y + z = remainder + old := by rw [← h]; abel

end Tetrahedral
end TwistedMerge
