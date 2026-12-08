import Papers.HRMerge.Lean.Core
import Papers.Shared.Lean.Basic
import Mathlib.Analysis.Normed.Module.Basic

/-! Convex merging, deterministic tensor adaptation and the local perturbation bound. -/

namespace HeterogeneousMerge
open scoped BigOperators
noncomputable section

section Interpolation

variable {Small Large : Type*}

def interpolate {W : Type*} [AddCommGroup W] [Module ℝ W] (a b : W) (ratio : ℝ) : W :=
  (1 - ratio) • a + ratio • b

theorem interpolate_anchor {W : Type*} [AddCommGroup W] [Module ℝ W] (a b : W) (ratio : ℝ) :
    interpolate a b ratio = a + ratio • (b - a) := by
  simp only [interpolate, sub_smul, one_smul, smul_sub]
  abel

@[simp] theorem interpolate_zero {W : Type*} [AddCommGroup W] [Module ℝ W] (a b : W) :
    interpolate a b 0 = a := by simp [interpolate]

@[simp] theorem interpolate_one {W : Type*} [AddCommGroup W] [Module ℝ W] (a b : W) :
    interpolate a b 1 = b := by simp [interpolate]

/-- Equations (1), (2) and (7). The larger checkpoint has coefficient λ. -/
def unionMerge [AddCommGroup Large] [Module ℝ Large] (expand : Small → Large)
    (small : Small) (large : Large) (ratio : ℝ) : Large :=
  interpolate (expand small) large ratio

/-- Equations (3), (4) and (8). The truncated checkpoint has coefficient μ. -/
def intersectionMerge [AddCommGroup Small] [Module ℝ Small] (truncate : Large → Small)
    (small : Small) (large : Large) (μ : ℝ) : Small :=
  interpolate small (truncate large) μ

theorem union_anchor [AddCommGroup Large] [Module ℝ Large] (expand : Small → Large)
    (small : Small) (large : Large) (ratio : ℝ) :
    unionMerge expand small large ratio = expand small + ratio • (large - expand small) :=
  interpolate_anchor _ _ _

theorem intersection_anchor [AddCommGroup Small] [Module ℝ Small] (truncate : Large → Small)
    (small : Small) (large : Large) (μ : ℝ) :
    intersectionMerge truncate small large μ = small + μ • (truncate large - small) :=
  interpolate_anchor _ _ _

/-- Equations (5) and (6) return a checkpoint using the minimizing ratio. -/
def selectByLoss {W : Type*} (merge : ℝ → W) (loss : W → ℝ) (grid : List ℝ) : Option ℝ :=
  HRMerge.selectBaseScale (fun ratio => -loss (merge ratio)) grid

theorem selectByLoss_spec {W : Type*} (merge : ℝ → W) (loss : W → ℝ)
    (grid : List ℝ) {ratio : ℝ} (h : selectByLoss merge loss grid = some ratio) :
    ratio ∈ grid ∧ ∀ r ∈ grid, loss (merge ratio) ≤ loss (merge r) := by
  obtain ⟨hm, hb⟩ := HRMerge.selectBaseScale_spec (fun r => -loss (merge r)) grid h
  exact ⟨hm, fun r hr => neg_le_neg_iff.mp (hb r hr)⟩

def selectedCheckpoint {W : Type*} (merge : ℝ → W) (loss : W → ℝ) (grid : List ℝ) : Option W :=
  (selectByLoss merge loss grid).map merge

end Interpolation

def unionGrid : List ℝ := [1/50, 1/25, 24/25, 49/50]
def intersectionGrid : List ℝ := [1/100, 1/50, 3/100, 1/25, 1/20]

def unionStableRegion : Set ℝ := Set.Ioo 0 (1/10) ∪ Set.Ioo (9/10) 1
def unionCollapseRegion : Set ℝ := Set.Ioo (1/10) (9/10)
def intersectionStableRegion : Set ℝ := Set.Ioo 0 (1/10)
def intersectionCollapseRegion : Set ℝ := Set.Ioo (1/10) 1

theorem unionRegions_disjoint : Disjoint unionStableRegion unionCollapseRegion := by
  rw [Set.disjoint_left]
  rintro r (h | h) hc
  · exact (not_lt_of_ge h.2.le) hc.1
  · exact (not_lt_of_ge h.1.le) hc.2

theorem intersectionRegions_disjoint : Disjoint intersectionStableRegion intersectionCollapseRegion := by
  rw [Set.disjoint_left]
  intro r h hc
  exact (not_lt_of_ge h.2.le) hc.1

theorem searchGrids_in_stable_regions :
    (∀ r ∈ unionGrid, r ∈ unionStableRegion) ∧
      (∀ r ∈ intersectionGrid, r ∈ intersectionStableRegion) := by
  constructor
  · intro r hr
    simp only [unionGrid, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl <;> norm_num [unionStableRegion]
  · intro r hr
    simp only [intersectionGrid, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl | rfl <;> norm_num [intersectionStableRegion]

/-- Equation (13). A source slot is mapped by integer division. -/
def slotIndex (source target index : ℕ) : ℕ := index * target / source

private theorem slotIndex_lt {source target : ℕ} (h : source ≤ target) (i : Fin source) :
    slotIndex source target i < target := by
  have hs : 0 < source := Nat.zero_lt_of_lt i.isLt
  have ht : 0 < target := hs.trans_le h
  apply (Nat.div_lt_iff_lt_mul hs).mpr
  rw [Nat.mul_comm target source]
  exact Nat.mul_lt_mul_of_pos_right i.isLt ht

private theorem slotIndex_strict {source target : ℕ} (h : source ≤ target)
    {i j : Fin source} (hij : i < j) : slotIndex source target i < slotIndex source target j := by
  have hs : 0 < source := Nat.zero_lt_of_lt i.isLt
  change (i : ℕ) < (j : ℕ) at hij
  have hstep : (i : ℕ) * target + source ≤ (j : ℕ) * target := by
    calc
      _ ≤ ((i : ℕ) + 1) * target := by rw [Nat.add_mul, Nat.one_mul]; omega
      _ ≤ _ := Nat.mul_le_mul_right _ (by omega)
  change (i : ℕ) * target / source < (j : ℕ) * target / source
  apply Nat.succ_le_iff.mp
  apply (Nat.le_div_iff_mul_le hs).mpr
  rw [Nat.succ_eq_add_one, Nat.add_mul, Nat.one_mul]
  exact (Nat.add_le_add_right (Nat.div_mul_le_self ((i : ℕ) * target) source) _).trans hstep

def slotEmbedding {source target : ℕ} (h : source ≤ target) : Fin source ↪ Fin target where
  toFun i := ⟨slotIndex source target i, slotIndex_lt h i⟩
  inj' := (show StrictMono (fun i : Fin source =>
    (⟨slotIndex source target i, slotIndex_lt h i⟩ : Fin target)) from
    fun _ _ hij => slotIndex_strict h hij).injective

def wholeHeadSlot {source target width : ℕ} (h : source ≤ target) :
    (Fin source × Fin width) ↪ (Fin target × Fin width) where
  toFun i := (slotEmbedding h i.1, i.2)
  inj' := fun _ _ eq => Prod.ext
    ((slotEmbedding h).injective (congrArg Prod.fst eq))
    (congrArg (fun p : Fin target × Fin width => p.2) eq)

/-- Equation (14) with arbitrary semantic row and column embeddings. -/
def expandMatrix {R C R' C' : Type*} (rows : R ↪ R') (cols : C ↪ C')
    (scale : ℝ) (w : R → C → ℝ) (r : R') (c : C') : ℝ := by
  classical
  exact if h : ∃ p : R × C, rows p.1 = r ∧ cols p.2 = c then
    scale * w h.choose.1 h.choose.2 else 0

theorem expandMatrix_copy {R C R' C' : Type*} (rows : R ↪ R') (cols : C ↪ C')
    (scale : ℝ) (w : R → C → ℝ) (r : R) (c : C) :
    expandMatrix rows cols scale w (rows r) (cols c) = scale * w r c := by
  classical
  have h : ∃ p : R × C, rows p.1 = rows r ∧ cols p.2 = cols c := ⟨(r, c), rfl, rfl⟩
  unfold expandMatrix
  rw [dif_pos h, rows.injective h.choose_spec.1, cols.injective h.choose_spec.2]

theorem expandMatrix_zero {R C R' C' : Type*} (rows : R ↪ R') (cols : C ↪ C')
    (scale : ℝ) (w : R → C → ℝ) (r : R') (c : C')
    (h : ¬ ∃ p : R × C, rows p.1 = r ∧ cols p.2 = c) :
    expandMatrix rows cols scale w r c = 0 := by simp [expandMatrix, h]

def widthNormScale (source target : ℕ) : ℝ := Real.sqrt ((source : ℝ) / target)
def attentionScale (headWidth : ℕ) : ℝ := (Real.sqrt headWidth)⁻¹

def scaleSlotVector {I J : Type*} (slots : I ↪ J) (input : I → ℝ) (scale fill : ℝ)
    (j : J) : ℝ := by
  classical
  exact if h : ∃ i, slots i = j then scale * input h.choose else fill

theorem scaleSlotVector_unmapped {I J : Type*} (slots : I ↪ J) (input : I → ℝ)
    (scale fill : ℝ) (j : J) (h : j ∉ Set.range slots) :
    scaleSlotVector slots input scale fill j = fill := by
  change ¬ (∃ i, slots i = j) at h
  simp only [scaleSlotVector, dif_neg h]

def normalizationScales {I J : Type*} (slots : I ↪ J) (input : I → ℝ) (scale : ℝ) : J → ℝ :=
  scaleSlotVector slots input scale 1

def swigluMLP {d f : ℕ} (gate up : Recurrent.Mat f d) (down : Recurrent.Mat d f)
    (x : Recurrent.Vec d) : Recurrent.Vec d :=
  Recurrent.mv down (fun j => Recurrent.silu (Recurrent.mv gate x j) * Recurrent.mv up x j)

@[simp] theorem swigluMLP_zero_down {d f : ℕ} (gate up : Recurrent.Mat f d) (x : Recurrent.Vec d) :
    swigluMLP gate up 0 x = 0 := by
  funext i
  simp [swigluMLP, Recurrent.mv, Recurrent.dot]

def residualBlock {W : Type*} [AddMonoid W] (norm branch : W → W) (h : W) : W :=
  h + branch (norm h)

theorem insertedBlock_identity {W : Type*} [AddMonoid W] (norm : W → W) (h : W) :
    residualBlock norm (fun _ => 0) h = h := by simp [residualBlock]

def layerNorm {d : ℕ} (γ β : Recurrent.Vec d) (ε : ℝ) (h : Recurrent.Vec d) : Recurrent.Vec d :=
  fun i => γ i * ((h i - HRMerge.mean h) / Real.sqrt (HRMerge.populationVariance h + ε)) + β i

def rmsNorm := @Recurrent.rms

/-- Equation (20) for any tensor rank. The fallback handles unmatched entries. -/
def truncatePrefix {axes : Type*} (s t : axes → ℕ)
    (large : (∀ a, Fin (s a)) → ℝ) (fallback : (∀ a, Fin (t a)) → ℝ)
    (i : ∀ a, Fin (t a)) : ℝ := by
  classical
  exact if h : ∀ a, (i a : ℕ) < s a then large (fun a => ⟨i a, h a⟩) else fallback i

theorem truncatePrefix_overlap {axes : Type*} (s t : axes → ℕ)
    (large : (∀ a, Fin (s a)) → ℝ) (fallback : (∀ a, Fin (t a)) → ℝ)
    (i : ∀ a, Fin (t a)) (hi : ∀ a, (i a : ℕ) < min (s a) (t a)) :
    truncatePrefix s t large fallback i = large (fun a => ⟨i a, (hi a).trans_le (min_le_left _ _)⟩) := by
  unfold truncatePrefix
  rw [dif_pos (fun a => (hi a).trans_le (min_le_left _ _))]

def matchedNoise {W : Type*} [Norm W] [SMul ℝ W] (reference noise : W) : W :=
  (‖reference‖ / ‖noise‖) • noise

def targetOnlyScaling {W : Type*} [SMul ℝ W] (factor : ℝ) (target : W) : W := factor • target

/-- Norm form of (22) under a local Lipschitz bound at the small anchor. -/
theorem intersection_lipschitz {W V : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W]
    [NormedAddCommGroup V] (f : W → V) (neighborhood : Set W)
    (small truncated : W) {μ L : ℝ} (hμ : 0 ≤ μ)
    (hNear : interpolate small truncated μ ∈ neighborhood)
    (hLip : ∀ x ∈ neighborhood, ‖f x - f small‖ ≤ L * ‖x - small‖) :
    ‖f (interpolate small truncated μ) - f small‖ ≤ μ * L * ‖truncated - small‖ := by
  have h := hLip _ hNear
  rw [interpolate_anchor]
  rwa [interpolate_anchor, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg hμ,
    mul_left_comm L μ, ← mul_assoc] at h

end
end HeterogeneousMerge
