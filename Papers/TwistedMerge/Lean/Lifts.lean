import Papers.TwistedMerge.Lean.Descent
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.NumberTheory.FrobeniusNumber
import Mathlib.RingTheory.RootsOfUnity.PrimitiveRoots

/-! Classical and projective ranks, and explicit clock–shift calculations. -/

namespace TwistedMerge
open Matrix
open scoped BigOperators
noncomputable section

def period {A : Type*} [AddGroup A] (c : A) : ℕ := addOrderOf c

def rankIndex (ranks : Set ℕ) : ℕ := Nat.setGcd {r | 0 < r ∧ r ∈ ranks}

/-- The two standard arithmetic properties of a classical Brauer class over a field. -/
def classicalPeriodIndexRelation (per ind : ℕ) : Prop :=
  per ∣ ind ∧ ∀ p : ℕ, Nat.Prime p → (p ∣ per ↔ p ∣ ind)

theorem index_divides_realized {ranks : Set ℕ} {r : ℕ} (h : 0 < r) (hr : r ∈ ranks) :
    rankIndex ranks ∣ r := Nat.setGcd_dvd_of_mem ⟨h, hr⟩

theorem index_eq_minimal_realized {ranks : Set ℕ} {n : ℕ} (h : 0 < n) (hn : n ∈ ranks)
    (hall : ∀ r ∈ ranks, 0 < r → n ∣ r) : rankIndex ranks = n :=
  Nat.dvd_antisymm (index_divides_realized h hn)
    (Nat.dvd_setGcd_iff.mpr fun r hr => hall r hr.2 hr.1)

theorem index_multiples_realized (ranks : Set ℕ)
    (hbase : rankIndex ranks ∈ ranks) (hadd : ∀ x ∈ ranks, ∀ y ∈ ranks, x + y ∈ ranks) :
    ∀ q : ℕ, 0 < q → q * rankIndex ranks ∈ ranks := by
  intro q hq
  induction q with
  | zero => omega
  | succ q ih =>
    by_cases hz : q = 0
    · simpa [hz] using hbase
    · rw [Nat.succ_mul]
      exact hadd _ (ih (Nat.pos_of_ne_zero hz)) _ hbase

def testedLiftThreshold (ranks : Finset ℕ) (passes : ℕ → Prop) : Option ℕ := by
  classical
  exact ((ranks.filter fun r => 0 < r ∧ passes r).toList).argmax (fun r => -(r : ℤ))

inductive RankGate
  | exactIndex (index : ℕ)
  | necessaryLowerBound (bound : ℕ)
  deriving DecidableEq, Repr

def rankAdmissible (certificate : Option RankGate) (r : ℕ) : Bool :=
  if r = 0 then false else
  match certificate with
  | none => false
  | some (.exactIndex n) => decide (n ∣ r)
  | some (.necessaryLowerBound bound) => decide (bound ≤ r)

theorem clock_shift_divisibility {K : Type*} [Field K] {d r : ℕ} {ζ : K}
    (root : IsPrimitiveRoot ζ d) (a b : Matrix (Fin r) (Fin r) K)
    (ha : a.det ≠ 0) (hb : b.det ≠ 0) (h : a * b = ζ • (b * a)) : d ∣ r := by
  apply root.dvd_of_pow_eq_one
  have he := congrArg Matrix.det h
  simp only [Matrix.det_mul, Matrix.det_smul, Fintype.card_fin] at he
  apply mul_right_cancel₀ (mul_ne_zero hb ha)
  calc
    ζ ^ r * (b.det * a.det) = a.det * b.det := he.symm
    _ = 1 * (b.det * a.det) := by ring

/-- An additive character of Z/d valued in the multiplicative coefficient group. -/
structure PhaseCharacter (d : ℕ) (A : Type*) [CommGroup A] where
  phase : ZMod d → A
  phase_zero : phase 0 = 1
  phase_add : ∀ x y, phase (x + y) = phase x * phase y

namespace PhaseCharacter
variable {d : ℕ} {A : Type*} [CommGroup A] (χ : PhaseCharacter d A)

@[simp] theorem map_zero : χ.phase 0 = 1 := χ.phase_zero

theorem map_sub (x y : ZMod d) : χ.phase (x - y) = χ.phase x * (χ.phase y)⁻¹ := by
  have h := χ.phase_add (x - y) y
  rw [sub_add_cancel] at h
  rw [h]
  group

theorem map_nsmul (n : ℕ) (x : ZMod d) : χ.phase (n • x) = χ.phase x ^ n := by
  induction n with
  | zero => simp
  | succ n ih => rw [succ_nsmul, χ.phase_add, ih, pow_succ]

theorem pow_modulus (x : ZMod d) : χ.phase x ^ d = 1 := by
  rw [← χ.map_nsmul, nsmul_eq_mul, ZMod.natCast_self, zero_mul, χ.map_zero]

theorem eq_zero_of_phase_eq_one [NeZero d] (hroot : IsPrimitiveRoot (χ.phase 1) d)
    (x : ZMod d) (hx : χ.phase x = 1) : x = 0 := by
  have hpow : χ.phase 1 ^ x.val = 1 := by
    rw [← χ.map_nsmul, nsmul_one, ZMod.natCast_zmod_val, hx]
  have hdvd := hroot.dvd_of_pow_eq_one x.val hpow
  by_contra hn
  exact (not_le_of_gt x.val_lt) (Nat.le_of_dvd (Nat.pos_of_ne_zero
    (fun hz => hn ((ZMod.val_eq_zero x).mp hz))) hdvd)

end PhaseCharacter

abbrev HeisenbergCoordinates (d m : ℕ) := Fin m → ZMod d
abbrev HeisenbergGroup (d m : ℕ) := HeisenbergCoordinates d m × HeisenbergCoordinates d m

def residueDot {d m : ℕ} (y x : HeisenbergCoordinates d m) : ZMod d := ∑ i, y i * x i

theorem residueDot_add_left {d m : ℕ} (y z x : HeisenbergCoordinates d m) :
    residueDot (y + z) x = residueDot y x + residueDot z x := by
  simp [residueDot, add_mul, Finset.sum_add_distrib]

theorem residueDot_add_right {d m : ℕ} (y x z : HeisenbergCoordinates d m) :
    residueDot y (x + z) = residueDot y x + residueDot y z := by
  simp [residueDot, mul_add, Finset.sum_add_distrib]

def heisenbergMultiplier {d m : ℕ} {A : Type*} [CommGroup A] (χ : PhaseCharacter d A)
    (u v : HeisenbergGroup d m) : A := χ.phase (residueDot u.2 v.1)

def normalizedMultiplier {Γ A : Type*} [AddGroup Γ] [CommGroup A] (α : Γ → Γ → A) : Prop :=
  (∀ a, α 0 a = 1 ∧ α a 0 = 1) ∧ ∀ a b c, α a b * α (a + b) c = α b c * α a (b + c)

theorem heisenberg_multiplier_cocycle {d m : ℕ} {A : Type*} [CommGroup A] (χ : PhaseCharacter d A) :
    normalizedMultiplier (heisenbergMultiplier (m := m) χ) := by
  constructor
  · intro a
    simp [heisenbergMultiplier, residueDot]
  · intro a b c
    simp only [heisenbergMultiplier, Prod.snd_add, Prod.fst_add, residueDot_add_left, residueDot_add_right,
      χ.phase_add]
    ac_rfl

def multiplierCommutator {Γ A : Type*} [CommGroup A] (α : Γ → Γ → A) (u v : Γ) : A :=
  α u v * (α v u)⁻¹

theorem heisenberg_commutator {d m : ℕ} {A : Type*} [CommGroup A] (χ : PhaseCharacter d A)
    (u v : HeisenbergGroup d m) :
    multiplierCommutator (heisenbergMultiplier χ) u v =
      χ.phase (residueDot u.2 v.1 - residueDot v.2 u.1) := by
  rw [χ.map_sub]
  rfl

def multiplierCoboundary {Γ A : Type*} [AddGroup Γ] [CommGroup A] (b : Γ → A) (u v : Γ) : A :=
  b u * b v * (b (u + v))⁻¹

def trivialPower {Γ A : Type*} [AddGroup Γ] [CommGroup A] (α : Γ → Γ → A) (n : ℕ) : Prop :=
  ∃ b, ∀ u v, α u v ^ n = multiplierCoboundary b u v

theorem coboundary_symmetric {Γ A : Type*} [AddCommGroup Γ] [CommGroup A] (b : Γ → A) (u v : Γ) :
    multiplierCoboundary b u v = multiplierCoboundary b v u := by
  rw [multiplierCoboundary, multiplierCoboundary, add_comm u v, mul_comm (b u) (b v)]

theorem residueDot_single_left {d m : ℕ} (i : Fin m) (x : HeisenbergCoordinates d m) :
    residueDot (Pi.single i 1) x = x i := by
  unfold residueDot
  rw [Finset.sum_eq_single i]
  · simp
  · intro j _ hj
    simp [Pi.single_eq_of_ne hj]
  · simp

theorem residueDot_single_right {d m : ℕ} (i : Fin m) (x : HeisenbergCoordinates d m) :
    residueDot x (Pi.single i 1) = x i := by
  have hc : residueDot x (Pi.single i 1) = residueDot (Pi.single i 1) x := by
    unfold residueDot
    exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  rw [hc, residueDot_single_left]

theorem heisenberg_commutator_nondegenerate {d m : ℕ} [NeZero d] {A : Type*} [CommGroup A]
    (χ : PhaseCharacter d A) (hroot : IsPrimitiveRoot (χ.phase 1) d)
    (x : HeisenbergGroup d m) (h : ∀ y, multiplierCommutator (heisenbergMultiplier χ) x y = 1) :
    x = 0 := by
  apply Prod.ext
  · funext i
    have h₀ := h (0, Pi.single i 1)
    rw [heisenberg_commutator] at h₀
    change χ.phase (residueDot x.2 0 - residueDot (Pi.single i 1) x.1) = 1 at h₀
    have hz : residueDot x.2 0 = 0 := by simp [residueDot]
    rw [hz, residueDot_single_left, zero_sub] at h₀
    exact neg_eq_zero.mp (χ.eq_zero_of_phase_eq_one hroot _ h₀)
  · funext i
    have h₀ := h (Pi.single i 1, 0)
    rw [heisenberg_commutator] at h₀
    change χ.phase (residueDot x.2 (Pi.single i 1) - residueDot 0 x.1) = 1 at h₀
    have hz : residueDot 0 x.1 = 0 := by simp [residueDot]
    rw [hz, residueDot_single_right, sub_zero] at h₀
    exact χ.eq_zero_of_phase_eq_one hroot _ h₀
theorem heisenberg_period {d m : ℕ} {A : Type*} [CommGroup A] (χ : PhaseCharacter d A)
    (i : Fin m) (hd : 0 < d) (hroot : IsPrimitiveRoot (χ.phase 1) d) :
    IsLeast {n : ℕ | 0 < n ∧ trivialPower (heisenbergMultiplier (m := m) χ) n} d := by
  refine ⟨⟨hd, ?_⟩, ?_⟩
  · refine ⟨fun _ => 1, fun u v => ?_⟩
    simp [heisenbergMultiplier, χ.pow_modulus, multiplierCoboundary]
  · rintro n ⟨hn, b, hb⟩
    let e : HeisenbergCoordinates d m := Pi.single i 1
    let u : HeisenbergGroup d m := (0, e)
    let v : HeisenbergGroup d m := (e, 0)
    have hdiff := (hb u v).trans ((coboundary_symmetric b u v).trans (hb v u).symm)
    have hu : heisenbergMultiplier χ u v = χ.phase 1 := by
      unfold heisenbergMultiplier u v e
      simp [residueDot_single_left]
    have hv : heisenbergMultiplier χ v u = 1 := by simp [heisenbergMultiplier, v, u, residueDot]
    rw [hu, hv, one_pow] at hdiff
    exact Nat.le_of_dvd hn (hroot.dvd_of_pow_eq_one n hdiff)

/-- A rank d^m realization on one copy of the regular coordinate space. -/
def heisenbergOperator {d m : ℕ} {K : Type*} [Field K] (χ : PhaseCharacter d Kˣ)
    (v : HeisenbergGroup d m) (f : HeisenbergCoordinates d m → K) (t : HeisenbergCoordinates d m) : K :=
  (χ.phase (residueDot v.2 (t - v.1)) : Kˣ) * f (t - v.1)

theorem heisenberg_operator_product {d m : ℕ} {K : Type*} [Field K] (χ : PhaseCharacter d Kˣ)
    (u v : HeisenbergGroup d m) (f : HeisenbergCoordinates d m → K) (t : HeisenbergCoordinates d m) :
    heisenbergOperator χ u (heisenbergOperator χ v f) t =
      (heisenbergMultiplier χ u v : Kˣ) * heisenbergOperator χ (u + v) f t := by
  have hx : t - u.1 - v.1 = t - (u.1 + v.1) := by abel
  have hp : residueDot u.2 (t - u.1) + residueDot v.2 (t - (u.1 + v.1)) =
      residueDot u.2 v.1 + residueDot (u.2 + v.2) (t - (u.1 + v.1)) := by
    have hh : t - u.1 = v.1 + (t - (u.1 + v.1)) := by abel
    conv_lhs => rw [hh]
    rw [residueDot_add_right, residueDot_add_left]
    abel
  simp only [heisenbergOperator, heisenbergMultiplier, Prod.fst_add, Prod.snd_add, hx, ← mul_assoc,
    ← Units.val_mul, ← χ.phase_add, hp]

theorem heisenberg_representation_rank {d m : ℕ} [NeZero d] (K : Type*) [Field K] :
    Module.finrank K (HeisenbergCoordinates d m → K) = d ^ m := by
  simp [HeisenbergCoordinates]

section Fourier
variable {d m : ℕ} [NeZero d] {K : Type*} [Field K]
local notation "U" => HeisenbergCoordinates d m

def phaseScalar (χ : PhaseCharacter d Kˣ) (z : ZMod d) : K := (χ.phase z : Kˣ)

omit [NeZero d] in
theorem phaseScalar_add (χ : PhaseCharacter d Kˣ) (a b : ZMod d) :
    phaseScalar χ (a+b) = phaseScalar χ a * phaseScalar χ b := by
  simp only [phaseScalar, χ.phase_add, Units.val_mul]

def phaseSum (χ : PhaseCharacter d Kˣ) (u : U) : K :=
  ∑ y : U, phaseScalar χ (residueDot y u)

theorem phase_sum_orthogonality (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (u : U) :
    phaseSum χ u = if u = 0 then (Fintype.card U : K) else 0 := by
  classical
  by_cases hu : u = 0
  · subst u
    simp [phaseSum, phaseScalar, residueDot]
  · obtain ⟨i, hi⟩ : ∃ i, u i ≠ 0 := by
      by_contra hf
      push Not at hf
      exact hu (funext hf)
    let e : U := Pi.single i 1
    have hne : phaseScalar χ (residueDot e u) ≠ 1 := by
      intro h
      have hunit : χ.phase (residueDot e u) = 1 := Units.ext h
      exact hi (by simpa [e, residueDot_single_left] using χ.eq_zero_of_phase_eq_one root _ hunit)
    have hprod : phaseScalar χ (residueDot e u) * phaseSum χ u = phaseSum χ u := by
      unfold phaseSum
      rw [Finset.mul_sum]
      simp only [← phaseScalar_add, ← residueDot_add_left]
      exact Equiv.sum_comp (Equiv.addLeft e) (fun y => phaseScalar χ (residueDot y u))
    have hz : (1 - phaseScalar χ (residueDot e u)) * phaseSum χ u = 0 := by
      rw [sub_mul, one_mul, hprod, sub_self]
    rw [if_neg hu]
    exact (mul_eq_zero.mp hz).resolve_left (sub_ne_zero.mpr hne.symm)

def weylMatrix (χ : PhaseCharacter d Kˣ) (v : HeisenbergGroup d m) : Matrix U U K :=
  fun t s => if s = t - v.1 then phaseScalar χ (residueDot v.2 s) else 0

theorem weylMatrix_apply_vector (χ : PhaseCharacter d Kˣ) (v : HeisenbergGroup d m) (f : U → K) :
    weylMatrix χ v *ᵥ f = heisenbergOperator χ v f := by
  classical
  funext t
  simp only [Matrix.mulVec, dotProduct, weylMatrix, heisenbergOperator]
  rw [Finset.sum_eq_single (t - v.1)]
  · simp [phaseScalar]
  · intro j _ hj
    simp [hj]
  · simp

theorem weylMatrix_product (χ : PhaseCharacter d Kˣ) (u v : HeisenbergGroup d m) :
    weylMatrix χ u * weylMatrix χ v =
      phaseScalar χ (residueDot u.2 v.1) • weylMatrix χ (u+v) := by
  classical
  ext i j
  have h (f : U → K) : (weylMatrix χ u * weylMatrix χ v) *ᵥ f =
      (phaseScalar χ (residueDot u.2 v.1) • weylMatrix χ (u+v)) *ᵥ f := by
    rw [← Matrix.mulVec_mulVec, Matrix.smul_mulVec, weylMatrix_apply_vector, weylMatrix_apply_vector,
      weylMatrix_apply_vector]
    funext t
    exact heisenberg_operator_product χ u v f t
  simpa only [Matrix.mulVec_single_one, Matrix.col, Matrix.transpose_apply] using
    congrFun (h (Pi.single j 1)) i

def weylUnitExpansion (χ : PhaseCharacter d Kˣ) (a b : U) : Matrix U U K :=
  (Fintype.card U : K)⁻¹ • ∑ y : U, phaseScalar χ (-residueDot y b) • weylMatrix χ (a-b, y)

theorem weyl_expansion_is_matrix_unit (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) (a b : U) :
    weylUnitExpansion χ a b = Matrix.single a b 1 := by
  classical
  have hN : (Fintype.card U : K) ≠ 0 := by simpa [HeisenbergCoordinates] using pow_ne_zero m hd
  ext t s
  simp only [weylUnitExpansion, Matrix.smul_apply, Matrix.sum_apply, smul_eq_mul, weylMatrix]
  by_cases hs : s = t - (a-b)
  · simp only [if_pos hs]
    have hdot (y : U) : -residueDot y b + residueDot y s = residueDot y (s-b) := by
      have h := residueDot_add_right y (s-b) b
      rw [sub_add_cancel] at h
      rw [h]
      abel
    simp only [← phaseScalar_add, hdot]
    change (Fintype.card U : K)⁻¹ * phaseSum χ (s-b) = Matrix.single a b 1 t s
    rw [phase_sum_orthogonality χ root]
    by_cases ht : a = t
    · subst t
      have hsb : s = b := by rw [hs]; abel
      rw [hsb, sub_self, if_pos rfl, inv_mul_cancel₀ hN, Matrix.single_apply_same]
    · have hsb : s-b ≠ 0 := by
        intro he
        apply ht
        have hs' := congrArg (fun x : U => x + (a-b)) hs
        rw [sub_eq_zero.mp he, sub_add_cancel] at hs'
        exact (show b + (a-b) = a by abel).symm.trans hs'
      rw [if_neg hsb, mul_zero, Matrix.single_apply_of_row_ne ht]
  · simp only [if_neg hs, mul_zero, Finset.sum_const_zero]
    rw [Matrix.single_apply_of_ne]
    rintro ⟨rfl, rfl⟩
    exact hs (by abel)

def weylLinear (χ : PhaseCharacter d Kˣ) : (HeisenbergGroup d m → K) →ₗ[K] Matrix U U K where
  toFun f := ∑ v, f v • weylMatrix χ v
  map_add' f g := by
    change (∑ v, (f v + g v) • weylMatrix χ v) = _
    simp only [add_smul, Finset.sum_add_distrib]
  map_smul' a f := by
    change (∑ v, (a * f v) • weylMatrix χ v) = a • ∑ v, f v • weylMatrix χ v
    simp only [mul_smul, Finset.smul_sum]

theorem weyl_linear_surjective (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) :
    Function.Surjective (weylLinear (m := m) χ) := by
  classical
  let map := weylLinear (m := m) χ
  have hunit (a b : U) : Matrix.single a b 1 ∈ map.range := by
    let f : HeisenbergGroup d m → K := fun v =>
      if v.1 = a-b then (Fintype.card U : K)⁻¹ * phaseScalar χ (-residueDot v.2 b) else 0
    refine ⟨f, ?_⟩
    rw [← weyl_expansion_is_matrix_unit χ root hd a b]
    change (∑ v, f v • weylMatrix χ v) = _
    rw [Fintype.sum_prod_type, Finset.sum_eq_single (a-b)]
    · simp [f, weylUnitExpansion, mul_smul, Finset.smul_sum]
    · intro v _ hv
      simp [f, hv]
    · simp
  intro M
  change M ∈ map.range
  rw [Matrix.matrix_eq_sum_single M]
  apply Submodule.sum_mem
  intro i _
  apply Submodule.sum_mem
  intro j _
  simpa [Matrix.smul_single, smul_eq_mul] using map.range.smul_mem (M i j) (hunit i j)

theorem weyl_finranks_equal :
    Module.finrank K (HeisenbergGroup d m → K) = Module.finrank K (Matrix U U K) := by
  change _ = Module.finrank K (U → U → K)
  rw [Module.finrank_pi, Module.finrank_pi_fintype]
  simp

def weylEquivalence (χ : PhaseCharacter d Kˣ) (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) :
    (HeisenbergGroup d m → K) ≃ₗ[K] Matrix U U K :=
  LinearEquiv.ofBijective (weylLinear χ)
    ⟨(LinearMap.injective_iff_surjective_of_finrank_eq_finrank weyl_finranks_equal).mpr
        (weyl_linear_surjective χ root hd), weyl_linear_surjective χ root hd⟩

end Fourier

section TwistedAlgebra
variable {Γ K R : Type*} [Fintype Γ] [AddCommGroup Γ] [Field K] [Ring R] [Algebra K R]

def twistedConvolution (α : Γ → Γ → K) (f g : Γ → K) (w : Γ) : K :=
  ∑ u, f u * g (w-u) * α u (w-u)

def projectiveEvaluation (ρ : Γ → R) : (Γ → K) →ₗ[K] R where
  toFun f := ∑ v, f v • ρ v
  map_add' f g := by
    change (∑ v, (f v + g v) • ρ v) = _
    simp only [add_smul, Finset.sum_add_distrib]
  map_smul' a f := by
    change (∑ v, (a * f v) • ρ v) = a • ∑ v, f v • ρ v
    simp only [mul_smul, Finset.smul_sum]

theorem projective_evaluation_product (α : Γ → Γ → K) (ρ : Γ → R)
    (hρ : ∀ u v, ρ u * ρ v = α u v • ρ (u+v)) (f g : Γ → K) :
    projectiveEvaluation ρ (twistedConvolution α f g) =
      projectiveEvaluation ρ f * projectiveEvaluation ρ g := by
  change (∑ w, (∑ u, f u * g (w-u) * α u (w-u)) • ρ w) =
    (∑ u, f u • ρ u) * (∑ v, g v • ρ v)
  calc
    _ = ∑ w, ∑ u, (f u * g (w-u) * α u (w-u)) • ρ w := by simp only [Finset.sum_smul]
    _ = ∑ u, ∑ w, (f u * g (w-u) * α u (w-u)) • ρ w := Finset.sum_comm
    _ = ∑ u, ∑ v, (f u * g v * α u v) • ρ (u+v) := by
      refine Finset.sum_congr rfl fun u _ => ?_
      have he := Equiv.sum_comp (Equiv.addLeft u) (fun w : Γ => (f u * g (w-u) * α u (w-u)) • ρ w)
      change (∑ v, (f u * g (u+v-u) * α u (u+v-u)) • ρ (u+v)) = _ at he
      simpa only [add_sub_cancel_left] using he.symm
    _ = _ := by
      rw [Finset.sum_mul]
      simp only [Finset.mul_sum]
      refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v _ => ?_
      rw [smul_mul_assoc, mul_smul_comm, hρ, smul_smul, smul_smul, mul_assoc]

theorem projective_evaluation_one [DecidableEq Γ] (ρ : Γ → R) (hρ : ρ 0 = 1) :
    projectiveEvaluation (K := K) ρ (Pi.single 0 1) = 1 := by
  change (∑ v, (Pi.single (0 : Γ) 1 : Γ → K) v • ρ v) = 1
  rw [Finset.sum_eq_single 0]
  · simp [hρ]
  · intro j _ hj
    simp [Pi.single_eq_of_ne hj]
  · simp

end TwistedAlgebra

section WeylAlgebra
variable {d m : ℕ} [NeZero d] {K : Type*} [Field K]
local notation "U" => HeisenbergCoordinates d m

def weylMultiplier (χ : PhaseCharacter d Kˣ) (u v : HeisenbergGroup d m) : K :=
  phaseScalar χ (residueDot u.2 v.1)

omit [NeZero d] in
theorem weylMatrix_zero (χ : PhaseCharacter d Kˣ) :
    weylMatrix (m := m) χ 0 = 1 := by
  classical
  ext i j
  simp [weylMatrix, phaseScalar, residueDot, Matrix.one_apply, eq_comm]

theorem weyl_equivalence_product (χ : PhaseCharacter d Kˣ) (root : IsPrimitiveRoot (χ.phase 1) d)
    (hd : (d : K) ≠ 0) (f g : HeisenbergGroup d m → K) :
    weylEquivalence χ root hd (twistedConvolution (weylMultiplier χ) f g) =
      weylEquivalence χ root hd f * weylEquivalence χ root hd g :=
  projective_evaluation_product (weylMultiplier χ) (weylMatrix χ) (weylMatrix_product χ) f g

def extendProjective {R : Type*} [Ring R] [Algebra K R] (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) (ρ : HeisenbergGroup d m → R) :
    Matrix U U K →ₗ[K] R :=
  (projectiveEvaluation ρ).comp (weylEquivalence χ root hd).symm.toLinearMap

theorem extendProjective_mul {R : Type*} [Ring R] [Algebra K R] (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) (ρ : HeisenbergGroup d m → R)
    (hρ : ∀ u v, ρ u * ρ v = weylMultiplier χ u v • ρ (u+v)) (a b : Matrix U U K) :
    extendProjective χ root hd ρ (a*b) = extendProjective χ root hd ρ a * extendProjective χ root hd ρ b := by
  let e := weylEquivalence (m := m) χ root hd
  have hp : e.symm (a*b) = twistedConvolution (weylMultiplier χ) (e.symm a) (e.symm b) := by
    apply e.injective
    rw [e.apply_symm_apply]
    change a*b = weylEquivalence χ root hd (twistedConvolution (weylMultiplier χ) (e.symm a) (e.symm b))
    rw [weyl_equivalence_product]
    exact congrArg₂ (· * ·) (e.apply_symm_apply a).symm (e.apply_symm_apply b).symm
  change projectiveEvaluation ρ (e.symm (a*b)) =
    projectiveEvaluation ρ (e.symm a) * projectiveEvaluation ρ (e.symm b)
  rw [hp, projective_evaluation_product _ _ hρ]

theorem extendProjective_one {R : Type*} [Ring R] [Algebra K R] (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) (ρ : HeisenbergGroup d m → R)
    (hρ : ρ 0 = 1) : extendProjective χ root hd ρ 1 = 1 := by
  classical
  let e := weylEquivalence (m := m) χ root hd
  have hunit : e (Pi.single 0 1) = 1 :=
    projective_evaluation_one (weylMatrix χ) (weylMatrix_zero χ)
  change projectiveEvaluation ρ (e.symm 1) = 1
  rw [← hunit, e.symm_apply_apply]
  exact projective_evaluation_one ρ hρ

end WeylAlgebra

/-- Matrix-unit relations for the standard block decomposition in the index proof. -/
structure MatrixUnits (ι K W : Type*) [Fintype ι] [DecidableEq ι] [Field K]
    [AddCommGroup W] [Module K W] where
  unit : ι → ι → Module.End K W
  mul_unit : ∀ i j k l, unit i j * unit k l = if j = k then unit i l else 0
  sum_diagonal : ∑ i, unit i i = 1

namespace MatrixUnits
variable {ι K W : Type*} [Fintype ι] [DecidableEq ι] [Field K] [AddCommGroup W] [Module K W]

private theorem end_mul_apply (f g : Module.End K W) (x : W) : (f * g) x = f (g x) := rfl

def coordinates (e : MatrixUnits ι K W) (b : ι) :
    W ≃ₗ[K] (ι → (e.unit b b).range) where
  toFun w i := ⟨e.unit b i w, ⟨e.unit b i w, by
    rw [← end_mul_apply, e.mul_unit, if_pos rfl]⟩⟩
  invFun x := ∑ i, e.unit i b (x i)
  left_inv w := by
    change (∑ i, e.unit i b (e.unit b i w)) = w
    calc
      _ = ∑ i, e.unit i i w := Finset.sum_congr rfl fun i _ => by
        rw [← end_mul_apply, e.mul_unit, if_pos rfl]
      _ = (∑ i, e.unit i i) w := by simp
      _ = _ := by rw [e.sum_diagonal]; rfl
  right_inv x := by
    funext j
    apply Subtype.ext
    have hfix : e.unit b b (x j) = x j := by
      obtain ⟨w, hw⟩ := (x j).property
      rw [← hw, ← end_mul_apply, e.mul_unit, if_pos rfl]
    change e.unit b j (∑ i, e.unit i b (x i)) = x j
    rw [map_sum]
    rw [Finset.sum_eq_single j]
    · rw [← end_mul_apply, e.mul_unit, if_pos rfl, hfix]
    · intro i _ hi
      rw [← end_mul_apply, e.mul_unit, if_neg (Ne.symm hi)]
      rfl
    · simp
  map_add' x y := by
    funext i
    apply Subtype.ext
    exact map_add (e.unit b i) x y
  map_smul' a x := by
    funext i
    apply Subtype.ext
    exact map_smul (e.unit b i) a x

theorem block_dimension (e : MatrixUnits ι K W) [FiniteDimensional K W] (b : ι) :
    Module.finrank K W = Fintype.card ι * Module.finrank K (e.unit b b).range := by
  rw [(e.coordinates b).finrank_eq, Module.finrank_pi_fintype, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rfl

end MatrixUnits

section ProjectiveRanks
variable {d m : ℕ} [NeZero d] {K W : Type*} [Field K] [AddCommGroup W] [Module K W]
local notation "U" => HeisenbergCoordinates d m

def projectiveMatrixUnits (χ : PhaseCharacter d Kˣ) (root : IsPrimitiveRoot (χ.phase 1) d)
    (hd : (d : K) ≠ 0) (ρ : HeisenbergGroup d m → Module.End K W)
    (h₁ : ρ 0 = 1) (hmul : ∀ u v, ρ u * ρ v = weylMultiplier χ u v • ρ (u+v)) :
    MatrixUnits U K W where
  unit i j := extendProjective χ root hd ρ (Matrix.single i j 1)
  mul_unit i j k l := by
    rw [← extendProjective_mul χ root hd ρ hmul]
    split
    · rename_i h
      subst k
      simp
    · rename_i h
      simp [h]
  sum_diagonal := by
    rw [← map_sum, Matrix.sum_single_one, extendProjective_one χ root hd ρ h₁]

theorem heisenberg_rank_divisible [FiniteDimensional K W] (χ : PhaseCharacter d Kˣ)
    (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0)
    (ρ : HeisenbergGroup d m → Module.End K W) (h₁ : ρ 0 = 1)
    (hmul : ∀ u v, ρ u * ρ v = weylMultiplier χ u v • ρ (u+v)) :
    d ^ m ∣ Module.finrank K W := by
  let units := projectiveMatrixUnits χ root hd ρ h₁ hmul
  exact ⟨_, by simpa [HeisenbergCoordinates] using units.block_dimension (0 : U)⟩

end ProjectiveRanks

def realizedProjectiveRanks {d m : ℕ} {K : Type*} [Field K] (χ : PhaseCharacter d Kˣ) : Set ℕ := by
  classical
  exact {r | ∃ (I : Type) (finite : Fintype I), letI := finite
    r = Fintype.card I ∧ 0 < r ∧ ∃ ρ : HeisenbergGroup d m → Matrix I I K,
      ρ 0 = 1 ∧ ∀ u v, ρ u * ρ v = weylMultiplier χ u v • ρ (u+v)}

theorem heisenberg_projective_index {d m : ℕ} [NeZero d] {K : Type*} [Field K]
    (χ : PhaseCharacter d Kˣ) (root : IsPrimitiveRoot (χ.phase 1) d) (hd : (d : K) ≠ 0) :
    rankIndex (realizedProjectiveRanks (m := m) χ) = d ^ m := by
  classical
  have hpos : 0 < d ^ m := pow_pos (Nat.pos_of_ne_zero (NeZero.ne d)) _
  apply index_eq_minimal_realized hpos
  · refine ⟨HeisenbergCoordinates d m, inferInstance, ?_, hpos, weylMatrix χ, ?_,
      weylMatrix_product χ⟩
    · simp [HeisenbergCoordinates]
    · ext i j
      simp [weylMatrix, phaseScalar, residueDot, Matrix.one_apply, eq_comm]
  · rintro r ⟨I, finite, hr, _, ρ, h₁, hm⟩ _
    letI : Fintype I := finite
    let action : HeisenbergGroup d m → Module.End K (I → K) := fun v => (ρ v).mulVecLin
    have hOne : action 0 = 1 := by
      apply LinearMap.ext
      intro f
      funext i
      change (ρ 0 *ᵥ f) i = f i
      rw [h₁, Matrix.one_mulVec]
    have hMul (u v : HeisenbergGroup d m) : action u * action v =
        weylMultiplier χ u v • action (u+v) := by
      apply LinearMap.ext
      intro f
      funext i
      change (ρ u *ᵥ (ρ v *ᵥ f)) i = weylMultiplier χ u v * (ρ (u+v) *ᵥ f) i
      rw [Matrix.mulVec_mulVec, hm, Matrix.smul_mulVec]
      rfl
    rw [hr]
    simpa only [Module.finrank_pi] using heisenberg_rank_divisible χ root hd action hOne hMul

def rotation4 : Equiv.Perm (ZMod 4) where
  toFun x := x + 1
  invFun x := x - 1
  left_inv x := add_sub_cancel_right x 1
  right_inv x := sub_add_cancel x 1

def reflection4 : Equiv.Perm (ZMod 4) where
  toFun x := -x
  invFun x := -x
  left_inv := neg_neg
  right_inv := neg_neg

theorem dihedral_relations :
    rotation4 ^ 4 = 1 ∧ reflection4 ^ 2 = 1 ∧ reflection4 * rotation4 * reflection4 = rotation4⁻¹ := by
  refine ⟨?_, ?_, ?_⟩ <;> ext x <;> fin_cases x <;> decide

end
end TwistedMerge
