import Papers.MultiEpochSGD.Lean.MultiEpochFluctuation
import Mathlib.MeasureTheory.Integral.Pi
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory ProbabilityTheory Finset
open scoped BigOperators
def productEpoch {E : Type*} (q : E→ℝ) {n : ℕ} (x : Fin n→E) := ∏ i,q (x i)
theorem repeated_moment {E : Type*} [MeasurableSpace E] (P : Measure E) [IsProbabilityMeasure P]
    (q : E→ℝ) (n k : ℕ) :
    (∫ x : Fin n→E,(productEpoch q x)^k ∂(Measure.pi (fun _=>P)))=(∫ t,(q t)^k ∂P)^n := by
  unfold productEpoch;simp_rw [←Finset.prod_pow]
  simpa only [Fintype.card_fin] using integral_fintype_prod_eq_pow (ι:=Fin n) (μ:=P) (fun t=>(q t)^k)

theorem product_variance {E : Type*} [MeasurableSpace E] (P : Measure E) [IsProbabilityMeasure P]
    (q : E→ℝ) (h : MemLp q 2 P) (n : ℕ) :
    variance (productEpoch (n:=n) q) (Measure.pi (fun _=>P))=
      (∫ x,(q x)^2 ∂P)^n - ((∫ x,q x ∂P)^2)^n := by
  let Q:=Measure.pi (fun _ : Fin n=>P)
  have iq:=h.integrable (by norm_num)
  have i2:Integrable (fun x=>(q x)^2) P := (memLp_two_iff_integrable_sq h.aestronglyMeasurable).mp h
  have E1:Integrable (productEpoch (n:=n) q) Q := Integrable.fintype_prod (fun _=>iq)
  have E2:Integrable (fun x : Fin n→E=>(productEpoch q x)^2) Q := by
    unfold productEpoch;simp_rw [←Finset.prod_pow];exact Integrable.fintype_prod (fun _=>i2)
  rw [variance_eq_sub ((memLp_two_iff_integrable_sq E1.aestronglyMeasurable).mpr E2)]
  change (∫ x : Fin n→E,(productEpoch q x)^2 ∂Q)-(∫ x,productEpoch q x ∂Q)^2=_
  rw [show (∫ x : Fin n→E,(productEpoch q x)^2 ∂Q)=(∫ x,q x^2 ∂P)^n from repeated_moment P q n 2,
    show (∫ x : Fin n→E,productEpoch q x ∂Q)=(∫ x,q x ∂P)^n by simpa using repeated_moment P q n 1]
  rw [←pow_mul,←pow_mul,Nat.mul_comm n 2]

theorem power_lipschitz {a b : ℝ} (hb : 0 ≤ b) (h : b ≤ a) (ha : a ≤ 1) (n : ℕ) :
    a^n-b^n ≤ (n:ℝ)*(a-b) := by
  induction n with
  | zero=>simp
  | succ n ih=>
    have H:=mul_le_mul_of_nonneg_right ih hb
    have B:=mul_le_mul_of_nonneg_right (pow_le_one₀ (hb.trans h) ha (n:=n)) (sub_nonneg.mpr h)
    have C:=mul_le_mul_of_nonneg_left (h.trans ha) (mul_nonneg (Nat.cast_nonneg n : (0:ℝ) ≤ n) (sub_nonneg.mpr h))
    rw [pow_succ,pow_succ,Nat.cast_succ];nlinarith only [H,B,C]

/-- A valid scalar replacement for the vanishing log(d) bound, for square
integrable random update factors whose second moment is at most one. -/
theorem scalar_fluctuation_bound {E : Type*} [MeasurableSpace E] (P : Measure E) [IsProbabilityMeasure P]
    (q : E→ℝ) (h : MemLp q 2 P) (cap : (∫ x,q x^2 ∂P) ≤ 1) (n : ℕ) :
    variance (productEpoch (n:=n) q) (Measure.pi (fun _=>P)) ≤ n*variance q P := by
  have Z:=variance_nonneg q P
  rw [variance_eq_sub h] at Z ⊢
  change 0 ≤ (∫ x,q x^2 ∂P)-(∫ x,q x ∂P)^2 at Z
  rw [product_variance P q h]
  exact power_lipschitz (sq_nonneg _) (sub_nonneg.mp Z) cap n
/-- For Gaussian scalar features the exact variance is computable at arbitrary N.
For 0 ≤ η ≤ 2/3 the variance grows by at most 2η² per fresh row. -/
theorem gaussian_product_bound {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 2/3) (n : ℕ) :
    let P:=gaussianReal 0 1
    let q:=fun x : ℝ=>1-η*x^2
    let v:=variance (productEpoch (n:=n) q) (Measure.pi (fun _=>P))
    v=(1-2*η+3*η^2)^n-((1-η)^2)^n ∧ v ≤ n*(2*η^2) := by
  let P:=gaussianReal 0 1
  let q:=fun x : ℝ=>1-η*x^2
  have i4 : Integrable (fun x : ℝ=>‖x‖^4) P:=MemLp.integrable_norm_pow' (f:=id) (memLp_id_gaussianReal' _ (by simp))
  have m : MemLp (fun x : ℝ=>x^2) 2 P := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
    convert i4 using 1
    ext x;rw [Real.norm_eq_abs,show (4:ℕ)=2*2 by decide,pow_mul,sq_abs]
  have hq : MemLp q 2 P := (memLp_const (1:ℝ)).sub (m.const_mul η)
  have iq:=m.integrable (by norm_num)
  have mean : (∫ x,q x ∂P)=1-η := by
    dsimp [q];rw [integral_sub (integrable_const _) (iq.const_mul η),integral_const_mul,gaussian_second];simp
  have v : variance q P=2*η^2 := by
    rw [variance_eq_integral hq.aemeasurable]
    simpa only [Real.norm_eq_abs,sq_abs] using gaussian_fluctuation η
  have raw : (∫ x,q x^2 ∂P)=1-2*η+3*η^2 := by
    rw [variance_eq_sub hq] at v
    change (∫ x,q x^2 ∂P)-(∫ x,q x ∂P)^2=2*η^2 at v
    rw [mean] at v;nlinarith only [v]
  constructor
  · rw [product_variance P q hq n,mean,raw]
  · have C: (∫ x,q x^2 ∂P) ≤ 1 := by rw [raw];nlinarith only [mul_nonneg h0 (show 0 ≤ 2-3*η by linarith)]
    simpa only [v] using scalar_fluctuation_bound P q hq C n
end
end Recurrent.MultiEpoch
