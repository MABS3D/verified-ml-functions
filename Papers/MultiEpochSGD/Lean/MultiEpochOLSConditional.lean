import Papers.MultiEpochSGD.Lean.MultiEpochLeastSquares
import Papers.MultiEpochSGD.Lean.MultiEpochHarmonicRisk
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Probability.Independence.Integration
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory ProbabilityTheory Finset Filter WithLp
open scoped BigOperators InnerProductSpace Topology Matrix
variable {d n : ℕ} {Ω : Type*} [MeasurableSpace Ω]

abbrev Rows (n d : ℕ) := Matrix (Fin n) (Fin d) ℝ
abbrev HSpace (d : ℕ) := EuclideanSpace ℝ (Fin d)
def gram (X : Rows n d) : Sq d:=Xᵀ*X
def decoder (X : Rows n d) := (gram X)⁻¹*Xᵀ
def fit (X : Rows n d) (y : Vec n) := decoder X *ᵥ y
theorem gram_self (X : Rows n d) : (gram X)ᵀ=gram X:=by simp [gram]
theorem left_decoder (X : Rows n d) (full : IsUnit (gram X).det) : decoder X*X=1:=by
  rw [decoder,Matrix.mul_assoc,←gram,Matrix.nonsing_inv_mul _ full]
theorem normal_matrix (X : Rows n d) (y : Vec n) (full : IsUnit (gram X).det) :
    Xᵀ *ᵥ (X *ᵥ fit X y-y)=0:=by
  rw [mulVec_sub,mulVec_mulVec,←gram,fit,mulVec_mulVec,decoder,←Matrix.mul_assoc,Matrix.mul_nonsing_inv _ full,Matrix.one_mul,sub_self]
theorem decoder_gram (X : Rows n d) (full : IsUnit (gram X).det) : decoder X*(decoder X)ᵀ=(gram X)⁻¹:=by
  have E:((gram X)⁻¹)ᵀ=(gram X)⁻¹:=by rw [Matrix.transpose_nonsing_inv,gram_self]
  rw [show (decoder X)ᵀ=X*((gram X)⁻¹) by rw [decoder,Matrix.transpose_mul,Matrix.transpose_transpose,E],
    ←Matrix.mul_assoc,left_decoder X full,Matrix.one_mul]
theorem error_from_noise (X : Rows n d) (full : IsUnit (gram X).det) (w : Vec d) (z : Vec n) :
    fit X (X *ᵥ w+z)-w=decoder X *ᵥ z:=by
  rw [fit,mulVec_add,mulVec_mulVec,left_decoder X full,one_mulVec,add_sub_cancel_left]

theorem inner_row (X : Rows n d) (w : HSpace d) (i : Fin n) : ⟪w,toLp 2 (X i)⟫_ℝ=(X *ᵥ ofLp w) i:=by
  rw [PiLp.inner_apply];rfl
theorem fit_minimizes (X : Rows n d) (y : Vec n) (full : IsUnit (gram X).det) :
    ∀ w,Incremental.loss (fun i=>toLp 2 (X i)) y (toLp 2 (fit X y)) ≤ Incremental.loss (fun i=>toLp 2 (X i)) y w:=by
  apply (Incremental.normal_iff_minimizes ..).mp
  have V:=normal_matrix X y full
  ext j
  have A:=congrFun V j
  change (∑ i,X i j*((X *ᵥ fit X y) i-y i))=0 at A
  simp only [Incremental.normal,WithLp.ofLp_sum,Finset.sum_apply,WithLp.ofLp_smul,Pi.smul_apply,inner_row,smul_eq_mul,PiLp.zero_apply]
  simpa only [mul_comm] using A

theorem batch_coord_integral (P : Measure Ω) [IsProbabilityMeasure P] (j : Fin n) {f : Ω→ℝ} (hf : Measurable f) :
    (∫ o,f (o j) ∂batchLaw P n)=∫ z,f z ∂P:=by
  have M:=measurePreserving_eval (fun _ : Fin n=>P) j
  rw [show (∫ z,f z ∂P)=∫ z,f z ∂(batchLaw P n).map (fun o=>o j) by rw [M.map_eq]]
  exact (integral_map (measurable_pi_apply j).aemeasurable hf.aestronglyMeasurable).symm

theorem batch_noise_cov (P : Measure Ω) [IsProbabilityMeasure P] (z : Ω→ℝ) (hz : BVar z)
    (b0 : (∫ o,z o ∂P)=0) {v : ℝ} (v2 : (∫ o,(z o)^2 ∂P)=v) (i j : Fin n) :
    (∫ o,z (o i)*z (o j) ∂batchLaw P n)=if i=j then v else 0:=by
  by_cases eq:i=j
  · subst j;rw [if_pos rfl];simp_rw [←sq (z _)];rw [batch_coord_integral P i hz.square.meas,v2]
  · have H:iIndepFun (fun (i : Fin n) (o : Fin n→Ω)=>z (o i)) (batchLaw P n):=iIndepFun_pi (μ:=fun _ : Fin n=>P) (X:=fun _=>z) (fun _=>hz.meas.aemeasurable)
    rw [if_neg eq,(H.indepFun eq).integral_fun_mul_eq_mul_integral ((hz.meas.comp (measurable_pi_apply i)).aestronglyMeasurable)
      ((hz.meas.comp (measurable_pi_apply j)).aestronglyMeasurable),batch_coord_integral P i hz.meas,b0,zero_mul]
theorem conditional_risk (X : Rows n d) (full : IsUnit (gram X).det) (lam w : Vec d)
    (P : Measure Ω) [IsProbabilityMeasure P] (z : Ω→ℝ) (hz : BVar z) {v : ℝ}
    (b0 : (∫ o,z o ∂P)=0) (v2 : (∫ o,(z o)^2 ∂P)=v) :
    (∫ o,testBias lam (fit X (X *ᵥ w+(fun i=>z (o i)))-w) ∂batchLaw P n)=v/2*∑ j,lam j*((gram X)⁻¹ j j):=by
  let L:=decoder X
  let Z:=fun (i : Fin n) (o : Fin n→Ω)=>z (o i)
  let law:=batchLaw P n
  have rv i:BVar (Z i):=hz.comp (measurable_pi_apply i)
  have W j:BVar (fun o=>(L *ᵥ (fun i=>Z i o)) j):=BVar.sum fun i=>(BVar.constant (L j i)).mul (rv i)
  have A (j : Fin d) : (∫ o,((L *ᵥ (fun i=>Z i o)) j)^2 ∂law)=v*((gram X)⁻¹ j j):=by
    have H:=combination_risk law Z (L j) 0 (fun i=>(rv i).int _) (fun i j=>((rv i).mul (rv j)).int _)
      (fun i=>(batch_coord_integral P i hz.meas).trans b0)
    have C i j : (∫ o,Z i o*Z j o ∂law)=if i=j then v else 0:=batch_noise_cov P z hz b0 v2 i j
    simp only [zero_add,ne_eq,OfNat.ofNat_ne_zero,not_false_eq_true,zero_pow,C,mul_ite,mul_zero,
      sum_ite_eq,mem_univ,if_true] at H
    change (∫ o,(∑ i,L j i*Z i o)^2 ∂law)=_
    apply H.trans;rw [←decoder_gram X full]
    change (∑ i,L j i*L j i*v)=v*(∑ i,L j i*L j i)
    simp only [←sum_mul,mul_comm v]
  simp_rw [error_from_noise X full]
  change (∫ o,(1/2:ℝ)*∑ j,lam j*((L *ᵥ (fun i=>Z i o)) j)^2 ∂law)=_
  rw [integral_const_mul,integral_finsetSum _ (fun j _=>((W j).square.int law).const_mul _)]
  simp_rw [integral_const_mul,A,mul_left_comm (lam _) v];rw [←mul_sum];ring
end
end Recurrent.MultiEpoch.OLS
