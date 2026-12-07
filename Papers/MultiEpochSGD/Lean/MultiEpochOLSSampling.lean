import Papers.MultiEpochSGD.Lean.MultiEpochOLSResolvent
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators Topology Matrix
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {n d : ℕ}

def design (x : Ω→Vec d) (z : Fin n→Ω) : Rows n d:=fun i=>x (z i)
theorem gram_entry (X : Rows n d) (i j) : gram X i j=∑ t,X t i*X t j:=rfl
theorem empirical_entry (X : Rows n d) (i j) : empirical X i j=(∑ t,X t i*X t j)/n:=by
  change (n:ℝ)⁻¹*(∑ t,X t i*X t j)=_;ring
theorem empirical_obs {x : Ω→Vec d} (hx : ∀ i,BVar (fun o=>x o i)) : BMat (fun z : Fin n→Ω=>empirical (design x z)):=by
  intro i j
  exact (BVar.constant ((n:ℝ)⁻¹)).mul (BVar.sum fun t=>((hx i).mul (hx j)).comp (measurable_pi_apply t))
theorem gram_meas {X : Γ→Rows n d} (xm : ∀ i j,Measurable (fun o=>X o i j)) (i j : Fin d) : Measurable (fun o=>gram (X o) i j):=
  by simp_rw [gram_entry];exact Finset.measurable_fun_sum _ (fun t _=>(xm t i).mul (xm t j))
theorem inverse_meas {M : Γ→Sq d} (mm : ∀ i j,Measurable (fun o=>M o i j)) (i j : Fin d) : Measurable (fun o=>(M o)⁻¹ i j):=by
  have full:Measurable (fun o=>(show Fin d→Vec d from M o)):=measurable_pi_lambda _ fun i=>measurable_pi_lambda _ (mm i)
  have D:Continuous (fun M : Fin d→Vec d=>Matrix.det M):=by change Continuous (Matrix.det : Sq d→ℝ);fun_prop
  have J:Continuous (fun M : Fin d→Vec d=>Matrix.adjugate M i j):=by
    have A:Continuous (Matrix.adjugate : Sq d→Sq d):=continuous_id.matrix_adjugate
    exact (continuous_apply j).comp ((continuous_apply i).comp A)
  simp_rw [Matrix.inv_def,Ring.inverse_eq_inv,Matrix.smul_apply,smul_eq_mul]
  exact ((D.measurable.comp full).inv).mul (J.measurable.comp full)
theorem score_meas {X : Γ→Rows n d} (xm : ∀ i j,Measurable (fun o=>X o i j)) (lam : Vec d) :
    Measurable (fun o=>traceScore lam (X o)):=Finset.measurable_fun_sum _ (fun j _=>measurable_const.mul (measurable_const.mul (inverse_meas (gram_meas xm) j j)))

theorem mean_square (P : Measure Ω) [IsProbabilityMeasure P] (f : Ω→ℝ) (hf : BVar f) (b : ℝ)
    (mean : (∫ o,f o ∂P)=b) {n : ℕ} (np : 0<n) :
    (∫ z,(b-(∑ t,f (z t))/n)^2 ∂batchLaw P n)=(∫ o,(f o-b)^2 ∂P)/n:=by
  let g:=fun o=>f o-b
  let v:=∫ o,(g o)^2 ∂P
  let Z:=fun (i : Fin n) (z : Fin n→Ω)=>g (z i)
  have hg:BVar g:=hf.sub (BVar.constant b)
  have rv i:BVar (Z i):=hg.comp (measurable_pi_apply i)
  have N:0<(n:ℝ):=by exact_mod_cast np
  have gz:(∫ o,g o ∂P)=0:=by dsimp only [g];rw [integral_sub (hf.int _) (integrable_const _),mean,integral_const,probReal_univ,one_smul,sub_self]
  have H:=combination_risk (batchLaw P n) Z (fun _=>1) 0 (fun i=>(rv i).int _) (fun i j=>((rv i).mul (rv j)).int _)
    (fun i=>(batch_coord_integral P i hg.meas).trans gz)
  have V i j : (∫ z,Z i z*Z j z ∂batchLaw P n)=if i=j then v else 0:=batch_noise_cov P g hg gz rfl i j
  simp [V] at H
  have E (z : Fin n→Ω) : (b-(∑ t,f (z t))/n)^2=((n:ℝ)⁻¹)^2*(∑ i,Z i z)^2:=by
    simp only [Z,g,sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul];field_simp;ring
  simp_rw [E];rw [integral_const_mul,H];change _=v/n;field_simp
def entryVariance (P : Measure Ω) (x : Ω→Vec d) (lam : Vec d) :=
  ∑ j,∑ i,∫ o,(x o i*x o j-(diagonal lam) i j)^2 ∂P
theorem covariance_error (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : ∀ i j,(∫ o,x o i*x o j ∂P)=(diagonal lam) i j) {n : ℕ} (np : 0<n) :
    (∫ z,frob2 (diagonal lam-empirical (design x z)) ∂batchLaw P n)=entryVariance P x lam/n:=by
  rw [int_frob (batchLaw P n) ((BMat.constant (diagonal lam)).sub (empirical_obs hx))]
  simp only [Matrix.sub_apply,empirical_entry,design,entryVariance]
  simp_rw [mean_square P _ ((hx _).mul (hx _)) _ (cov _ _) np];simp only [sum_div]
end
end Recurrent.MultiEpoch.OLS
