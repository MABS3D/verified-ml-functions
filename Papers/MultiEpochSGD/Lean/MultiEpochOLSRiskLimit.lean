import Papers.MultiEpochSGD.Lean.MultiEpochOLSSampling
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators Topology Matrix ENNReal
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {n d : ℕ}

theorem finite_trace_error (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : ∀ i j,(∫ o,x o i*x o j ∂P)=(diagonal lam) i j)
    (np : 0<n) (L : CoerciveFloor P x 2 n) {a : ℝ} (ap : 0<a) :
    Integrable (fun z=>traceScore lam (design x z)) (batchLaw P n) ∧
    |(∫ z,traceScore lam (design x z) ∂batchLaw P n)-d| ≤
      d/2*(a*(entryVariance P x lam/n)+(∫ z,(L.value z)^(-2:ℝ) ∂batchLaw P n)/a):=by
  let law:=batchLaw P n;let T:=fun z : Fin n→Ω=>traceScore lam (design x z)
  let F:=fun z : Fin n→Ω=>frob2 (diagonal lam-empirical (design x z))
  let b:=fun z=>(d:ℝ)/2*(a*F z+(L.value z)^(-2:ℝ)/a)
  have f:BVar F:=((BMat.constant (diagonal lam)).sub (empirical_obs hx)).energy
  have bi:Integrable b law:=(((f.int law).const_mul a).add (L.inverse.div_const a)).const_mul _
  have E:∀ᵐ z ∂law,‖T z-d‖ ≤ b z:=L.positive.mono fun z good=>young_trace lam (design x z) np good (L.lower z) ap
  have tm:Measurable T:=score_meas (fun i j=>(hx j).meas.comp (measurable_pi_apply i)) lam
  have sub:Integrable (fun z=>T z-d) law:=bi.mono' (tm.sub measurable_const).aestronglyMeasurable E
  have ti:Integrable T law:=by simpa only [Pi.add_def,sub_add_cancel] using sub.add (integrable_const (d:ℝ))
  refine ⟨ti,?_⟩
  have H:=norm_integral_le_of_norm_le bi E
  rw [integral_sub ti (integrable_const _),integral_const,probReal_univ,one_smul,Real.norm_eq_abs] at H
  apply H.trans_eq;dsimp only [b];rw [integral_const_mul,integral_add ((f.int law).const_mul a) (L.inverse.div_const a),integral_const_mul,integral_div]
  rw [show (∫ z,F z ∂law)=_ from covariance_error P x lam hx cov np]

theorem trace_limit (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : ∀ i j,(∫ o,x o i*x o j ∂P)=(diagonal lam) i j)
    {A D : ℝ} (dp : 0<d) (cap : ∀ o,x o∈cube D d) (ap : 0 ≤ A) (slab : slabEstimate P x A) :
    Tendsto (fun n=>∫ z,traceScore lam (design x z) ∂batchLaw P n) atTop (𝓝 (d:ℝ)):=by
  obtain ⟨m,mp,⟨B⟩⟩:=finite_floor P x (fun i=>(hx i).meas) dp cap ap slab (by norm_num : (0:ℝ)<2)
  let J:=∫ z,(B.value z)^(-2:ℝ) ∂batchLaw P m
  let C:=(d:ℝ)/2*(entryVariance P x lam+J)
  have top:Tendsto (fun n : ℕ=>√(n:ℝ)) atTop atTop:=Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop
  have lim:Tendsto (fun n : ℕ=>C/√(n:ℝ)) atTop (𝓝 0):=by
    simpa only [Function.comp_apply,div_eq_mul_inv,mul_zero] using (tendsto_inv_atTop_zero.comp top).const_mul C
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  apply squeeze_zero' (Eventually.of_forall (fun _=>norm_nonneg _)) _ lim
  filter_upwards [eventually_ge_atTop m] with n hn
  have np:=mp.trans_le hn
  have N:0<(n:ℝ):=by exact_mod_cast np
  let L:=liftFloor P x (by norm_num : (0:ℝ)<2) mp hn B
  have s:=sqrt_pos.mpr N
  have I:=lift_inverse_bound P x (by norm_num : (0:ℝ)<2) mp hn B
  have H:=(finite_trace_error P x lam hx cov np L s).2
  change (∫ z,L.value z^(-2:ℝ) ∂batchLaw P n) ≤ J at I
  apply H.trans
  apply (mul_le_mul_of_nonneg_left (add_le_add le_rfl (div_le_div_of_nonneg_right I s.le)) (by positivity : 0 ≤ (d:ℝ)/2)).trans_eq
  have E:√(n:ℝ)*(entryVariance P x lam/n)=entryVariance P x lam/√(n:ℝ):=by
    field_simp [s.ne',N.ne'];nlinarith only [congrArg (fun z=>entryVariance P x lam*z) (sq_sqrt N.le)]
  rw [E];dsimp only [C];ring

theorem slab_of_feature_law (P : Measure Ω) (x : Ω→Vec d) (xm : Measurable x) {f : Vec d→ℝ} {D M : ℝ}
    (law : P.map x=volume.withDensity (fun v=>ENNReal.ofReal (f v))) (dp : 0 ≤ D) (mp : 0 ≤ M)
    (bound : ∀ u∈cube D d,f u ≤ M) (out : ∀ u∉cube D d,f u ≤ 0) : slabEstimate P x (2*M*(2*D)^(d-1)):=by
  intro b i bi r rp
  have H:=slab_from_density dp mp bound out b i bi r rp
  rw [←law] at H
  have ms:MeasurableSet {u : Vec d | |b ⬝ᵥ u| ≤ r}:=measurableSet_le ((Finset.measurable_fun_sum _ (fun j _=>measurable_const.mul (measurable_pi_apply j))).abs) measurable_const
  change ((P.map x) {u | |b ⬝ᵥ u| ≤ r}).toReal ≤ _ at H;rw [Measure.map_apply xm ms] at H;exact H

def olsRisk (P : Measure Ω) (x : Ω→Vec d) (Q : Measure Γ) (z : Γ→ℝ) (lam w : Vec d) (n : ℕ) :=
  ∫ o,∫ labels,testBias lam (fit (design x o) ((design x o) *ᵥ w+(fun i=>z (labels i)))-w) ∂batchLaw Q n ∂batchLaw P n

theorem expected_ols (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam w : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : ∀ i j,(∫ o,x o i*x o j ∂P)=(diagonal lam) i j)
    (Q : Measure Γ) [IsProbabilityMeasure Q] (z : Γ→ℝ) (hz : BVar z) {v : ℝ}
    (b0 : (∫ o,z o ∂Q)=0) (v2 : (∫ o,(z o)^2 ∂Q)=v)
    {A D : ℝ} (dp : 0<d) (cap : ∀ o,x o∈cube D d) (ap : 0 ≤ A) (slab : slabEstimate P x A) :
    Tendsto (fun (n : ℕ)=>(n:ℝ)*olsRisk P x Q z lam w n) atTop (𝓝 (v*d/2)):=by
  obtain ⟨m,mp,⟨B⟩⟩:=finite_floor P x (fun i=>(hx i).meas) dp cap ap slab (by norm_num : (0:ℝ)<2)
  have lim: Tendsto (fun n=>v/2*∫ o,traceScore lam (design x o) ∂batchLaw P n) atTop (𝓝 (v*(d:ℝ)/2)):=by
    simpa only [show v/2*(d:ℝ)=v*d/2 by ring] using (trace_limit P x lam hx cov dp cap ap slab).const_mul (v/2)
  apply lim.congr'
  filter_upwards [eventually_ge_atTop m] with n hn
  let L:=liftFloor P x (by norm_num : (0:ℝ)<2) mp hn B
  have E:∀ᵐ o ∂batchLaw P n, v/2*traceScore lam (design x o)=(n:ℝ)*(∫ labels,testBias lam
      (fit (design x o) ((design x o) *ᵥ w+(fun i=>z (labels i)))-w) ∂batchLaw Q n):=by
    filter_upwards [L.positive] with o good
    rw [conditional_risk (design x o) (gram_unit (design x o) (mp.trans_le hn) good (L.lower o)) lam w Q z hz b0 v2]
    unfold traceScore;change v/2*(∑ j,lam j*((n:ℝ)*_))=_
    simp_rw [mul_left_comm (lam _) (n:ℝ)];rw [←mul_sum];ring
  change _=(n:ℝ)*(∫ o,_ ∂batchLaw P n)
  rw [←integral_const_mul,←integral_const_mul];exact integral_congr_ae E
end
end Recurrent.MultiEpoch.OLS
