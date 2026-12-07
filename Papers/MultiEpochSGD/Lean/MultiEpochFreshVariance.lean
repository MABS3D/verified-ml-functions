import Papers.MultiEpochSGD.Lean.MultiEpochLastEpoch
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d n : ℕ}

theorem variance_observable (x : Ω→Vec d) (hx : ∀ i,BVar (fun w=>x w i))
    (lam : Vec d) (η v : ℝ) (s : List (List (Fin n))) (nd : ∀ t∈s,t.Nodup) (allRows : ∀ t∈s,∀ i : Fin n,i∈t) :
    BVar (fun z : Fin n→Ω=>conditionalVariance (fun j=>x (z j)) (axisFactor lam) η v s) := by
  let X:=fun (z : Fin n→Ω) (i : Fin n)=>x (z i)
  let A:=fun (z : Fin n→Ω) (i : Fin n)=>rowA η (X z i)
  have a (i) : BMat (fun z=>A z i):=(bounded_rowA hx η).comp (measurable_pi_apply i)
  change BVar (fun z=>conditionalVariance (X z) (axisFactor lam) η v s)
  simp_rw [fun (z : Fin n→Ω)=>actual_noise_gram (X z) (axisFactor lam) η v s nd allRows]
  exact (BVar.constant _).mul (noiseGram_rv (axisFactor lam) (fun i j=>(hx j).comp (measurable_pi_apply i))
    (fun i j=>chron_observable a _))

theorem one_gain (x : Fin n→Vec d) (η : ℝ) (p : Shuffle n) (i : Fin n) :
    gains x η (permSteps p) i=η • (chron (fun j=>rowA η (x j)) (afterRow i (permSteps p)) *ᵥ x i) := by
  simpa only [gains,coeffStart,mulVec_zero,zero_add,if_pos (permSteps_mem p i)] using
    gain_one_epoch x η (permSteps p) (permSteps_nodup p) (coeffStart (0:Vec d)) i

theorem one_gain_floor (x : Fin n→Vec d) (lam : Vec d) (η D μ : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ)
    (bound : ∀ i,venergy (x i) ≤ D^2) (stable : η*D^2 ≤ 1) (lower : ∀ i,μ ≤ lam i)
    (p : Shuffle n) (i : Fin n) :
    (μ/2*η^2*((1-η*D^2)^2)^(posAge p i))*venergy (x i) ≤ testBias lam (gains x η (permSteps p) i) := by
  let q:=1-η*D^2;let s:=afterRow i (permSteps p);let g:=gains x η (permSteps p) i
  have H:=chron_floor (fun j=>rowA η (x j)) q (sub_nonneg.mpr stable) (fun i u=>step_floor _ u he (bound i)) s (x i)
  have G:η*(q^(posAge p i)*vsize (x i)) ≤ vsize g:=by
    dsimp only [g];rw [one_gain,size_smul,abs_of_nonneg he]
    dsimp only [s] at H;rw [permSteps_age] at H;exact mul_le_mul_of_nonneg_left H he
  have gp:0 ≤ η*(q^(posAge p i)*vsize (x i)):=mul_nonneg he (mul_nonneg (pow_nonneg (sub_nonneg.mpr stable) _) (sqrt_nonneg _))
  have C:=pow_le_pow_left₀ gp G 2
  rw [mul_pow,mul_pow,show vsize g^2=venergy g from sq_sqrt (vpos _),
    show (vsize (x i))^2=venergy (x i) from sq_sqrt (vpos _),←pow_mul,Nat.mul_comm (posAge p i) 2,pow_mul] at C
  apply le_trans _ (test_bias_floor lam lower g)
  nlinarith only [mul_le_mul_of_nonneg_left C (div_nonneg hm (by norm_num : (0:ℝ) ≤ 2))]

theorem eval_mean_energy (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (hx : ∀ i,BVar (fun w=>x w i))
    (lam : Vec d) (cov : intMat P (fun z=>rowH (x z))=diagonal lam) (i : Fin n) :
    (∫ z,venergy (x (z i)) ∂(batchLaw P n))=∑ l,lam l := by
  unfold venergy;rw [integral_finsetSum _ (fun l _=>((hx l).square.comp (measurable_pi_apply i)).int _)]
  apply sum_congr rfl;intro l _
  let mp:=measurePreserving_eval (fun _ : Fin n=>P) i
  have e:(∫ w,(x w l)^2 ∂P)=∫ z,(x (z i) l)^2 ∂(batchLaw P n):=by
    conv_lhs=>rw [←mp.map_eq]
    exact integral_map mp.measurable.aemeasurable (hx l).square.meas.aestronglyMeasurable
  have H:=congrFun (congrFun cov l) l
  exact e.symm.trans (by simpa only [intMat,rowH,Matrix.vecMulVec,Matrix.of_apply,diagonal_apply_eq,sq] using H)

theorem one_shuffle_floor (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ v : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ) (hv : 0 ≤ v) (stable : η*D^2 ≤ 1)
    (bound : ∀ w,venergy (x w) ≤ D^2) (lower : ∀ i,μ ≤ lam i) (p : Shuffle n) :
    v*μ/2*η^2*(∑ i,lam i)*(∑ t∈range n,((1-η*D^2)^2)^t) ≤
      ∫ z,conditionalVariance (fun j=>x (z j)) (axisFactor lam) η v [permSteps p] ∂(batchLaw P n) := by
  let c:=fun i=>μ/2*η^2*((1-η*D^2)^2)^(posAge p i)
  let X:=fun (z : Fin n→Ω) (i : Fin n)=>x (z i)
  let g:=fun (z : Fin n→Ω)=>v*∑ i,c i*venergy (X z i)
  have rv (i : Fin n):BVar (fun z=>c i*venergy (X z i)):=(BVar.constant _).mul (BVar.sum fun j=>(hx j).square.comp (measurable_pi_apply i))
  have raw:=variance_observable x hx lam η v [permSteps p] (by simpa using permSteps_nodup p) (by simpa using permSteps_mem p)
  have H:=integral_mono (((BVar.sum rv).int (batchLaw P n)).const_mul v) (raw.int _) (fun z=>by
    rw [variance_by_row _ lam _ _ _ (fun i=>hm.trans (lower i)),List.flatten_cons,List.flatten_nil,List.append_nil]
    exact mul_le_mul_of_nonneg_left (sum_le_sum (fun i _=>one_gain_floor (X z) lam η D μ he hm (fun j=>bound (z j)) stable lower p i)) hv)
  refine le_trans (le_of_eq ?_) H
  rw [integral_const_mul,integral_finsetSum _ (fun i _=>(rv i).int _)]
  dsimp only [X];simp_rw [integral_const_mul,eval_mean_energy P x hx lam cov,←sum_mul]
  let q:=(1-η*D^2)^2
  have S:(∑ i : Fin n,q^(posAge p i))=∑ t∈range n,q^t:=by
    rw [←Fin.sum_univ_eq_sum_range];exact (Equiv.sum_comp (p.symm.trans Fin.revPerm) (fun j : Fin n=>q^j.val))
  dsimp only [c];change _=v*((∑ i : Fin n,μ/2*η^2*q^(posAge p i))*(∑ i,lam i))
  rw [←mul_sum,S];ring
end
end Recurrent.MultiEpoch
