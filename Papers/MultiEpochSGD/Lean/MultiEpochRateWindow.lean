import Papers.MultiEpochSGD.Lean.MultiEpochLargeStep
import Papers.MultiEpochSGD.Lean.MultiEpochVarianceFloor
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem bias_nonneg (P : Measure Ω) (x : Ω→Vec d) (lam u : Vec d) (η : ℝ) (hl : ∀ i,0 ≤ lam i) (k n : ℕ) :
    0 ≤ actualBias P x lam u η k n := by
  apply sum_nonneg;intro i _
  exact mul_nonneg (word_nonneg _ (fun _=>by unfold shuffleMass;positivity) i) (integral_nonneg (fun _=>
    mul_nonneg (by norm_num) (sum_nonneg (fun j _=>mul_nonneg (hl j) (sq_nonneg _)))))

theorem var_nonneg (P : Measure Ω) (x : Ω→Vec d) (lam : Vec d) (η v : ℝ) (hv : 0 ≤ v) (k n : ℕ) :
    0 ≤ actualVariance P x lam η v k n := by
  apply sum_nonneg;intro i _
  exact mul_nonneg (word_nonneg _ (fun _=>by unfold shuffleMass;positivity) i) (integral_nonneg (fun _=>
    mul_nonneg (div_nonneg hv (by norm_num)) (sum_nonneg fun _ _=>sum_nonneg (fun _ _=>sq_nonneg _))))

theorem small_bias_floor (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam u : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (η D μ : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ) (hc : η*D^2 ≤ 1)
    (bound : ∀ w,venergy (x w) ≤ D^2) (lower : ∀ i,μ ≤ lam i) (k n : ℕ)
    (small : ((k:ℝ)*n)*(η*D^2) ≤ 1/2) : μ*venergy u/8 ≤ actualBias P x lam u η k n := by
  let b:=μ*venergy u/8
  let A:=fun w=>rowA η (x w)
  let f:=fun (p : Fin k→Shuffle n) (z : Fin n→Ω)=>testBias lam (chron (fun j=>A (z j)) (scheduleOf p).flatten *ᵥ u)
  have a:=bounded_rowA hx η
  have B (p : Fin k→Shuffle n) (z : Fin n→Ω) : b ≤ f p z:=by
    let s:=(scheduleOf p).flatten
    have len:s.length=k*n:=(equal_flat_length _ n (schedule_len p)).trans (by simp [scheduleOf])
    have q:=subblock_floor (sub_nonneg.mpr hc) (sub_le_self 1 (mul_nonneg he (sq_nonneg D))) (L:=k*n) (by
      push_cast;rw [sub_sub_cancel];exact small) (t:=s.length) len.le
    have h:=chron_floor (fun j=>A (z j)) _ (sub_nonneg.mpr hc) (fun i y=>step_floor _ y he (bound (z i))) s u
    let y:=chron (fun j=>A (z j)) s *ᵥ u
    have V:1/2*vsize u ≤ vsize y:=(mul_le_mul_of_nonneg_right q (sqrt_nonneg _)).trans h
    have S:=pow_le_pow_left₀ (mul_nonneg (by norm_num) (sqrt_nonneg _)) V 2
    rw [mul_pow,sq_sqrt (vpos u),show vsize y^2=venergy y from sq_sqrt (vpos _)] at S
    apply le_trans _ (test_bias_floor lam lower y);dsimp only [b];nlinarith only [mul_le_mul_of_nonneg_left S hm]
  have F (p : Fin k→Shuffle n): b ≤ ∫ z,f p z ∂(batchLaw P n):=by
    have rv : BVar (f p):=bias_rv (chron_observable (fun j=>a.comp (measurable_pi_apply j)) _) lam u
    simpa only [integral_const,probReal_univ,one_smul] using integral_mono (integrable_const b) (rv.int (batchLaw P n)) (B p)
  have V:=word_mono (shuffleMass n) (fun _=>by unfold shuffleMass;positivity) F
  rw [word_const _ (shuffle_mass_one _)] at V;exact V

theorem poly_exp_limit (s μ r : ℝ) (hm : 0<μ) (hr : 0<r) :
    Tendsto (fun N : ℝ=>N^s*exp (-μ*N^r)) atTop (𝓝 0) := by
  have H:=(tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (s/r) μ hm).comp (tendsto_rpow_atTop hr)
  refine H.congr' ?_;filter_upwards [eventually_ge_atTop (0:ℝ)] with x hx
  change (x^r)^(s/r)*exp _=_;rw [←rpow_mul hx,show r*(s/r)=s by field_simp]

theorem cutoff_error (D μ C M : ℝ) (hd : 0<D^2) (hm : 0<μ) :
    Tendsto (fun N : ℝ=>C*(1-exp (-2*D^2*N^(1/16:ℝ)))-M*N^5*exp (-μ*N^(1/16:ℝ))) atTop (𝓝 C) := by
  have h1:=poly_exp_limit 0 (2*D^2) (1/16) (by positivity) (by norm_num)
  have h2:=poly_exp_limit 5 μ (1/16) hm (by norm_num)
  have h3:Tendsto (fun N : ℝ=>exp (-2*D^2*N^(1/16:ℝ))) atTop (𝓝 0):=by
    simpa only [rpow_zero,one_mul,neg_mul] using h1
  have h4:Tendsto (fun N : ℝ=>N^5*exp (-μ*N^(1/16:ℝ))) atTop (𝓝 0):=by
    simpa only [show (5:ℝ)=(5:ℕ) by norm_num,rpow_natCast] using h2
  have H:=(((tendsto_const_nhds (x:=(1:ℝ))).sub h3).const_mul C).sub (h4.const_mul M)
  simpa only [sub_zero,mul_one,mul_zero,←mul_assoc] using H

/-- Uniform in every admissible step above N^(-15/16). This excludes large
steps from asymptotic optimization without ordering noncommuting PSD products. -/
theorem high_step_floor (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (D μ v A : ℝ) (hm : 0<μ) (md : μ ≤ D^2) (hv : 0<v) (_ap : 0 ≤ A)
    (bound : ∀ w,venergy (x w) ≤ D^2) (lower : ∀ i,μ ≤ lam i) (upper : ∀ i,lam i ≤ D^2) (j : Fin d) :
    let c:=v*μ*(∑ i,lam i)/(8*D^2)
    ∀ᶠ n : ℕ in atTop, ∀ k : ℕ, (k:ℝ) ≤ A*n→∀ η : ℝ,0<η→η*D^2 ≤ 1→(n:ℝ)^(1/16:ℝ) ≤ η*n→
      c/2*η ≤ actualVariance P x lam η v (k+1) n := by
  let c:=v*μ*(∑ i,lam i)/(8*D^2)
  let M:=v*D^4*d/2*A^2*(1/D^2)
  have dp:=hm.trans_le md
  have tr:0<(∑ i,lam i):=(hm.trans_le (lower j)).trans_le (single_le_sum (s:=univ) (fun i _=>hm.le.trans (lower i)) (mem_univ j))
  have cp:0<c:=by dsimp only [c];positivity
  have M0:0 ≤ M:=by dsimp only [M];positivity
  have L:Tendsto (fun n : ℕ=>c*(1-exp (-2*D^2*(n:ℝ)^(1/16:ℝ)))-M*(n:ℝ)^5*exp (-μ*(n:ℝ)^(1/16:ℝ))) atTop (𝓝 c):=(cutoff_error D μ c M dp hm).comp tendsto_natCast_atTop_atTop
  filter_upwards [L.eventually_const_le (show c/2<c by linarith),eventually_ge_atTop 1] with n hn np k hk η he stable big
  change c/2 ≤ c*(1-exp (-2*D^2*(n:ℝ)^(1/16:ℝ)))-M*(n:ℝ)^5*exp (-μ*(n:ℝ)^(1/16:ℝ)) at hn
  have F:=true_variance_floor P x lam hx cov η D μ v he hm md hv.le stable bound lower upper k n
  let Q:=v*n*(D^2/2*(((k:ℝ)*n)*(η*|D|))^2)*d
  have ecap:η ≤ 1/D^2:=(le_div_iff₀ dp).mpr stable
  have kk:(k:ℝ)^2 ≤ (A*n)^2:=pow_le_pow_left₀ (Nat.cast_nonneg _) hk 2
  have q:Q ≤ η*(M*n^5):=by
    have X:=mul_le_mul kk ecap he.le (sq_nonneg _)
    have G:=mul_le_mul_of_nonneg_left X (show 0 ≤ v*D^4*d/2*(n:ℝ)^3*η by positivity)
    dsimp only [Q,M];rw [mul_pow,mul_pow,mul_pow,sq_abs];nlinarith only [G]
  have ec: exp (-μ*η*n) ≤ exp (-μ*(n:ℝ)^(1/16:ℝ)):=exp_le_exp.mpr (by nlinarith only [mul_le_mul_of_nonneg_left big hm.le])
  have en: exp (-2*η*D^2*n) ≤ exp (-2*D^2*(n:ℝ)^(1/16:ℝ)):=exp_le_exp.mpr (by nlinarith only [mul_le_mul_of_nonneg_left big dp.le])
  have U:=mul_le_mul q ec (exp_nonneg _) (by positivity : 0 ≤ η*(M*(n:ℝ)^5))
  have V:=mul_le_mul_of_nonneg_left (sub_le_sub_left en 1) (mul_nonneg cp.le he.le)
  change c*η*(1-exp (-2*η*D^2*n))-Q*exp (-μ*η*n) ≤ _ at F
  nlinarith only [mul_le_mul_of_nonneg_right hn he.le,U,V,F]
end
end Recurrent.MultiEpoch
