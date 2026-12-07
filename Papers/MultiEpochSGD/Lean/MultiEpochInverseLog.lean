import Papers.MultiEpochSGD.Lean.MultiEpochRiskInverse
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics

theorem level_log_inverse {M g : ℕ→ℝ} {C : ℝ} (cp : 0<C) (mg : Tendsto M atTop atTop)
    (gp : ∀ᶠ n in atTop,0<g n) (approx : Tendsto (fun n=>M n/log (M n)*g n) atTop (𝓝 C)) :
    Tendsto (fun n=>M n*g n/log (1/g n)) atTop (𝓝 C) := by
  let z:=fun n=>M n/log (M n)*g n
  have lg:=tendsto_log_atTop.comp mg
  have inv:Tendsto (fun n=>1/log (M n)) atTop (𝓝 0):=by simpa only [Function.comp_def,one_div] using tendsto_inv_atTop_zero.comp lg
  have nz:Tendsto (fun n=>log (z n)) atTop (𝓝 (log C)):=(continuousAt_log cp.ne').tendsto.comp approx
  have zn:Tendsto (fun n=>log (z n)/log (M n)) atTop (𝓝 0):=by
    simpa only [div_eq_mul_inv,one_div,one_mul,mul_zero] using nz.mul inv
  have ll:Tendsto (fun n=>log (log (M n))/log (M n)) atTop (𝓝 0):=by
    simpa only [rpow_one,Function.comp_def] using (log_rpow_zero (show (0:ℝ)<1 by norm_num)).comp lg
  have ratio:Tendsto (fun n=>log (1/g n)/log (M n)) atTop (𝓝 1):=by
    have H:=((tendsto_const_nhds (x:=(1:ℝ))).sub ll).sub zn
    apply (show Tendsto _ _ (𝓝 (1:ℝ)) by simpa only [sub_zero] using H).congr'
    filter_upwards [gp,mg.eventually_gt_atTop 1] with n q m
    have mpos:=zero_lt_one.trans m;have lpos:=log_pos m
    dsimp only [z];rw [log_mul (div_pos mpos lpos).ne' q.ne',log_div mpos.ne' lpos.ne',one_div,log_inv];field_simp;ring
  have B:=approx.div ratio (by norm_num : (1:ℝ)≠0)
  apply (show Tendsto _ _ (𝓝 C) by simpa only [div_one] using B).congr'
  filter_upwards [mg.eventually_gt_atTop 1] with n h
  change M n/log (M n)*g n/(log (1/g n)/log (M n))=M n*g n/log (1/g n)
  by_cases zero:log (1/g n)=0
  · rw [zero];simp
  · field_simp [zero,(log_pos h).ne']

theorem inverse_comparison {M T g : ℕ→ℝ} {C : ℝ} (cp : 0<C) (mg : Tendsto M atTop atTop)
    (tg : Tendsto T atTop atTop) (gp : ∀ᶠ n in atTop,0<g n) (gz : Tendsto g atTop (𝓝 0))
    (a : Tendsto (fun n=>M n/log (M n)*g n) atTop (𝓝 C))
    (b : Tendsto (fun n=>T n/log (T n)*g n) atTop (𝓝 C)) :
    Tendsto (fun n=>M n/T n) atTop (𝓝 1) := by
  have H:=(level_log_inverse cp mg gp a).div (level_log_inverse cp tg gp b) cp.ne'
  apply (show Tendsto _ _ (𝓝 (1:ℝ)) by simpa only [div_self cp.ne'] using H).congr'
  filter_upwards [gp,gz.eventually_lt_const zero_lt_one,tg.eventually_gt_atTop 0] with n p one t
  have l:0<log (1/g n):=log_pos ((one_lt_div p).mpr (by simpa using one))
  change M n*g n/log (1/g n)/(T n*g n/log (1/g n))=M n/T n
  field_simp [p.ne',l.ne',t.ne']

theorem inverse_saturation {M g : ℕ→ℝ} {C S : ℝ} (cp : 0<C) (sp : 0<S) (mg : Tendsto M atTop atTop)
    (gp : ∀ᶠ n in atTop,0<g n) (gz : Tendsto g atTop (𝓝 0)) (inc : Tendsto (fun n : ℕ=>(n:ℝ)*g n) atTop (𝓝 S))
    (a : Tendsto (fun n=>M n/log (M n)*g n) atTop (𝓝 C)) :
    Tendsto (fun n : ℕ=>M n/((n:ℝ)*log (n:ℝ))) atTop (𝓝 (C/S)) := by
  let z:=fun n : ℕ=>(n:ℝ)*g n
  have lg:=tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  have inv:Tendsto (fun n : ℕ=>(log (n:ℝ))⁻¹) atTop (𝓝 0):=by simpa only [Function.comp_def] using tendsto_inv_atTop_zero.comp lg
  have nz:Tendsto (fun n=>log (z n)) atTop (𝓝 (log S)):=(continuousAt_log sp.ne').tendsto.comp inc
  have diff:Tendsto (fun n=>log (z n)/log (n:ℝ)) atTop (𝓝 0):=by simpa only [div_eq_mul_inv,mul_zero] using nz.mul inv
  have pr:Tendsto (fun n : ℕ=>log (1/g n)/log (n:ℝ)) atTop (𝓝 1):=by
    have H:=(tendsto_const_nhds (x:=(1:ℝ))).sub diff
    apply (show Tendsto _ _ (𝓝 (1:ℝ)) by simpa only [sub_zero] using H).congr'
    filter_upwards [gp,eventually_gt_atTop 1] with n p nn
    have h:1<(n:ℝ):=by exact_mod_cast nn
    dsimp only [z];rw [log_mul (zero_lt_one.trans h).ne' p.ne',one_div,log_inv];field_simp [(log_pos h).ne'];ring
  have H:=((level_log_inverse cp mg gp a).div inc sp.ne').mul pr
  apply (show Tendsto _ _ (𝓝 (C/S)) by simpa only [mul_one] using H).congr'
  filter_upwards [gp,gz.eventually_lt_const zero_lt_one,eventually_gt_atTop 1] with n p one nn
  have h:1<(n:ℝ):=by exact_mod_cast nn
  have l:0<log (1/g n):=log_pos ((one_lt_div p).mpr (by simpa using one))
  change M n*g n/log (1/g n)/((n:ℝ)*g n)*(log (1/g n)/log (n:ℝ))=M n/((n:ℝ)*log (n:ℝ))
  field_simp [p.ne',l.ne',(log_pos h).ne',(zero_lt_one.trans h).ne']
end
end Recurrent.MultiEpoch
