import Papers.MultiEpochSGD.Lean.MultiEpochRateWindow
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics

def rounds (K : ℕ→ℕ) (n : ℕ) : ℝ := (K n:ℝ)*(n:ℝ)
def refRate (μ T : ℝ) := log T/(2*μ*T)
def cutoff (n : ℕ) := (n:ℝ)^(-(15/16:ℝ))

theorem rounds_grow (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) : Tendsto (rounds K) atTop atTop := by
  apply tendsto_atTop_mono' atTop _ (tendsto_natCast_atTop_atTop (R:=ℝ))
  filter_upwards [hk] with n hn
  exact le_mul_of_one_le_left (Nat.cast_nonneg n) (by exact_mod_cast hn)

theorem log_rpow_zero {r : ℝ} (hr : 0<r) : Tendsto (fun t : ℝ=>log t/t^r) atTop (𝓝 0) :=
  (isLittleO_log_rpow_atTop hr).tendsto_div_nhds_zero

theorem refRate_zero {μ : ℝ} (_hm : 0<μ) : Tendsto (refRate μ) atTop (𝓝 0) := by
  have H:=(log_rpow_zero (show (0:ℝ)<1 by norm_num)).div_const (2*μ)
  refine (show Tendsto (fun t : ℝ=>log t/t/(2*μ)) atTop (𝓝 0) by simpa only [rpow_one,zero_div] using H).congr ?_
  intro t;dsimp only [refRate];ring

theorem refRate_adm {μ D : ℝ} (hm : 0<μ) (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    ∀ᶠ n in atTop,0<K n ∧ 0<n ∧ 0<refRate μ (rounds K n) ∧ refRate μ (rounds K n)*D^2 ≤ 1 ∧
      1 ≤ rounds K n*refRate μ (rounds K n) := by
  have top:=rounds_grow K hk
  have rz:=((refRate_zero hm).comp top).mul_const (D^2)
  have st:∀ᶠ n in atTop,refRate μ (rounds K n)*D^2 ≤ 1:=(show Tendsto (fun n=>refRate μ (rounds K n)*D^2) atTop (𝓝 0) by simpa only [Function.comp_apply,zero_mul] using rz).eventually_le_const (by norm_num)
  filter_upwards [hk,eventually_gt_atTop 0,top.eventually_gt_atTop 1,(tendsto_log_atTop.comp top).eventually_ge_atTop (2*μ),st] with n h hn tp lt cap
  have t0:0<rounds K n:=zero_lt_one.trans tp
  have pos:0<refRate μ (rounds K n):=div_pos (log_pos tp) (by positivity)
  refine ⟨h,hn,pos,cap,?_⟩
  have E:rounds K n*refRate μ (rounds K n)=log (rounds K n)/(2*μ):=by unfold refRate;field_simp
  rw [E,le_div_iff₀ (by positivity)];simpa using lt

theorem refRate_scale {μ A : ℝ} (hm : 0<μ) (ap : 0 ≤ A) (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    Tendsto (fun n=>refRate μ (rounds K n)*(K n)*(rounds K n)^(3/4:ℝ)) atTop (𝓝 0) := by
  have top:=rounds_grow K hk
  have hi:=((log_rpow_zero (show (0:ℝ)<3/20 by norm_num)).comp top).const_mul (A/(2*μ))
  apply squeeze_zero' _ _ (show Tendsto (fun n=>A/(2*μ)*(log (rounds K n)/(rounds K n)^(3/20:ℝ))) atTop (𝓝 0) by simpa only [Function.comp_apply,mul_zero] using hi)
  · filter_upwards [refRate_adm (D:=0) hm K hk] with n h;exact mul_nonneg (mul_nonneg h.2.2.1.le (Nat.cast_nonneg _)) (rpow_nonneg (by dsimp only [rounds];positivity) _)
  · filter_upwards [growth,hk,top.eventually_gt_atTop 1] with n hg h tp
    let T:=rounds K n
    have pos:0<T:=zero_lt_one.trans tp
    have log0:0 ≤ log T:=log_nonneg tp.le
    have nT:(n:ℝ) ≤ T:=le_mul_of_one_le_left (Nat.cast_nonneg n) (by exact_mod_cast h)
    have cap:=hg.trans (mul_le_mul_of_nonneg_left (rpow_le_rpow (Nat.cast_nonneg n) nT (by norm_num : (0:ℝ) ≤ 1/10)) ap)
    have V:=mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left cap (show 0 ≤ refRate μ T from div_nonneg log0 (by positivity))) (rpow_nonneg pos.le (3/4:ℝ))
    refine V.trans_eq ?_
    change refRate μ T*(A*T^(1/10:ℝ))*T^(3/4:ℝ)=A/(2*μ)*(log T/T^(3/20:ℝ))
    have R:T^(1/10:ℝ)*T^(3/4:ℝ)*T^(3/20:ℝ)=T:=by rw [←rpow_add pos,←rpow_add pos];norm_num
    unfold refRate;field_simp [pos.ne',hm.ne',(rpow_pos_of_pos pos (3/20:ℝ)).ne'];nlinarith only [congrArg (fun r : ℝ=>A*log T*r) R]

theorem cutoff_scale {A : ℝ} (ap : 0<A) (K : ℕ→ℕ) (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ))
    (η : ℕ→ℝ) (low : ∀ᶠ n in atTop,0 ≤ η n ∧ η n ≤ cutoff n) :
    Tendsto (fun n=>η n*(K n)*(rounds K n)^(3/4:ℝ)) atTop (𝓝 0) := by
  let C:=A*A^(3/4:ℝ)
  have hi:=((tendsto_rpow_neg_atTop (by norm_num : (0:ℝ)<1/80)).comp tendsto_natCast_atTop_atTop).const_mul C
  apply squeeze_zero' _ _ (show Tendsto (fun n : ℕ=>C*(n:ℝ)^(-(1/80:ℝ))) atTop (𝓝 0) by simpa only [Function.comp_apply,mul_zero] using hi)
  · filter_upwards [low] with n h;exact mul_nonneg (mul_nonneg h.1 (Nat.cast_nonneg _)) (rpow_nonneg (by dsimp only [rounds];positivity) _)
  · filter_upwards [growth,low,eventually_gt_atTop 0] with n hg he hn
    have np:0<(n:ℝ):=by exact_mod_cast hn
    have G:=mul_le_mul_of_nonneg_right hg np.le
    have r0:0 ≤ rounds K n:=mul_nonneg (Nat.cast_nonneg _) np.le
    have H:=mul_le_mul (mul_le_mul he.2 hg (Nat.cast_nonneg _) (rpow_nonneg np.le _))
      (rpow_le_rpow r0 G (by norm_num : (0:ℝ) ≤ 3/4)) (rpow_nonneg r0 _) (by unfold cutoff;positivity)
    refine H.trans_eq ?_
    change (n:ℝ)^(-(15/16:ℝ))*(A*(n:ℝ)^(1/10:ℝ))*(A*(n:ℝ)^(1/10:ℝ)*n)^(3/4:ℝ)=C*(n:ℝ)^(-(1/80:ℝ))
    rw [mul_rpow (by positivity) np.le,mul_rpow ap.le (rpow_nonneg np.le _),←rpow_mul np.le]
    have E:(n:ℝ)^(-(15/16:ℝ))*(n:ℝ)^(1/10:ℝ)*(n:ℝ)^((1/10:ℝ)*(3/4:ℝ))*(n:ℝ)^(3/4:ℝ)=(n:ℝ)^(-(1/80:ℝ)):=by
      rw [←rpow_add np,←rpow_add np,←rpow_add np];norm_num
    dsimp only [C];linear_combination A*A^(3/4:ℝ)*E
end
end Recurrent.MultiEpoch
