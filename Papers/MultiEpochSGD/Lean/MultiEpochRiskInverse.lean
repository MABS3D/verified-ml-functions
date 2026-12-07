import Papers.MultiEpochSGD.Lean.MultiEpochMinPositive
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics

def firstMatch (f : ℕ→ℝ) (y : ℝ) : ℕ :=
  by classical exact if h:∃ m,f m ≤ y then Nat.find h else 0

theorem match_spec {f : ℕ→ℝ} {y : ℝ} (h : ∃ m,f m ≤ y) :
    f (firstMatch f y) ≤ y ∧ ∀ j<firstMatch f y,y<f j := by
  classical
  rw [firstMatch,dif_pos h];exact ⟨Nat.find_spec h,fun _ hj=>lt_of_not_ge (Nat.find_min h hj)⟩

theorem risk_match_grows {f g : ℕ→ℝ} (fp : ∀ i,0<f i) (fz : Tendsto f atTop (𝓝 0)) (gz : Tendsto g atTop (𝓝 0))
    (gp : ∀ᶠ n in atTop,0<g n) :
    Tendsto (fun n=>firstMatch f (g n)) atTop atTop ∧ ∀ᶠ n in atTop,∃ m,f m ≤ g n := by
  have E:∀ᶠ n in atTop,∃ m,f m ≤ g n:=gp.mono (fun n h=>(fz.eventually_le_const h).exists)
  let m:=fun n=>firstMatch f (g n)
  have excl (i : ℕ) : ∀ᶠ n in atTop,i<m n:=by
    induction i with
    | zero=>
      filter_upwards [E,gz.eventually_lt_const (fp 0)] with n en gn
      have H:= (match_spec en).1
      by_contra! h;have eq:m n=0:=by omega
      change f (m n) ≤ _ at H;rw [eq] at H;exact (not_le_of_gt gn) H
    | succ i ih=>
      filter_upwards [E,ih,gz.eventually_lt_const (fp (i+1))] with n en J gn
      have H: f (m n) ≤ g n:=(match_spec en).1
      by_contra! h;have eq:m n=i+1:=by omega
      rw [eq] at H;exact (not_le_of_gt gn) H
  exact ⟨tendsto_atTop.mpr (fun i=>(excl i).mono fun _ h=>h.le),E⟩

theorem source_zero {f : ℕ→ℝ} {C : ℝ} (h : Tendsto (fun m : ℕ=>(m:ℝ)/log (m:ℝ)*f m) atTop (𝓝 C)) :
    Tendsto f atTop (𝓝 0) := by
  have L:Tendsto (fun m : ℕ=>log (m:ℝ)/(m:ℝ)) atTop (𝓝 0):=by
    simpa only [Function.comp_def,rpow_one] using (log_rpow_zero (show (0:ℝ)<1 by norm_num)).comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  apply (show Tendsto _ _ (𝓝 (0:ℝ)) by simpa only [mul_zero] using h.mul L).congr'
  filter_upwards [eventually_gt_atTop 1] with m hm
  have mp:1<(m:ℝ):=by exact_mod_cast hm
  field_simp [(log_pos mp).ne',(zero_lt_one.trans mp).ne']

/-- Inverts the minimum in Definition 3.1 without assuming the optimized one-pass
risk is monotone. Strict positivity handles every fixed finite sample size. -/
theorem crossing_level {f g : ℕ→ℝ} {C : ℝ} (fp : ∀ i,0<f i)
    (source : Tendsto (fun m : ℕ=>(m:ℝ)/log (m:ℝ)*f m) atTop (𝓝 C))
    (gz : Tendsto g atTop (𝓝 0)) (gp : ∀ᶠ n in atTop,0<g n) :
    let m:=fun n=>firstMatch f (g n)
    Tendsto (fun n=>(m n:ℝ)/log (m n:ℝ)*g n) atTop (𝓝 C) := by
  let m:=fun n=>firstMatch f (g n);let u:=fun n=>m n-1
  obtain ⟨mg,E⟩:=risk_match_grows fp (source_zero source) gz gp
  have ug:Tendsto u atTop atTop:=by
    apply tendsto_atTop.mpr;intro b;filter_upwards [mg.eventually_ge_atTop (b+1)] with n h
    change b ≤ m n-1;change b+1 ≤ m n at h;omega
  have im:Tendsto (fun n=>1/(u n:ℝ)) atTop (𝓝 0):=tendsto_one_div_atTop_nhds_zero_nat.comp ug
  have ratio:Tendsto (fun n=>(m n:ℝ)/(u n:ℝ)) atTop (𝓝 1):=by
    apply (show Tendsto (fun n=>1+1/(u n:ℝ)) atTop (𝓝 1) by simpa only [add_zero] using im.const_add 1).congr'
    filter_upwards [mg.eventually_gt_atTop 2] with n h
    change 2<m n at h
    have eq:m n=u n+1:=by dsimp only [u];omega
    have un:0<(u n:ℝ):=by exact_mod_cast (show 0<u n by dsimp only [u];omega)
    rw [eq,Nat.cast_succ];field_simp
  have lo:Tendsto (fun n=>(m n:ℝ)/log (m n:ℝ)*f (m n)) atTop (𝓝 C):=source.comp mg
  have hi:Tendsto (fun n=>((u n:ℝ)/log (u n:ℝ)*f (u n))*((m n:ℝ)/(u n:ℝ))) atTop (𝓝 C):=by
    simpa only [Function.comp_def,mul_one] using (source.comp ug).mul ratio
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' lo hi
  · filter_upwards [E,mg.eventually_gt_atTop 2] with n en h
    have p:1<(m n:ℝ):=by exact_mod_cast (show 1<m n from lt_trans (by decide) h)
    exact mul_le_mul_of_nonneg_left (match_spec en).1 (div_nonneg (zero_le_one.trans p.le) (log_pos p).le)
  · filter_upwards [E,mg.eventually_gt_atTop 2,gp] with n en h gpos
    change 2<m n at h
    have U:1<(u n:ℝ):=by exact_mod_cast (show 1<u n by dsimp only [u];omega)
    have um:u n<m n:=by dsimp only [u];omega
    have ur:(u n:ℝ) ≤ m n:=by exact_mod_cast um.le
    have lp:0<log (u n:ℝ):=log_pos U
    have mp:0<(m n:ℝ):=zero_lt_one.trans_le (U.le.trans ur)
    have LM:=log_le_log (zero_lt_one.trans U) ur
    have H:=div_le_div_of_nonneg_left mp.le lp LM
    have Y: g n ≤ f (u n):=(match_spec en).2 _ um |>.le
    apply (mul_le_mul H Y gpos.le (div_nonneg mp.le lp.le)).trans_eq
    field_simp [(zero_lt_one.trans U).ne',lp.ne']
end
end Recurrent.MultiEpoch
