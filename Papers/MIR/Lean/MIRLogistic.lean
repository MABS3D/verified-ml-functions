import Papers.MIR.Lean.MIRTheory
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.InnerProductSpace.Calculus
namespace Recurrent.MIR
noncomputable section
open Real Filter
open scoped BigOperators Topology InnerProductSpace
def g (x : ℝ) := log (1+exp (-x))
def gp (x : ℝ) := -1/(1+exp x)
def gpp (x : ℝ) := exp x/(1+exp x)^2
theorem g_deriv (x : ℝ) : HasDerivAt g (gp x) x := by
  have H := (((hasDerivAt_id x).neg.exp).const_add 1).log (by dsimp;positivity)
  apply H.congr_deriv
  change (exp (-x)*(-1))/(1+exp (-x))=(-1)/(1+exp x)
  rw [exp_neg]
  field_simp [Real.exp_ne_zero];ring
theorem gp_deriv (x : ℝ) : HasDerivAt gp (gpp x) x := by
  have H := (hasDerivAt_const x (-1:ℝ)).div ((Real.hasDerivAt_exp x).const_add 1) (by positivity)
  apply H.congr_deriv
  unfold gpp;ring
theorem gp_bounds (x : ℝ) : -1 ≤ gp x ∧ gp x ≤ 0 := by
  unfold gp;constructor
  · rw [le_div_iff₀ (by positivity : 0<1+exp x)];linarith [exp_pos x]
  · exact div_nonpos_of_nonpos_of_nonneg (by norm_num) (by positivity)
theorem gpp_bounds (x : ℝ) : 0 ≤ gpp x ∧ gpp x ≤ 1/4 := by
  unfold gpp;constructor
  · positivity
  · rw [div_le_iff₀ (by positivity : 0<(1+exp x)^2)];nlinarith [sq_nonneg (1-exp x)]
theorem g_nonneg (x : ℝ) : 0 ≤ g x := log_nonneg (by linarith [exp_pos (-x)])
theorem g_vanish : Tendsto g atTop (𝓝 0) := by
  have H : Tendsto (fun x : ℝ=>1+exp (-x)) atTop (𝓝 (1+0)) := tendsto_const_nhds.add (tendsto_exp_atBot.comp tendsto_neg_atTop_atBot)
  unfold g
  simpa only [add_zero,log_one,Function.comp_def] using (continuousAt_log (x:=1+0) (by norm_num)).tendsto.comp H
theorem tangent {f df : ℝ→ℝ} (hd : ∀ x,HasDerivAt f (df x) x) (hm : Monotone df) (x y : ℝ) :
    f x+df x*(y-x) ≤ f y := by
  have slope {a b : ℝ} (h : a<b) : ∃ c∈Set.Ioo a b,f b-f a=df c*(b-a) := by
    obtain ⟨c,hc,he⟩:=exists_hasDerivAt_eq_slope f df h (fun t _=>(hd t).continuousAt.continuousWithinAt) (fun t _=>hd t)
    exact ⟨c,hc,((eq_div_iff (sub_ne_zero.mpr h.ne')).mp he).symm⟩
  rcases lt_trichotomy x y with h|rfl|h
  · obtain ⟨c,hc,he⟩:=slope h;linarith [mul_le_mul_of_nonneg_right (hm hc.1.le) (sub_nonneg.mpr h.le)]
  · simp
  · obtain ⟨c,hc,he⟩:=slope h;linarith [mul_le_mul_of_nonneg_right (hm hc.2.le) (sub_nonneg.mpr h.le)]
theorem g_tangent (x y : ℝ) : g x+gp x*(y-x) ≤ g y :=
  tangent g_deriv (monotone_of_hasDerivAt_nonneg gp_deriv fun t=>(gpp_bounds t).1) x y
theorem g_mid (x y : ℝ) : g ((x+y)/2) ≤ (g x+g y)/2 := by
  nlinarith only [g_tangent ((x+y)/2) x,g_tangent ((x+y)/2) y]
theorem g_quadratic (z : ℝ) : g z ≤ g 0-z/2+z^2/8 := by
  let f:=fun x : ℝ=>g 0-x/2+x^2/8-g x
  let df:=fun x : ℝ=>-1/2+x/4-gp x
  have H (x) : HasDerivAt f (df x) x := by
    apply ((((hasDerivAt_const x (g 0)).sub ((hasDerivAt_id x).div_const 2)).add (((hasDerivAt_id x).pow 2).div_const 8)).sub (g_deriv x)).congr_deriv
    dsimp [df];ring
  have D (x) : HasDerivAt df (1/4-gpp x) x := by
    exact ((((hasDerivAt_id x).div_const 4).const_add (-1/2)).sub (gp_deriv x))
  have K:=tangent H (monotone_of_hasDerivAt_nonneg D fun t=>sub_nonneg.mpr (gpp_bounds t).2) 0 z
  dsimp [f,df,gp] at K;simp only [exp_zero] at K;linarith

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n : ℕ}
def empLog (W : Fin n→E) (β ρ : ℝ) (b : E) := (β/(n:ℝ))*∑ i,g ⟪W i,b⟫_ℝ + (ρ/2)*‖b‖^2
def jointLog (W : Fin n→E) (α β ρ : ℝ) (pen : (Fin n→ℝ)→ℝ) (v : Fin n→ℝ) (b : E) :=
    empLog W β ρ b + (α/(n:ℝ))*∑ i,g (v i+⟪W i,b⟫_ℝ) + (β/(n:ℝ))*∑ i,g (v i) + pen v

theorem log_gap (W : Fin n→E) {β ρ : ℝ} (hb : 0 ≤ β) {z : E}
    (hmin : ∀ y,empLog W β ρ z ≤ empLog W β ρ y) (b : E) :
    ρ/4*‖b-z‖^2 ≤ empLog W β ρ b-empLog W β ρ z := by
  let mid : E:=(1/2:ℝ) • (b+z)
  have he (i) : ⟪W i,mid⟫_ℝ=(⟪W i,b⟫_ℝ+⟪W i,z⟫_ℝ)/2 := by simp [mid,inner_add_right,real_inner_smul_right];ring
  have hsum:=Finset.sum_le_sum (s:=Finset.univ) (fun i _=>g_mid ⟪W i,b⟫_ℝ ⟪W i,z⟫_ℝ)
  rw [←Finset.sum_div,Finset.sum_add_distrib] at hsum
  have hnorm : ‖mid‖^2=(‖b‖^2+‖z‖^2)/2-‖b-z‖^2/4 := by
    rw [show ‖mid‖ = 1/2*‖b+z‖ by rw [show mid=(1/2:ℝ) • (b+z) from rfl,norm_smul,Real.norm_eq_abs,abs_of_nonneg (by norm_num : (0:ℝ) ≤ 1/2)],mul_pow,norm_add_sq_real,norm_sub_sq_real];ring
  have H:=hmin mid;unfold empLog at H ⊢
  simp_rw [he] at H;rw [hnorm] at H
  nlinarith only [H,mul_le_mul_of_nonneg_left hsum (div_nonneg hb (Nat.cast_nonneg n))]

omit [InnerProductSpace ℝ E] in
theorem minimizer_from_comparison {U : Type*} (F : E→ℝ) (J : ℕ→U→E→ℝ) (b : ℕ→E) (v : ℕ→U)
    (z : E) {c : ℝ} (hc : 0<c) (gap : ∀ x,c*‖x-z‖^2 ≤ F x-F z)
    (lower : ∀ m u x,F x ≤ J m u x) (amin : ∀ m u x,J m (v m) (b m) ≤ J m u x)
    (approach : ∀ ε : ℝ,0<ε→∃ u,∀ᶠ m in atTop,J m u z < F z+ε) :
    Tendsto b atTop (𝓝 z) := by
  rw [Metric.tendsto_nhds]
  intro ε he
  obtain ⟨u,hu⟩:=approach (c*ε^2) (mul_pos hc (sq_pos_of_pos he))
  filter_upwards [hu] with m hm
  rw [dist_eq_norm]
  by_contra hb
  have H:=mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith [norm_nonneg (b m-z)]) (le_of_not_gt hb)) hc.le
  linarith only [H,gap (b m),lower m (v m) (b m),amin m u z,hm]

/-- Fixed-score vanishing penalty follows from C.3. In signed coordinates v=Y⊙u,
choosing the constant v=T is exactly u=T Y in the original coordinates. -/
theorem logistic_minimizers (W : Fin n→E) {α β ρ : ℝ} (ha : 0 ≤ α) (hb : 0 ≤ β) (hr : 0<ρ)
    (pen : ℕ→(Fin n→ℝ)→ℝ) (hp : ∀ m u,0 ≤ pen m u)
    (hvan : ∀ u,Tendsto (fun m=>pen m u) atTop (𝓝 0))
    (b : ℕ→E) (v : ℕ→Fin n→ℝ) (z : E) (hz : ∀ x,empLog W β ρ z ≤ empLog W β ρ x)
    (amin : ∀ m u x,jointLog W α β ρ (pen m) (v m) (b m) ≤ jointLog W α β ρ (pen m) u x) :
    Tendsto b atTop (𝓝 z) := by
  apply minimizer_from_comparison (empLog W β ρ) (fun m=>jointLog W α β ρ (pen m)) b v z
    (by positivity : 0<ρ/4) (log_gap W hb hz) _ amin
  · intro ε he
    let extra:=fun T : ℝ=>(α/(n:ℝ))*∑ i,g (T+⟪W i,z⟫_ℝ)+(β/(n:ℝ))*∑ _i : Fin n,g T
    have H (i : Fin n) : Tendsto (fun T : ℝ=>g (T+⟪W i,z⟫_ℝ)) atTop (𝓝 0) :=
      g_vanish.comp (tendsto_atTop_add_const_right _ _ tendsto_id)
    have A : Tendsto extra atTop (𝓝 0) := by
      simpa [extra] using ((tendsto_finsetSum Finset.univ (fun i _=>H i)).const_mul (α/(n:ℝ))).add
        ((tendsto_finsetSum (Finset.univ : Finset (Fin n)) (fun _ _=>g_vanish)).const_mul (β/(n:ℝ)))
    obtain ⟨T,hT⟩ := (A.eventually_lt_const (show 0<ε/2 by linarith)).exists
    refine ⟨fun _=>T,?_⟩
    filter_upwards [(hvan (fun _=>T)).eventually_lt_const (show 0<ε/2 by linarith)] with m hm
    dsimp [extra] at hT;unfold jointLog;linarith
  · intro m u x;unfold jointLog
    linarith [mul_nonneg (div_nonneg ha (Nat.cast_nonneg n)) (Finset.sum_nonneg (s:=Finset.univ) (fun i _=>g_nonneg (u i+⟪W i,x⟫_ℝ))),
      mul_nonneg (div_nonneg hb (Nat.cast_nonneg n)) (Finset.sum_nonneg (s:=Finset.univ) (fun i _=>g_nonneg (u i))),hp m u]

end
end Recurrent.MIR
