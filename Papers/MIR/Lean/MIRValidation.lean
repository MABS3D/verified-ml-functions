import Papers.MIR.Lean.MIRSquareLimit
import Papers.MIR.Lean.MIRConcentration
namespace Recurrent.MIR
noncomputable section
open Real MeasureTheory Filter
open scoped BigOperators Topology NNReal InnerProductSpace
variable {E Ω : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    [MeasurableSpace Ω] {n : ℕ}

theorem g_lipschitz : LipschitzWith 1 g := by
  apply lipschitzWith_of_nnnorm_deriv_le (fun x=>(g_deriv x).differentiableAt);intro x
  change ‖deriv g x‖ ≤ (1:ℝ)
  rw [(g_deriv x).deriv,Real.norm_eq_abs]
  exact abs_le.mpr ⟨(gp_bounds x).1,(gp_bounds x).2.trans zero_le_one⟩
theorem gp_lipschitz : LipschitzWith (1/4) gp := by
  apply lipschitzWith_of_nnnorm_deriv_le (fun x=>(gp_deriv x).differentiableAt);intro x
  change ‖deriv gp x‖ ≤ ((1/4:ℝ≥0):ℝ)
  rw [(gp_deriv x).deriv,Real.norm_eq_abs,abs_of_nonneg (gpp_bounds x).1]
  simpa using (gpp_bounds x).2

def valLog (P : Measure Ω) (W : Ω→E) (b : E) := ∫ ω,g ⟪b,W ω⟫_ℝ ∂P
omit [CompleteSpace E] in
theorem valLog_integrable (P : Measure Ω) [IsProbabilityMeasure P] (W : Ω→E)
    (hi : Integrable W P) (b : E) : Integrable (fun ω=>g ⟪b,W ω⟫_ℝ) P := by
  have xi : Integrable (fun ω=>⟪b,W ω⟫_ℝ) P := (innerSL ℝ b).integrable_comp hi
  have H := xi.norm.add (integrable_const |g 0| : Integrable (fun _ : Ω=>|g 0|) P)
  apply H.mono' (g_lipschitz.continuous.comp_aestronglyMeasurable xi.aestronglyMeasurable)
  filter_upwards with ω
  have K:=g_lipschitz.dist_le_mul ⟪b,W ω⟫_ℝ 0
  simp only [NNReal.coe_one,one_mul,Real.dist_eq,sub_zero] at K
  exact (abs_le.mpr ⟨by linarith [(abs_nonneg ⟪b,W ω⟫_ℝ),(abs_nonneg (g 0)),g_nonneg ⟪b,W ω⟫_ℝ],
    by linarith [(abs_le.mp K).2,le_abs_self (g 0)]⟩ : |g ⟪b,W ω⟫_ℝ| ≤ |⟪b,W ω⟫_ℝ|+|g 0|)

theorem valLog_quadratic (P : Measure Ω) [IsProbabilityMeasure P] (W : Ω→E) (hi : Integrable W P)
    {B : ℝ} (hb : ∀ᵐ ω ∂P,‖W ω‖ ≤ B) (b : E) :
    valLog P W b ≤ g 0-⟪b,(∫ ω,W ω ∂P)⟫_ℝ/2+B^2*‖b‖^2/8 := by
  have xi : Integrable (fun ω=>⟪b,W ω⟫_ℝ) P := (innerSL ℝ b).integrable_comp hi
  have rhs : Integrable (fun ω=>g 0-⟪b,W ω⟫_ℝ/2+B^2*‖b‖^2/8) P := ((integrable_const _).sub (xi.div_const 2)).add (integrable_const _)
  have H:=integral_mono_ae (valLog_integrable P W hi b) rhs (by
    filter_upwards [hb] with ω ho
    have X:=(abs_real_inner_le_norm b (W ω)).trans (mul_le_mul_of_nonneg_left ho (norm_nonneg _))
    have Z:=sq_le_sq' (abs_le.mp X).1 (abs_le.mp X).2
    nlinarith only [Z,g_quadratic ⟪b,W ω⟫_ℝ])
  unfold valLog;refine H.trans_eq ?_
  have hs : Integrable (fun x=>g 0-⟪b,W x⟫_ℝ/2) P := (integrable_const _).sub (xi.div_const 2)
  rw [integral_add hs (integrable_const (B^2*‖b‖^2/8)),
      integral_sub (integrable_const _) (xi.div_const 2),integral_div,integral_inner hi]
  simp

omit [CompleteSpace E] in
theorem valLog_diff (P : Measure Ω) [IsProbabilityMeasure P] (W : Ω→E) (hi : Integrable W P)
    {B : ℝ} (hb : ∀ᵐ ω ∂P,‖W ω‖ ≤ B) (b z : E) : |valLog P W b-valLog P W z| ≤ B*‖b-z‖ := by
  unfold valLog;rw [←integral_sub (valLog_integrable P W hi b) (valLog_integrable P W hi z)]
  have H:=norm_integral_le_integral_norm (μ:=P) (fun ω=>g ⟪b,W ω⟫_ℝ-g ⟪z,W ω⟫_ℝ)
  have R:=integral_mono_ae ((valLog_integrable P W hi b).sub (valLog_integrable P W hi z)).norm
    (integrable_const (B*‖b-z‖)) (by
      filter_upwards [hb] with ω ho
      have K:=g_lipschitz.dist_le_mul ⟪b,W ω⟫_ℝ ⟪z,W ω⟫_ℝ
      simp only [NNReal.coe_one,one_mul,Real.dist_eq,←inner_sub_left] at K
      exact K.trans ((abs_real_inner_le_norm _ _).trans (by simpa only [mul_comm] using mul_le_mul_of_nonneg_left ho (norm_nonneg (b-z)))))
  simpa using H.trans R

theorem validation_eventually {T : Type*} [TopologicalSpace T] (R : T→ℝ) (x y : ℕ→T) (z w : T)
    (hz : Tendsto x atTop (𝓝 z)) (hw : Tendsto y atTop (𝓝 w)) (cz : ContinuousAt R z) (cw : ContinuousAt R w)
    (gap : R z<R w) : (∀ᶠ m in atTop,R (x m)<R (y m)) ∧
    Tendsto (fun m=>R (y m)-R (x m)) atTop (𝓝 (R w-R z)) :=
  by
  obtain ⟨mid,hm,hm'⟩:=exists_between gap
  exact ⟨((cz.tendsto.comp hz).eventually_lt_const hm).and ((cw.tendsto.comp hw).eventually_const_lt hm') |>.mono (fun _ h=>h.1.trans h.2),
    (cw.tendsto.comp hw).sub (cz.tendsto.comp hz)⟩

/-- Population square gain with matched moments, from the normal equation tested at b. -/
theorem matched_square_gain {ρ η β v m q : ℝ} (hr : 0<ρ) (hb : 0<β) (heta : β ≤ η)
    (norm2 : 0<v) (semi : 0 ≤ q) (normal : ρ*v+η*q=β*m) : 0<2*m-q := by
  have H : 0<β*(m-q) := by nlinarith only [normal,mul_pos hr norm2,mul_nonneg (sub_nonneg.mpr heta) semi]
  have z : 0<m-q := pos_of_mul_pos_right H hb.le
  linarith

end
end Recurrent.MIR
