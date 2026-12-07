import Papers.MIR.Lean.MIRWeakMask
namespace Recurrent.MIR
noncomputable section
open Real MeasureTheory Filter
open scoped BigOperators Topology InnerProductSpace
variable {U V Ω : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Φ* (Φ Φ*)⁻¹ u is the minimum-norm feasible parameter. adj and inv are
the adjoint identity and the right-inverse equation for the training Gram. -/
theorem gram_minimum (A : U→ₗ[ℝ] V) (AT : V→ₗ[ℝ] U) (K : V→ₗ[ℝ] V)
    (adj : ∀ x y,⟪AT x,y⟫_ℝ=⟪x,A y⟫_ℝ) (inv : ∀ u,A (AT (K u))=u) (u : V) :
    A (AT (K u))=u ∧ ‖AT (K u)‖^2=⟪K u,u⟫_ℝ ∧
    ∀ w,A w=u→‖w‖^2=‖AT (K u)‖^2+‖w-AT (K u)‖^2 := by
  refine ⟨inv u,?_,?_⟩
  · rw [←real_inner_self_eq_norm_sq,adj,inv]
  · intro w hw
    have H := adj (K u) (w-AT (K u));rw [map_sub,hw,inv,sub_self,inner_zero_right] at H
    rw [inner_sub_right,real_inner_self_eq_norm_sq] at H
    rw [norm_sub_sq_real,real_inner_comm (AT (K u)) w];linarith
variable [MeasurableSpace Ω]
theorem validation_continuous (P : Measure Ω) [IsProbabilityMeasure P] (W : Ω→V) (hi : Integrable W P)
    {B : ℝ} (hB : 0 ≤ B) (hb : ∀ᵐ ω ∂P,‖W ω‖ ≤ B) : Continuous (valLog P W) := by
  apply LipschitzWith.continuous (K:=⟨B,hB⟩)
  apply LipschitzWith.of_dist_le_mul;intro b z
  change dist (valLog P W b) (valLog P W z) ≤ B*dist b z
  rw [Real.dist_eq,dist_eq_norm];exact valLog_diff P W hi hb b z
theorem logistic_gain_eventually [CompleteSpace V] (P : Measure Ω) [IsProbabilityMeasure P] (W : Ω→V)
    (hi : Integrable W P) {B : ℝ} (hB : 0 ≤ B) (hb : ∀ᵐ ω ∂P,‖W ω‖ ≤ B) (clean mir : ℕ→V) (z : V)
    (hc : Tendsto clean atTop (𝓝 0)) (hm : Tendsto mir atTop (𝓝 z))
    (align : B^2/4*‖z‖^2 < ⟪z,(∫ ω,W ω ∂P)⟫_ℝ) :
    (∀ᶠ m in atTop,valLog P W (mir m)<valLog P W (clean m)) ∧
      Tendsto (fun m=>valLog P W (clean m)-valLog P W (mir m)) atTop (𝓝 (g 0-valLog P W z)) := by
  have K:=valLog_quadratic P W hi hb z
  have h0 : valLog P W 0=g 0 := by simp [valLog,inner_zero_left]
  have C:=validation_continuous P W hi hB hb
  have hlt : valLog P W z < valLog P W 0 := by rw [h0];linarith
  simpa only [h0] using validation_eventually (valLog P W) mir clean z 0 hm hc C.continuousAt C.continuousAt hlt
end
end Recurrent.MIR
