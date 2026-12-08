import Papers.GRAM.Lean.Gaussian
import Mathlib.InformationTheory.KullbackLeibler.Basic

/-! Analytic Gaussian calculations used in Equations (13) and (14). -/

open MeasureTheory ProbabilityTheory InformationTheory
open scoped BigOperators ENNReal NNReal

namespace Gram

theorem variance_ne_zero (v : ℝ) : variance v ≠ 0 := by
  intro h
  exact (Real.exp_pos v).ne' (congrArg (fun s : ℝ≥0 => (s : ℝ)) h)

theorem logNormal_eq_log_pdf (m v x : ℝ) :
    logNormal m v x = Real.log (gaussianPDFReal m (variance v) x) := by
  rw [gaussianPDFReal_def]
  change _ = Real.log ((Real.sqrt (2 * Real.pi * Real.exp v))⁻¹ *
    Real.exp (-(x - m) ^ 2 / (2 * Real.exp v)))
  have hp : 0 < 2 * Real.pi := by positivity
  have hs : 0 < 2 * Real.pi * Real.exp v := mul_pos hp (Real.exp_pos v)
  rw [Real.log_mul (inv_ne_zero (Real.sqrt_pos.2 hs).ne') (Real.exp_pos _).ne',
    Real.log_inv, Real.log_sqrt hs.le, Real.log_mul hp.ne' (Real.exp_pos _).ne', Real.log_exp]
  simp only [Real.log_exp]
  unfold logNormal
  field_simp
  ring

theorem normal_sq_integrable (m v a : ℝ) :
    Integrable (fun x : ℝ => (x - a) ^ 2) (gaussianReal m (variance v)) := by
  have h : MemLp (fun x : ℝ => x - a) 2 (gaussianReal m (variance v)) :=
    (memLp_id_gaussianReal 2).sub (memLp_const a)
  exact h.integrable_sq

theorem normal_sq_expectation (m v a : ℝ) :
    (∫ x, (x - a) ^ 2 ∂gaussianReal m (variance v)) = Real.exp v + (m - a) ^ 2 := by
  let μ := gaussianReal m (variance v)
  have hmean : ∫ x, x ∂μ = m := integral_id_gaussianReal
  have hId : Integrable (fun x : ℝ => x) μ := (memLp_id_gaussianReal 2).integrable (by norm_num)
  have hzero : (∫ x, x - m ∂μ) = 0 := by
    rw [integral_sub hId (integrable_const _), hmean]
    simp [μ]
  have hcenter : (∫ x, (x - m) ^ 2 ∂μ) = Real.exp v := by
    change (∫ x, (x - m) ^ 2 ∂μ) = (variance v : ℝ)
    rw [← variance_fun_id_gaussianReal (μ := m) (v := variance v),
      variance_eq_integral (show AEMeasurable (fun x : ℝ => x) μ from measurable_id.aemeasurable),
      hmean]
  have hs : Integrable (fun x => (x - m) ^ 2) μ := normal_sq_integrable m v m
  have hl : Integrable (fun x => 2 * (m - a) * (x - m)) μ :=
    (hId.sub (integrable_const m)).const_mul (2 * (m - a))
  have h₁ :
      (∫ x, ((x - m) ^ 2 + 2 * (m - a) * (x - m)) + (m - a) ^ 2 ∂μ) =
        (∫ x, (x - m) ^ 2 + 2 * (m - a) * (x - m) ∂μ) + (∫ _, (m - a) ^ 2 ∂μ) :=
    integral_add (hs.add hl) (integrable_const _)
  have h₂ : (∫ x, (x - m) ^ 2 + 2 * (m - a) * (x - m) ∂μ) =
      (∫ x, (x - m) ^ 2 ∂μ) + (∫ x, 2 * (m - a) * (x - m) ∂μ) :=
    integral_add hs hl
  calc
    _ = ∫ x, ((x - m) ^ 2 + 2 * (m - a) * (x - m)) + (m - a) ^ 2 ∂μ := by
      apply integral_congr_ae
      exact ae_of_all _ fun x => by ring
    _ = _ := by
      rw [h₁, h₂, hcenter, integral_const_mul, hzero]
      simp [μ]

theorem logNormal_integrable (mq vq mp vp : ℝ) :
    Integrable (logNormal mp vp) (gaussianReal mq (variance vq)) := by
  unfold logNormal
  exact ((integrable_const _).add ((normal_sq_integrable mq vq mp).div_const _)).neg.div_const _

theorem logNormal_expectation (mq vq mp vp : ℝ) :
    (∫ x, logNormal mp vp x ∂gaussianReal mq (variance vq)) =
      -(Real.log (2 * Real.pi) + vp + (Real.exp vq + (mq - mp) ^ 2) / Real.exp vp) / 2 := by
  unfold logNormal
  rw [integral_div, integral_neg,
    integral_add (integrable_const _) ((normal_sq_integrable mq vq mp).div_const _),
    integral_div, normal_sq_expectation]
  simp

theorem normalKL_eq_expected_log_ratio (mq vq mp vp : ℝ) :
    normalKL mq vq mp vp =
      ∫ x, (logNormal mq vq x - logNormal mp vp x) ∂gaussianReal mq (variance vq) := by
  rw [integral_sub (logNormal_integrable mq vq mq vq) (logNormal_integrable mq vq mp vp),
    logNormal_expectation, logNormal_expectation]
  unfold normalKL
  rw [Real.exp_sub]
  field_simp
  ring

theorem normal_llr (mq vq mp vp : ℝ) :
    llr (gaussianReal mq (variance vq)) (gaussianReal mp (variance vp))
      =ᵐ[gaussianReal mq (variance vq)] fun x => logNormal mq vq x - logNormal mp vp x := by
  let q := gaussianReal mq (variance vq)
  let p := gaussianReal mp (variance vp)
  have hqv : q ≪ volume := gaussianReal_absolutelyContinuous _ (variance_ne_zero _)
  have hvp : volume ≪ p := gaussianReal_absolutelyContinuous' _ (variance_ne_zero _)
  have hchain := Measure.rnDeriv_mul_rnDeriv (κ := volume) (hqv.trans hvp)
  have hqpdf := rnDeriv_gaussianReal mq (variance vq)
  have hppdf := rnDeriv_gaussianReal mp (variance vp)
  filter_upwards [hqv.ae_le hchain, hqv.ae_le hqpdf, hqv.ae_le hppdf] with x hx hq hp
  change q.rnDeriv p x * p.rnDeriv volume x = q.rnDeriv volume x at hx
  rw [hq, hp] at hx
  have hReal := congrArg ENNReal.toReal hx
  rw [ENNReal.toReal_mul, toReal_gaussianPDF, toReal_gaussianPDF] at hReal
  have nz (m v : ℝ) : gaussianPDFReal m (variance v) x ≠ 0 := by
    rw [gaussianPDFReal_def]
    change (Real.sqrt (2 * Real.pi * Real.exp v))⁻¹ *
      Real.exp (-(x - m) ^ 2 / (2 * Real.exp v)) ≠ 0
    positivity
  have hQ := nz mq vq
  have hP := nz mp vp
  change Real.log ((q.rnDeriv p x).toReal) = logNormal mq vq x - logNormal mp vp x
  rw [(eq_div_iff hP).2 hReal, Real.log_div hQ hP, logNormal_eq_log_pdf, logNormal_eq_log_pdf]

theorem normalKL_eq_klDiv (mq vq mp vp : ℝ) :
    normalKL mq vq mp vp =
      (klDiv (gaussianReal mq (variance vq)) (gaussianReal mp (variance vp))).toReal := by
  have h :=
    (gaussianReal_absolutelyContinuous mq (variance_ne_zero vq)).trans
      (gaussianReal_absolutelyContinuous' mp (variance_ne_zero vp))
  rw [toReal_klDiv_of_measure_eq h (by simp), integral_congr_ae (normal_llr mq vq mp vp)]
  exact normalKL_eq_expected_log_ratio mq vq mp vp

theorem gaussianLaw_eval {I : Type*} [Fintype I] (g : Gaussian I) (i : I) :
    (gaussianLaw g).map (Function.eval i) = gaussianReal (g.mean i) (variance (g.logVar i)) := by
  classical
  rw [gaussianLaw, Measure.pi_map_eval]
  simp

theorem gaussianKL_eq_expected_log_ratio {I : Type*} [Fintype I] (q p : Gaussian I) :
    gaussianKL q p = ∫ w, (logGaussian q w - logGaussian p w) ∂gaussianLaw q := by
  classical
  let f (i : I) (x : ℝ) := logNormal (q.mean i) (q.logVar i) x - logNormal (p.mean i) (p.logVar i) x
  have hcomp (i : I) : MeasurePreserving (Function.eval i) (gaussianLaw q)
      (gaussianReal (q.mean i) (variance (q.logVar i))) :=
    ⟨measurable_pi_apply i, gaussianLaw_eval q i⟩
  have hfi (i : I) : Integrable (f i) (gaussianReal (q.mean i) (variance (q.logVar i))) :=
    (logNormal_integrable _ _ _ _).sub (logNormal_integrable _ _ _ _)
  have hsplit (w : I → ℝ) : logGaussian q w - logGaussian p w = ∑ i, f i (w i) := by
    unfold logGaussian
    rw [Finset.sum_sub_distrib]
  simp_rw [hsplit]
  have hi (i : I) : Integrable (fun w => f i (w i)) (gaussianLaw q) :=
    (hcomp i).integrable_comp_of_integrable (hfi i)
  rw [integral_finsetSum _ (fun i _ => hi i)]
  apply Finset.sum_congr rfl
  intro i _
  calc
    _ = ∫ x, f i x ∂gaussianReal (q.mean i) (variance (q.logVar i)) :=
      normalKL_eq_expected_log_ratio _ _ _ _
    _ = _ := by
      rw [← gaussianLaw_eval q i]
      exact integral_map (measurable_pi_apply i).aemeasurable (by
        rw [gaussianLaw_eval]
        exact (hfi i).aestronglyMeasurable)

end Gram
