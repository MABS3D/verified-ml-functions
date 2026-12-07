import Papers.MIR.Lean.MIRTheory
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.MeasureTheory.Function.L2Space

namespace Recurrent.MIR
open MeasureTheory ProbabilityTheory Filter
open scoped BigOperators NNReal InnerProductSpace
noncomputable section
/-- Lower-tail Hoeffding, written for a strictly positive empirical sum. -/
theorem empirical_positive {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] {n : ℕ} (hn : 0 < n) (X : Fin n → Ω → ℝ)
    (hi : iIndepFun X P) (hm : ∀ i, Measurable (X i)) {a B : ℝ} (ha : 0 < a) (hB : 0 < B)
    (hb : ∀ i, ∀ᵐ ω ∂P, |X i ω| ≤ B) (he : ∀ i, ∫ ω, X i ω ∂P = a) :
    1 - Real.exp (-((n:ℝ)*a^2)/(2*B^2)) ≤ P.real {ω | 0 < ∑ i, X i ω} := by
  let c : ℝ≥0 := (‖B - -B‖₊ / 2)^2
  have hc : (c:ℝ) = B^2 := by
    push_cast [c]
    rw [Real.norm_eq_abs, abs_of_nonneg (by linarith : 0 ≤ B - -B)]
    ring
  let Y := fun (i : Fin n) (ω : Ω) => a - X i ω
  have hI : iIndepFun Y P := hi.comp (fun _ x => a-x) (fun _ => measurable_const.sub measurable_id)
  have hG (i : Fin n) : HasSubgaussianMGF (Y i) c P := by
    have H := hasSubgaussianMGF_of_mem_Icc (μ := P) (X := fun ω => -(X i ω))
      (a := -B) (b := B) (hm i).neg.aemeasurable (by
        filter_upwards [hb i] with ω h
        obtain ⟨hl,hu⟩ := abs_le.mp h
        exact ⟨by linarith, by linarith⟩)
    simpa [Y, integral_neg, he i, c, sub_eq_add_neg, add_comm] using H
  have N : (0:ℝ) < n := by exact_mod_cast hn
  have H := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun (s := Finset.univ)
    (c := fun _ => c) hI (fun i _ => hG i) (mul_nonneg N.le ha.le)
  have sets : {ω | (n:ℝ)*a ≤ ∑ i, Y i ω} = {ω | 0 < ∑ i, X i ω}ᶜ := by
    ext ω
    simp [Y, Finset.sum_sub_distrib]
  rw [sets, probReal_compl_eq_one_sub (measurableSet_lt measurable_const (Finset.measurable_sum _ fun i _ => hm i))] at H
  have expo : -((n:ℝ)*a)^2 / (2 * ∑ _i : Fin n, (c:ℝ)) = -((n:ℝ)*a^2)/(2*B^2) := by
    simp [hc]
    field_simp
  simp only [NNReal.coe_sum] at H
  rw [expo] at H
  linarith
/-- C.7. W i is the signed feature Yᵢ Sᵢ, μ its common population mean. -/
theorem empirical_signal {Ω E : Type*} [MeasurableSpace Ω] [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E] [MeasurableSpace E] [BorelSpace E]
    (P : Measure Ω) [IsProbabilityMeasure P] {n : ℕ} (hn : 0 < n)
    (W : Fin n → Ω → E) (hi : iIndepFun W P) (hm : ∀ i, Measurable (W i))
    (hf : ∀ i, Integrable (W i) P) (μ : E) (hμ : μ ≠ 0)
    (he : ∀ i, ∫ ω, W i ω ∂P = μ) (B : ℝ) (hB : 0 < B)
    (hb : ∀ i, ∀ᵐ ω ∂P, ‖W i ω‖ ≤ B) :
    1 - Real.exp (-((n:ℝ)*‖μ‖^2)/(2*B^2)) ≤
      P.real {ω | 0 < ⟪μ, ((n:ℝ)⁻¹ • ∑ i, W i ω)⟫_ℝ} := by
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hμ' := norm_pos_iff.mpr hμ
  let X := fun i ω => ⟪μ, W i ω⟫_ℝ
  have pr : Measurable (fun x : E => ⟪μ,x⟫_ℝ) := (innerSL ℝ μ).continuous.measurable
  have H := empirical_positive P hn X (hi.comp (fun _ x => ⟪μ,x⟫_ℝ) (fun _ => pr))
    (fun i => pr.comp (hm i)) (sq_pos_of_pos hμ') (mul_pos hμ' hB)
    (fun i => by filter_upwards [hb i] with ω h using (abs_real_inner_le_norm μ _).trans (mul_le_mul_of_nonneg_left h (norm_nonneg μ)))
    (fun i => by simp [X, integral_inner (hf i), he i])
  have e : -((n:ℝ)*(‖μ‖^2)^2)/(2*(‖μ‖*B)^2) = -((n:ℝ)*‖μ‖^2)/(2*B^2) := by field_simp
  rw [e] at H
  simpa [X, real_inner_smul_right, inner_sum, inv_pos.mpr hn', mul_pos_iff_of_pos_left] using H
end
end Recurrent.MIR
