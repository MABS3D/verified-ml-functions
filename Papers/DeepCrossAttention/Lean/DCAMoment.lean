import Papers.DeepCrossAttention.Lean.DCAParity
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Independence.Integration
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
namespace Recurrent.DCA
noncomputable section
open Real Set MeasureTheory ProbabilityTheory WithLp
open scoped BigOperators InnerProductSpace
private abbrev G := gaussianReal 0 1
private abbrev productG (n : ℕ) := Measure.pi (fun _ : Fin (n+1) => G)
private def plusSq (x : ℝ) := (max x 0)^2

private theorem absMoment (k : ℕ) : Integrable (fun x : ℝ => ‖x‖^k) G := by
  apply MemLp.integrable_norm_pow' (f:=id)
  exact memLp_id_gaussianReal' _ (by simp)

private theorem ipos : Integrable plusSq G := by
  apply (absMoment 2).mono' (by unfold plusSq; fun_prop)
  filter_upwards with x
  by_cases hx : 0≤x
  · simp [plusSq,max_eq_left hx,Real.norm_eq_abs,abs_of_nonneg hx]
  · simp [plusSq,max_eq_right (le_of_not_ge hx),sq_nonneg]
private theorem isq : Integrable (fun x : ℝ => x^2) G := by simpa [Real.norm_eq_abs] using absMoment 2
private theorem iboth : Integrable (fun x : ℝ => plusSq x*x^2) G := by
  apply (absMoment 4).mono' (by unfold plusSq; fun_prop)
  filter_upwards with x
  by_cases hx : 0≤x
  · simp [plusSq,max_eq_left hx,Real.norm_eq_abs,abs_of_nonneg hx]
    ring_nf
    exact le_rfl
  · simp [plusSq,max_eq_right (le_of_not_ge hx)]
private theorem moment_sq : ∫ x : ℝ, x^2 ∂G = 1 := by
  have h := variance_fun_id_gaussianReal (μ:=0) (v:=1)
  rw [variance_eq_integral measurable_id'.aemeasurable] at h
  simpa using h
private theorem moment_pos : ∫ x, plusSq x ∂G = 1/2 := by
  have hmap : G.map (fun x : ℝ => -x) = G := by simp [gaussianReal_map_neg]
  have h : (∫ x, plusSq (-x) ∂G) = ∫ x, plusSq x ∂G := by
    rw [← integral_map (φ:=fun x : ℝ => -x) (by fun_prop) (by unfold plusSq; fun_prop),hmap]
  have ih : Integrable (fun x => plusSq (-x)) G := by
    have hh : Integrable plusSq (G.map (fun x : ℝ => -x)) := by rw [hmap]; exact ipos
    exact hh.comp_measurable (by fun_prop : Measurable (fun x : ℝ => -x))
  have hx : (fun x : ℝ => plusSq x+plusSq (-x)) = (fun x : ℝ => x^2) := by
    funext x
    by_cases h : 0≤x
    · simp [plusSq, max_eq_left h,max_eq_right (neg_nonpos.mpr h)]
    · simp [plusSq,max_eq_right (le_of_not_ge h),max_eq_left (neg_nonneg.mpr (le_of_not_ge h))]
  have hh := integral_add ipos ih
  rw [hx,moment_sq,h] at hh
  linarith

private theorem axial_term (n : ℕ) (i : Fin (n+1)) :
    Integrable (fun x : Fin (n+1) → ℝ => plusSq (x 0)*(x i)^2) (productG n) ∧
    (∫ x : Fin (n+1) → ℝ, plusSq (x 0)*(x i)^2 ∂productG n) = if i=0 then 3/2 else 1/2 := by
  by_cases h : i=0
  · subst i
    refine ⟨integrable_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=0) (f:=fun x : ℝ => plusSq x*x^2) iboth, ?_⟩
    rw [integral_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=0) (f:=fun x : ℝ => plusSq x*x^2) (by unfold plusSq; fun_prop)]
    simp [plusSq,one_dimensional_moment]
  · have indep := (iIndepFun_pi (μ:=fun _ : Fin (n+1) => G) (X:=fun _ => id)
        (fun _ => aemeasurable_id)).indepFun (Ne.symm h)
    have hfg := indep.comp (φ:=plusSq) (ψ:=fun z : ℝ => z^2) (by unfold plusSq; fun_prop) (by fun_prop)
    have ha : Integrable (fun x : Fin (n+1) → ℝ => plusSq (x 0)) (productG n) := integrable_comp_eval ipos
    have hb : Integrable (fun x : Fin (n+1) → ℝ => (x i)^2) (productG n) := integrable_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=i) (f:=fun x : ℝ => x^2) isq
    refine ⟨hfg.integrable_mul ha hb,?_⟩
    rw [if_neg h]
    calc
      _ = (∫ x : Fin (n+1) → ℝ, plusSq (x 0) ∂productG n) * (∫ x : Fin (n+1) → ℝ, (x i)^2 ∂productG n) :=
        hfg.integral_fun_mul_eq_mul_integral ha.aestronglyMeasurable hb.aestronglyMeasurable
      _ = _ := by
        rw [integral_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=0) (f:=plusSq) (by unfold plusSq; fun_prop),
            integral_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=i) (f:=fun x : ℝ => x^2) (by fun_prop),moment_sq,moment_pos,mul_one]

theorem standard_axial_moment (n : ℕ) :
    (∫ x : Fin (n+1) → ℝ, plusSq (x 0) * (∑ i, (x i)^2) ∂productG n) = ((n:ℝ)+3)/2 := by
  simp_rw [Finset.mul_sum]
  rw [integral_finsetSum _ (fun i _ => (axial_term n i).1)]
  simp_rw [(axial_term n _).2]
  rw [Fin.sum_univ_succ]
  simp
  ring

abbrev GE (n : ℕ) := EuclideanSpace ℝ (Fin (n+1))
def reluGaussianMoment {n} (w : GE n) : ℝ :=
  ∫ x : GE n, (max ⟪w,x⟫_ℝ 0)^2*‖x‖^2 ∂stdGaussian (GE n)
private theorem rotateMoment {n} (R : GE n ≃ₗᵢ[ℝ] GE n) (w : GE n) :
    reluGaussianMoment (R w) = reluGaussianMoment w := by
  calc
    _ = ∫ y : GE n, (max ⟪R w,y⟫_ℝ 0)^2 * ‖y‖^2 ∂(stdGaussian (GE n)).map R := by
      rw [stdGaussian_map]; rfl
    _ = _ := by rw [integral_map (by fun_prop) (by fun_prop)]; simp [reluGaussianMoment]

private theorem axialScaled (n : ℕ) (s : ℝ) (hs : 0≤s) :
    reluGaussianMoment (EuclideanSpace.single (0 : Fin (n+1)) s) = s^2*(((n:ℝ)+3)/2) := by
  unfold reluGaussianMoment
  rw [← map_pi_eq_stdGaussian,integral_map (by fun_prop) (by fun_prop)]
  have f (x : Fin (n+1) → ℝ) : (max ⟪EuclideanSpace.single (0 : Fin (n+1)) s, toLp 2 x⟫_ℝ 0)^2 *
      ‖toLp 2 x‖^2 = s^2 * (plusSq (x 0) * ∑ i, (x i)^2) := by
    rw [EuclideanSpace.inner_single_left, EuclideanSpace.real_norm_sq_eq]
    change (max (s*x 0) 0)^2 * (∑ i, (x i)^2) = _
    rw [show max (s*x 0) 0 = s*max (x 0) 0 by rw [mul_max_of_nonneg _ _ hs,mul_zero]]
    unfold plusSq
    ring
  simp_rw [f]
  rw [integral_const_mul,standard_axial_moment]

/-- Corrected B.6, standard Gaussian, every positive dimension and arbitrary real vector. -/
theorem corrected_B6 {n} (w : GE n) : reluGaussianMoment w = ‖w‖^2*(((n:ℝ)+3)/2) := by
  let axis : GE n := EuclideanSpace.single (0 : Fin (n+1)) ‖w‖
  have he : ‖axis‖ = ‖w‖ := by simp [axis]
  let R := Submodule.reflection (ℝ ∙ (axis-w))ᗮ
  have hw : R axis = w := Submodule.reflection_sub he
  calc
    _ = reluGaussianMoment (R axis) := congrArg reluGaussianMoment hw.symm
    _ = reluGaussianMoment axis := rotateMoment R axis
    _ = _ := axialScaled n ‖w‖ (norm_nonneg w)
end
end Recurrent.DCA
