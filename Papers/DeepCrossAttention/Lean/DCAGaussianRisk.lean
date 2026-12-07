import Papers.DeepCrossAttention.Lean.DCARisk
import Papers.DeepCrossAttention.Lean.DCACubic
import Mathlib.Probability.Distributions.Gaussian.Fernique
namespace Recurrent.DCA
noncomputable section
open Real MeasureTheory ProbabilityTheory WithLp
open scoped BigOperators InnerProductSpace
private abbrev law (n : ℕ) := stdGaussian (GE n)
private def axis {n} (i : Fin (n+1)) : GE n := EuclideanSpace.single i 1
private def row {n} (B : Sq (n+1)) (i : Fin (n+1)) : GE n := toLp 2 (B i)
private def rel {n} (w x : GE n) := max ⟪w,x⟫_ℝ 0
theorem axis_left {n} (i : Fin (n+1)) (x : GE n) : ⟪axis i,x⟫_ℝ = x i := by
  simp [axis,EuclideanSpace.inner_single_left]
theorem axis_right {n} (i : Fin (n+1)) (x : GE n) : ⟪x,axis i⟫_ℝ = x i := by
  rw [real_inner_comm,axis_left]
private theorem coords {n} (a b : GE n) : ⟪a,b⟫_ℝ = ∑ i,a i*b i := by
  rw [PiLp.inner_apply]
  exact Finset.sum_congr rfl fun i _ => mul_comm _ _
private theorem row_apply {n} (B : Sq (n+1)) (x : GE n) (i) :
    ⟪row B i,x⟫_ℝ = mv B (ofLp x) i := coords _ _

private theorem abs_rel {n} (w x : GE n) : |rel w x| ≤ ‖w‖*‖x‖ := by
  rw [abs_of_nonneg (le_max_right _ _)]
  exact max_le (real_inner_le_norm ..) (by positivity)
private theorem imoment {n} (k : ℕ) : Integrable (fun x : GE n => ‖x‖^k) (law n) := by
  apply MemLp.integrable_norm_pow' (f:=id)
  exact IsGaussian.memLp_id _ _ (by simp)

private theorem isquare {n} (a : GE n) : Integrable (fun x => ⟪a,x⟫_ℝ^2) (law n) := by
  apply ((imoment 2).const_mul (‖a‖^2)).mono' (by fun_prop)
  filter_upwards with x
  have hh := abs_real_inner_le_norm a x
  rw [Real.norm_of_nonneg (sq_nonneg _), ← sq_abs ⟪a,x⟫_ℝ, ← mul_pow]
  gcongr

private theorem icross {n} (w a b : GE n) :
    Integrable (fun x => rel w x*⟪a,x⟫_ℝ*⟪b,x⟫_ℝ) (law n) := by
  apply ((imoment 3).const_mul (‖w‖*‖a‖*‖b‖)).mono' (by unfold rel; fun_prop)
  filter_upwards with x
  rw [Real.norm_eq_abs,abs_mul,abs_mul]
  calc
    _ ≤ (‖w‖*‖x‖)*(‖a‖*‖x‖)*(‖b‖*‖x‖) := by
      gcongr
      · exact abs_rel ..
      · exact abs_real_inner_le_norm ..
      · exact abs_real_inner_le_norm ..
    _ = _ := by ring

private theorem iquartic {n} (w : GE n) : Integrable (fun x => (rel w x)^2*‖x‖^2) (law n) := by
  apply ((imoment 4).const_mul (‖w‖^2)).mono' (by unfold rel; fun_prop)
  filter_upwards with x
  rw [Real.norm_of_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)),← sq_abs (rel w x)]
  calc
    _ ≤ (‖w‖*‖x‖)^2*‖x‖^2 := by gcongr; exact abs_rel ..
    _ = _ := by ring

private theorem gaussian_square {n} (a : GE n) : (∫ x, ⟪a,x⟫_ℝ^2 ∂law n) = ‖a‖^2 := by
  have h := covarianceBilin_apply (IsGaussian.memLp_two_id (μ:=law n)) a a
  rw [show covarianceBilin (law n) = innerSL ℝ from covarianceBilin_stdGaussian] at h
  change ⟪a,a⟫_ℝ = _ at h
  simp only [law,Function.id_def,integral_id_stdGaussian,sub_zero,← sq] at h
  exact h.symm.trans (real_inner_self_eq_norm_sq a)

def predictionRisk {n} (B : Sq (n+1)) (w : GE n) :=
  ∫ x : GE n, (∑ i, (⟪row B i,x⟫_ℝ-rel w x*x i)^2) ∂law n

theorem risk_split {n} (B : Sq (n+1)) (w : GE n) :
    predictionRisk B w = (∑ i, ‖row B i‖^2) + reluGaussianMoment w -
      2*(∑ i, cubicMoment w (row B i) (axis i)) := by
  have he (x : GE n) : (∑ i, (⟪row B i,x⟫_ℝ-rel w x*x i)^2) =
      (∑ i, ⟪row B i,x⟫_ℝ^2)+(rel w x)^2*‖x‖^2 -
      2*(∑ i, rel w x*⟪row B i,x⟫_ℝ*⟪axis i,x⟫_ℝ) := by
    rw [EuclideanSpace.real_norm_sq_eq,Finset.mul_sum,Finset.mul_sum,←Finset.sum_add_distrib,←Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [axis_left]
    ring
  unfold predictionRisk
  simp_rw [he]
  have hi := integrable_finsetSum Finset.univ (fun i _ => isquare (row B i))
  have hj := integrable_finsetSum Finset.univ (fun i _ => icross w (row B i) (axis i))
  have hi' : Integrable (fun x => (∑ i,⟪row B i,x⟫_ℝ^2)+(rel w x)^2*‖x‖^2) (law n) :=
    hi.add (iquartic w)
  rw [integral_sub hi' (hj.const_mul 2),integral_add hi (iquartic w),
      integral_const_mul, integral_finsetSum _ (fun i _ => isquare (row B i)),
      integral_finsetSum _ (fun i _ => icross w (row B i) (axis i))]
  simp_rw [gaussian_square]
  rfl

theorem corrected_B8 {n} (B : Sq (n+1)) (w : GE n) :
    predictionRisk B w = gaussianObjective B (ofLp w) (((n+1:ℕ):ℝ)+2) := by
  have hn : dot (ofLp w) (ofLp w) = ‖w‖^2 := by
    rw [EuclideanSpace.real_norm_sq_eq]; simp [dot,sq]
  have hB : (∑ i, ‖row B i‖^2) = frob2 B := by
    simp [frob2,EuclideanSpace.real_norm_sq_eq,row]
  have hc : (∑ i, cubicMoment w (row B i) (axis i)) =
      (‖w‖*B.trace+dot (ofLp w) (mv B (ofLp w))/‖w‖)/√(2*π) := by
    have hh (i : Fin (n+1)) : cubicMoment w (row B i) (axis i) =
        (‖w‖*B i i+mv B (ofLp w) i*w i/‖w‖)/√(2*π) := by
      rw [gaussian_B7,axis_right,axis_right,← real_inner_comm w (row B i),row_apply]
      rfl
    simp_rw [hh]
    rw [← Finset.sum_div,Finset.sum_add_distrib,← Finset.mul_sum,← Finset.sum_div]
    simp [Matrix.trace,Matrix.diag,dot,mul_comm]
  have hm : 2/√(2*π)=√(2/π) := by
    rw [Real.sqrt_mul (by norm_num),Real.sqrt_div (by norm_num)]
    field_simp [Real.sqrt_ne_zero'.mpr Real.pi_pos,Real.sqrt_ne_zero'.mpr (by norm_num : (0:ℝ)<2)]
    nlinarith [Real.sq_sqrt (by norm_num : (0:ℝ)≤2)]
  rw [risk_split,hB,hc,corrected_B6]
  simp only [gaussianObjective,hn,Real.sqrt_sq (norm_nonneg w),Nat.cast_add,Nat.cast_one]
  rw [← hm]
  ring
end
end Recurrent.DCA
