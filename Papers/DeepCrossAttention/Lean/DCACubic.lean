import Papers.DeepCrossAttention.Lean.DCAMoment
import Mathlib.MeasureTheory.Integral.Pi
namespace Recurrent.DCA
noncomputable section
open Real MeasureTheory ProbabilityTheory Set WithLp
open scoped BigOperators InnerProductSpace
private abbrev G := gaussianReal 0 1
private abbrev PG (n : ℕ) := Measure.pi (fun _ : Fin (n+1) => G)
private def c₀ : ℝ := (√(2*π))⁻¹

private theorem half_reduce (k : ℕ) :
    (∫ x : ℝ, max x 0 * x^k ∂G) =
      c₀ * ∫ x in Ioi (0 : ℝ), x^(k+1)*Real.exp (-(1/2:ℝ)*x^2) := by
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1:NNReal) ≠ 0)]
  have he : (fun x : ℝ => gaussianPDFReal 0 1 x • (max x 0*x^k)) =
      (Ioi (0:ℝ)).indicator (fun x : ℝ => c₀ * (x^(k+1)*exp (-(1/2:ℝ)*x^2))) := by
    funext x
    by_cases h : 0 < x
    · simp [Set.indicator_of_mem, Set.mem_Ioi.mpr h, max_eq_left h.le,
        gaussianPDFReal,smul_eq_mul,c₀, show -(x^2)/2 = -(1/2:ℝ)*x^2 by ring]
      rw [pow_succ]
      ring
    · simp [Set.indicator_of_notMem,show x ∉ Ioi (0:ℝ) from h,max_eq_right (le_of_not_gt h)]
  rw [he,integral_indicator measurableSet_Ioi,integral_const_mul]

private theorem half_linear : (∫ x : ℝ, max x 0 ∂G)=c₀ := by
  have hh := half_reduce 0
  have h := integral_rpow_mul_exp_neg_mul_rpow (p:=2) (q:=1) (b:=1/2)
    (by norm_num) (by norm_num) (by norm_num)
  norm_num at h
  simpa only [pow_zero,mul_one,Nat.zero_add,pow_one,neg_mul,h] using hh

private theorem half_cubic : (∫ x : ℝ, max x 0*x^2 ∂G)=2*c₀ := by
  have hh := half_reduce 2
  have h := integral_rpow_mul_exp_neg_mul_rpow (p:=2) (q:=3) (b:=1/2)
    (by norm_num) (by norm_num) (by norm_num)
  norm_num [Real.Gamma_add_one] at h
  norm_cast at h
  rw [show (2+1:ℕ)=3 by rfl] at hh
  simp only [neg_mul,h] at hh
  simpa only [mul_comm (2:ℝ) c₀] using hh

private def entry {n} (i j : Fin (n+1)) (x : Fin (n+1)→ℝ) := max (x 0) 0 * x i * x j

private theorem entry_off {n} (i j : Fin (n+1)) (hij : i≠j) (hj : j≠0) :
    (∫ x, entry i j x ∂PG n)=0 := by
  let op (k : Fin (n+1)) (a : ℝ) := if k=j then -a else a
  have hp (k) : MeasurePreserving (op k) G G := by
    by_cases h : k=j
    · simp only [op,if_pos h]
      exact ⟨by fun_prop,by simp [gaussianReal_map_neg]⟩
    · simp only [op,if_neg h]
      exact MeasurePreserving.id G
  let flip := fun (x : Fin (n+1)→ℝ) k => op k (x k)
  have pres : MeasurePreserving flip (PG n) (PG n) := measurePreserving_pi _ _ hp
  have hi : (∫ x, entry i j (flip x) ∂PG n) = ∫ x, entry i j x ∂PG n := by
    rw [← integral_map pres.aemeasurable (by unfold entry; fun_prop),pres.map_eq]
  have he : (fun x => entry i j (flip x)) = fun x => -entry i j x := by
    funext x; simp [entry,flip,op,Ne.symm hj,hij]
  rw [he,integral_neg] at hi
  linarith

/-- All entries of B.12 including off-diagonal ones, under the product standard Gaussian. -/
theorem axial_B12 {n} (i j : Fin (n+1)) :
    (∫ x, entry i j x ∂PG n) = if i=j then (if i=0 then 2*c₀ else c₀) else 0 := by
  by_cases hij : i=j
  · subst j
    rw [if_pos rfl]
    by_cases hi : i=0
    · subst i
      simp_rw [entry,mul_assoc,← sq]
      exact (integral_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=0)
        (f:=fun a : ℝ => max a 0*a^2) (by fun_prop)).trans half_cubic
    · rw [if_neg hi]
      have h := ((iIndepFun_pi (μ:=fun _ : Fin (n+1) => G) (X:=fun _ => id)
        (fun _ => aemeasurable_id)).indepFun (Ne.symm hi)).comp
          (φ:=fun a : ℝ => max a 0) (ψ:=fun a : ℝ => a^2) (by fun_prop) (by fun_prop)
      have hs := variance_fun_id_gaussianReal (μ:=0) (v:=1)
      rw [variance_eq_integral measurable_id'.aemeasurable] at hs
      have hsq : (∫ a : ℝ, a^2 ∂G) = 1 := by simpa using hs
      simp_rw [entry,mul_assoc,← sq]
      calc
        _ = (∫ x : Fin (n+1)→ℝ, max (x 0) 0 ∂PG n) * (∫ x : Fin (n+1)→ℝ, (x i)^2 ∂PG n) :=
          h.integral_fun_mul_eq_mul_integral
            (by change AEStronglyMeasurable (fun x : Fin (n+1) → ℝ => max (x 0) 0) _; apply Measurable.aestronglyMeasurable; fun_prop)
            (by change AEStronglyMeasurable (fun x : Fin (n+1) → ℝ => (x i)^2) _; apply Measurable.aestronglyMeasurable; fun_prop)
        _ = _ := by
          rw [integral_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=0) (f:=fun z : ℝ => max z 0) (by fun_prop),
            integral_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=i) (f:=fun z : ℝ => z^2) (by fun_prop),
            half_linear,hsq,mul_one]
  · rw [if_neg hij]
    by_cases hj : j=0
    · subst j
      have he : entry i 0 = entry 0 i := by funext x; unfold entry; ring
      rw [he]
      exact entry_off _ _ (Ne.symm hij) hij
    · exact entry_off _ _ hij hj
private theorem cube_bound (a b c : ℝ) :
    |max a 0 * b * c| ≤ |a|^3+ |b|^3+ |c|^3 := by
  have ha : |max a 0| ≤ |a| := by
    rw [abs_of_nonneg (le_max_right _ _)]
    exact max_le (le_abs_self _) (abs_nonneg _)
  rw [abs_mul,abs_mul]
  calc
    _ ≤ |a| * |b| * |c| := by gcongr
    _ ≤ _ := by
      have h : 0 ≤ (|a|+ |b|+ |c|)*((|a|- |b|)^2+(|b|- |c|)^2+(|c|- |a|)^2) := by positivity
      have h' : 0 ≤ |a| * |b| * |c| := by positivity
      nlinarith

private theorem ientry {n} (i j : Fin (n+1)) : Integrable (entry i j) (PG n) := by
  have abs3 : Integrable (fun z : ℝ => |z|^3) G := by
    simp only [← Real.norm_eq_abs]
    apply MemLp.integrable_norm_pow' (f:=id)
    exact memLp_id_gaussianReal' _ (by simp)
  have hc (k : Fin (n+1)) : Integrable (fun x : Fin (n+1)→ℝ => |x k|^3) (PG n) :=
    integrable_comp_eval (μ:=fun _ : Fin (n+1) => G) (i:=k) (f:=fun a : ℝ => |a|^3) abs3
  apply (((hc 0).add (hc i)).add (hc j)).mono' (by unfold entry; fun_prop)
  filter_upwards with x
  exact cube_bound _ _ _

def cubicMoment {n} (w a b : GE n) := ∫ x : GE n, max ⟪w,x⟫_ℝ 0 * ⟪a,x⟫_ℝ * ⟪b,x⟫_ℝ ∂stdGaussian (GE n)

private theorem inner_coords {n} (a b : GE n) : ⟪a,b⟫_ℝ = ∑ i, a i*b i := by
  rw [PiLp.inner_apply]
  exact Finset.sum_congr rfl fun i _ => mul_comm _ _

private theorem axial_cubic {n} (s : ℝ) (hs : 0≤s) (a b : GE n) :
    cubicMoment (EuclideanSpace.single (0 : Fin (n+1)) s) a b =
    s*c₀*(⟪a,b⟫_ℝ+a 0*b 0) := by
  unfold cubicMoment
  rw [← map_pi_eq_stdGaussian,integral_map (by fun_prop) (by fun_prop)]
  have he (x : Fin (n+1)→ℝ) :
      max ⟪EuclideanSpace.single (0 : Fin (n+1)) s,toLp 2 x⟫_ℝ 0 * ⟪a,toLp 2 x⟫_ℝ * ⟪b,toLp 2 x⟫_ℝ =
      ∑ i, ∑ j, (s*a i*b j)*entry i j x := by
    rw [EuclideanSpace.inner_single_left,inner_coords,inner_coords]
    change max (s*x 0) 0 * (∑ i, a i*x i) * (∑ i, b i*x i) = _
    rw [← mul_zero s,← mul_max_of_nonneg _ _ hs]
    simp_rw [Finset.mul_sum,Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by unfold entry; ring
  simp_rw [he]
  have hij (i j : Fin (n+1)) := (ientry i j).const_mul (s*a i*b j)
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => hij i j))]
  simp_rw [integral_finsetSum _ (fun j _ => hij _ j),integral_const_mul,axial_B12]
  have hd (i : Fin (n+1)) : (∑ j, (s*a i*b j)*(if i=j then (if i=0 then 2*c₀ else c₀) else 0)) =
      (s*a i*b i)*(if i=0 then 2*c₀ else c₀) := by simp [mul_ite]
  simp_rw [hd]
  have hk (i : Fin (n+1)) : (s*a i*b i)*(if i=0 then 2*c₀ else c₀) =
      s*c₀*(a i*b i) + (if i=0 then s*c₀*(a 0*b 0) else 0) := by
    by_cases h : i=0 <;> simp [h] <;> ring
  simp_rw [hk]
  rw [Finset.sum_add_distrib,← Finset.mul_sum,inner_coords]
  simp
  ring

private theorem rotate_cubic {n} (R : GE n ≃ₗᵢ[ℝ] GE n) (w a b : GE n) :
    cubicMoment (R w) (R a) (R b) = cubicMoment w a b := by
  calc
    _ = ∫ y : GE n, max ⟪R w,y⟫_ℝ 0 * ⟪R a,y⟫_ℝ * ⟪R b,y⟫_ℝ ∂(stdGaussian (GE n)).map R := by
      rw [stdGaussian_map]; rfl
    _ = _ := by rw [integral_map (by fun_prop) (by fun_prop)]; simp [cubicMoment]

/-- B.7 as a bilinear form. This avoids imposing any special choice of axes
for the test vectors or the Gaussian. The zero vector is included. -/
theorem gaussian_B7 {n} (w a b : GE n) :
    cubicMoment w a b = (‖w‖*⟪a,b⟫_ℝ + ⟪w,a⟫_ℝ*⟪w,b⟫_ℝ/‖w‖)/√(2*π) := by
  let axis : GE n := EuclideanSpace.single (0 : Fin (n+1)) ‖w‖
  have he : ‖axis‖=‖w‖ := by simp [axis]
  let R := Submodule.reflection (ℝ ∙ (axis-w))ᗮ
  have hw : R axis=w := Submodule.reflection_sub he
  let a' := R.symm a
  let b' := R.symm b
  have ha : R a'=a := R.apply_symm_apply a
  have hb : R b'=b := R.apply_symm_apply b
  rw [← hw,← ha,← hb,rotate_cubic,R.norm_map,R.inner_map_map,R.inner_map_map,R.inner_map_map,he]
  rw [show cubicMoment axis a' b' = _ from axial_cubic ‖w‖ (norm_nonneg w) a' b']
  simp only [axis,EuclideanSpace.inner_single_left]
  change ‖w‖*c₀*(⟪a',b'⟫_ℝ+a' 0*b' 0) =
    (‖w‖*⟪a',b'⟫_ℝ+(‖w‖*a' 0)*(‖w‖*b' 0)/‖w‖)/√(2*π)
  by_cases hn : ‖w‖=0
  · simp [hn]
  · unfold c₀
    field_simp [hn]
end
end Recurrent.DCA
