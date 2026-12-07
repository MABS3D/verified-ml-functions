import Papers.CompleteP.Lean.CompletePVariance
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Distributions.Gaussian.Fernique
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.StrongLaw
/-! CompleteP v4, Eq. (8). Conditional on a hidden vector, the entire
Gaussian matrix branch can be sampled using one fresh independent scalar
normal per output coordinate. This is equality in law at finite width. -/
namespace Recurrent.CompleteP.Width
noncomputable section
open Real MeasureTheory ProbabilityTheory WithLp
open scoped InnerProductSpace BigOperators NNReal Topology
abbrev E (q : ℕ) := EuclideanSpace ℝ (Fin q)
abbrev G := gaussianReal 0 1
abbrev rows (n : ℕ) := Measure.pi (fun _ : Fin n=>stdGaussian (E n))
abbrev iid (n : ℕ) := Measure.pi (fun _ : Fin n=>G)

theorem projection {q} (a : E q) :
    (stdGaussian (E q)).map (fun z=>⟪a,z⟫_ℝ)=G.map (fun x : ℝ=>‖a‖*x) := by
  let L:=innerSL ℝ a
  have hn : ‖L‖=‖a‖ := (InnerProductSpace.toDualMap ℝ (E q)).norm_map a
  change (stdGaussian (E q)).map L=_
  rw [IsGaussian.map_eq_gaussianReal,integral_strongDual_stdGaussian,variance_dual_stdGaussian,
    hn,gaussianReal_map_const_mul,mul_zero,mul_one]
  congr 1
  ext
  simp

theorem projected_row (a : E n) (b c : ℝ) :
    (stdGaussian (E n)).map (fun z=>b+c*⟪a,z⟫_ℝ)=
      G.map (fun u=>b+c*(‖a‖*u)) := by
  change (stdGaussian (E n)).map ((fun v : ℝ=>b+c*v) ∘ (fun z : E n=>⟪a,z⟫_ℝ))=_
  rw [←Measure.map_map (f:=fun z : E n=>⟪a,z⟫_ℝ) (g:=fun v : ℝ=>b+c*v) (by fun_prop) (by fun_prop),
    projection,Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

def direction {n} (φ : ℝ→ℝ) (h : Fin n→ℝ) : E n := toLp 2 (fun j=>φ (h j))
def scalarRms {n} (φ : ℝ→ℝ) (h : Fin n→ℝ) := √((∑ j,φ (h j)^2)/n)
theorem direction_norm {n} (φ : ℝ→ℝ) (h : Fin n→ℝ) :
    ‖direction φ h‖/√(n:ℝ)=scalarRms φ h := by
  rw [scalarRms,Real.sqrt_div (Finset.sum_nonneg fun _ _=>sq_nonneg _)]
  congr 1
  rw [←Real.sqrt_sq (norm_nonneg (direction φ h)),EuclideanSpace.real_norm_sq_eq]
  rfl

def matrixStep {n} (φ : ℝ→ℝ) (c : ℝ) (h : Fin n→ℝ) (w : Fin n→E n) : Fin n→ℝ :=
  fun i=>h i+(c/√(n:ℝ))*⟪direction φ h,w i⟫_ℝ
def noiseStep {n} (φ : ℝ→ℝ) (c : ℝ) (h z : Fin n→ℝ) : Fin n→ℝ :=
  fun i=>h i+c*scalarRms φ h*z i

/-- Raw coordinates in each row are independent standard normals. Multiplication by
σ/√N gives precisely the paper's weight initialization. Here c = L^(-α) σ. -/
theorem conditional_transition {n} (φ : ℝ→ℝ) (c : ℝ) (h : Fin n→ℝ) :
    (rows n).map (matrixStep φ c h) = (iid n).map (noiseStep φ c h) := by
  let a:=direction φ h
  let f:=fun i (w : E n)=>h i+(c/√(n:ℝ))*⟪a,w⟫_ℝ
  let g:=fun i (z : ℝ)=>h i+c*scalarRms φ h*z
  have mf (i) : Measurable (f i) := by dsimp [f];fun_prop
  have mg (i) : Measurable (g i) := by dsimp [g];fun_prop
  letI : ∀ i, IsProbabilityMeasure ((stdGaussian (E n)).map (f i)):=fun i=>Measure.isProbabilityMeasure_map (mf i).aemeasurable
  letI : ∀ i, IsProbabilityMeasure (G.map (g i)):=fun i=>Measure.isProbabilityMeasure_map (mg i).aemeasurable
  change (rows n).map (fun w i=>f i (w i))=(iid n).map (fun z i=>g i (z i))
  rw [Measure.pi_map_pi (fun i=>(mf i).aemeasurable),Measure.pi_map_pi (fun i=>(mg i).aemeasurable)]
  congr 1
  funext i
  rw [show (stdGaussian (E n)).map (f i)=_ from projected_row a (h i) (c/√(n:ℝ))]
  congr 1
  funext u
  dsimp [g,a]
  rw [←direction_norm]
  ring

theorem raw_weights {n} (φ : ℝ→ℝ) (c : ℝ) (h : Fin n→ℝ) (w : Fin n→Fin n→ℝ) (i : Fin n) :
    matrixStep φ c h (fun k=>toLp 2 (w k)) i=h i+(c/√(n:ℝ))*(∑ j,w i j*φ (h j)) := by
  simp [matrixStep,direction,PiLp.inner_apply,mul_comm]

theorem raw_rows (n : ℕ) :
    (Measure.pi (fun _ : Fin n=>iid n)).map (fun w i=>toLp 2 (w i)) = rows n := by
  have m : Measurable (toLp 2 : (Fin n→ℝ)→E n) := by fun_prop
  haveI : IsProbabilityMeasure ((iid n).map (toLp 2)):=Measure.isProbabilityMeasure_map m.aemeasurable
  rw [Measure.pi_map_pi (fun _=>m.aemeasurable)]
  simp [rows,iid,map_pi_eq_stdGaussian]

def moment {q} (φ : ℝ→ℝ) (a : E q) := ∫ z : E q,(φ ⟪a,z⟫_ℝ)^2 ∂stdGaussian (E q)
theorem moment_scalar {q} (φ : ℝ→ℝ) (hm : Measurable φ) (a : E q) :
    moment φ a=∫ z : ℝ,(φ (‖a‖*z))^2 ∂G := by
  unfold moment
  rw [←integral_map (φ:=fun z : E q=>⟪a,z⟫_ℝ) (f:=fun x : ℝ=>(φ x)^2) (by fun_prop) (by fun_prop),
    projection,integral_map (by fun_prop) (by fun_prop)]
theorem gaussian_second : (∫ x : ℝ,x^2 ∂G)=1 := by
  have H:=variance_fun_id_gaussianReal (μ:=0) (v:=1)
  rw [variance_eq_integral measurable_id'.aemeasurable] at H
  simpa using H
theorem moment_id {q} (a : E q) : moment id a=‖a‖^2 := by
  rw [moment_scalar id measurable_id]
  simp [mul_pow,integral_const_mul,gaussian_second]
theorem gaussian_relu : (∫ x : ℝ,(max x 0)^2 ∂G)=1/2 := by
  let f:=fun x : ℝ=>(max x 0)^2
  have sqInt : Integrable (fun x : ℝ=>‖x‖^2) G:=MemLp.integrable_norm_pow' (f:=id) (memLp_id_gaussianReal' _ (by simp))
  have fi : Integrable f G:=by
    apply sqInt.mono' (by dsimp [f];fun_prop)
    filter_upwards with x
    by_cases h : 0≤x
    · simp [f,max_eq_left h,Real.norm_eq_abs,abs_of_nonneg h]
    · simp [f,max_eq_right (le_of_not_ge h),sq_nonneg]
  have mp : MeasurePreserving (fun x : ℝ=>-x) G G:=⟨by fun_prop,by simp [gaussianReal_map_neg]⟩
  have s (x : ℝ) : f x+f (-x)=x^2:=by
    by_cases h : 0≤x
    · simp [f,max_eq_left h,max_eq_right (neg_nonpos.mpr h)]
    · simp [f,max_eq_right (le_of_not_ge h),max_eq_left (neg_nonneg.mpr (le_of_not_ge h))]
  have e:=integral_add fi (mp.integrable_comp_of_integrable fi)
  change (∫ x,f x+f (-x) ∂G)=(∫ x,f x ∂G)+∫ x,f (-x) ∂G at e
  simp_rw [s,gaussian_second] at e
  have eq : (∫ x,f (-x) ∂G)=∫ x,f x ∂G:=by
    rw [←integral_map (φ:=fun x : ℝ=>-x) (by fun_prop) (by dsimp [f];fun_prop),mp.map_eq]
  rw [eq] at e
  change (∫ x,f x ∂G)=_
  linarith
theorem moment_relu {q} (a : E q) : moment (fun x=>max x 0) a=‖a‖^2/2 := by
  rw [moment_scalar _ (by fun_prop)]
  have e (x : ℝ) : max (‖a‖*x) 0=‖a‖*max x 0:=by rw [mul_max_of_nonneg _ _ (norm_nonneg a),mul_zero]
  simp_rw [e,mul_pow,integral_const_mul,gaussian_relu]
  ring

end
end Recurrent.CompleteP.Width
