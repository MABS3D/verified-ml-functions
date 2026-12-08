import Papers.GRAM.Lean.Architecture
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Probability.Kernel.Composition.Prod
import Mathlib.Probability.Kernel.Composition.CompMap

/-! Equations (2), (4), (5), (8) and (9). For the reference implementation's
projected residual, the Gaussian lives before the shared linear projection. -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators ENNReal NNReal

namespace Gram

structure Gaussian (I : Type*) where
  mean : I → ℝ
  logVar : I → ℝ

noncomputable def variance (logVar : ℝ) : ℝ≥0 := ⟨Real.exp logVar, (Real.exp_pos _).le⟩

noncomputable def stddev (logVar : ℝ) : ℝ := Real.exp (logVar / 2)

theorem stddev_sq (s : ℝ) : stddev s ^ 2 = variance s := by
  change Real.exp (s / 2) ^ 2 = Real.exp s
  rw [pow_two, ← Real.exp_add]
  congr 1
  ring

noncomputable def reparam {I : Type*} (g : Gaussian I) (standard : I → ℝ) : I → ℝ :=
  fun i => g.mean i + stddev (g.logVar i) * standard i

noncomputable def gaussianLaw {I : Type*} [Fintype I] (g : Gaussian I) : Measure (I → ℝ) :=
  Measure.pi fun i => gaussianReal (g.mean i) (variance (g.logVar i))

instance {I : Type*} [Fintype I] (g : Gaussian I) : IsProbabilityMeasure (gaussianLaw g) := by
  unfold gaussianLaw
  infer_instance

noncomputable def standardLaw (I : Type*) [Fintype I] : Measure (I → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

instance (I : Type*) [Fintype I] : IsProbabilityMeasure (standardLaw I) := by
  unfold standardLaw
  infer_instance

theorem scalar_reparam_law (m v : ℝ) :
    (gaussianReal 0 1).map (fun x => m + stddev v * x) = gaussianReal m (variance v) := by
  let scale := stddev v
  change (gaussianReal 0 1).map ((m + ·) ∘ (scale * ·)) = _
  rw [← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul,
    mul_zero, mul_one, gaussianReal_map_const_add, zero_add]
  congr 1
  exact NNReal.eq (stddev_sq v)

theorem reparam_law {I : Type*} [Fintype I] (g : Gaussian I) :
    (standardLaw I).map (reparam g) = gaussianLaw g := by
  unfold standardLaw reparam gaussianLaw
  let f (i : I) (x : ℝ) := g.mean i + stddev (g.logVar i) * x
  haveI (i : I) : SigmaFinite ((gaussianReal 0 1).map (f i)) := by
    rw [show (gaussianReal 0 1).map (f i) = _ from scalar_reparam_law (g.mean i) (g.logVar i)]
    infer_instance
  change (Measure.pi (fun _ : I => gaussianReal 0 1)).map (fun x i => f i (x i)) = _
  rw [Measure.pi_map_pi (fun i => (by fun_prop : Measurable (f i)).aemeasurable)]
  congr 1
  funext i
  exact scalar_reparam_law (g.mean i) (g.logVar i)

theorem measurable_reparam {A I : Type*} [MeasurableSpace A]
    (g : A → Gaussian I) (hm : ∀ i, Measurable fun a => (g a).mean i)
    (hv : ∀ i, Measurable fun a => (g a).logVar i) :
    Measurable (fun p : A × (I → ℝ) => reparam (g p.1) p.2) := by
  apply measurable_pi_lambda
  intro i
  exact ((hm i).comp measurable_fst).add
    ((((hv i).comp measurable_fst).div_const 2).exp.mul
      ((measurable_pi_apply i).comp measurable_snd))

/-- A state-dependent law built from independent standard normal coordinates. -/
noncomputable def gaussianKernel {A I : Type*} [MeasurableSpace A] [Fintype I]
    (g : A → Gaussian I) (hm : ∀ i, Measurable fun a => (g a).mean i)
    (hv : ∀ i, Measurable fun a => (g a).logVar i) : Kernel A (I → ℝ) :=
  let sample := fun p : A × (I → ℝ) => reparam (g p.1) p.2
  Kernel.deterministic sample (measurable_reparam g hm hv) ∘ₖ
    (Kernel.id ×ₖ Kernel.const A (standardLaw I))

instance {A I : Type*} [MeasurableSpace A] [Fintype I]
    (g : A → Gaussian I) (hm : ∀ i, Measurable fun a => (g a).mean i)
    (hv : ∀ i, Measurable fun a => (g a).logVar i) :
    IsMarkovKernel (gaussianKernel g hm hv) := by
  unfold gaussianKernel
  infer_instance

theorem gaussianKernel_apply {A I : Type*} [MeasurableSpace A] [Fintype I]
    (g : A → Gaussian I) (hm : ∀ i, Measurable fun a => (g a).mean i)
    (hv : ∀ i, Measurable fun a => (g a).logVar i) (a : A) :
    gaussianKernel g hm hv a = gaussianLaw (g a) := by
  have h := measurable_reparam g hm hv
  rw [gaussianKernel, Kernel.deterministic_comp_eq_map h, Kernel.map_apply _ h,
    Kernel.prod_apply, Kernel.id_apply, Kernel.const_apply, Measure.dirac_prod,
    Measure.map_map h measurable_prodMk_left]
  exact reparam_law (g a)

/-- Shorthand for the literal isotropic form of Equations (4) and (8). -/
def isotropic {I : Type*} (mean : I → ℝ) (logVar : ℝ) : Gaussian I :=
  ⟨mean, fun _ => logVar⟩

/-- Analytic log density of an independent product of diagonal normals. -/
noncomputable def logNormal (mean logVar x : ℝ) : ℝ :=
  -(Real.log (2 * Real.pi) + logVar + (x - mean) ^ 2 / Real.exp logVar) / 2

noncomputable def logGaussian {I : Type*} [Fintype I] (g : Gaussian I) (x : I → ℝ) : ℝ :=
  ∑ i, logNormal (g.mean i) (g.logVar i) (x i)

noncomputable def normalKL (meanQ logVarQ meanP logVarP : ℝ) : ℝ :=
  (Real.exp (logVarQ - logVarP) - 1 - (logVarQ - logVarP) +
    (meanQ - meanP) ^ 2 / Real.exp logVarP) / 2

/-- The order is posterior, then prior. -/
noncomputable def gaussianKL {I : Type*} [Fintype I] (q p : Gaussian I) : ℝ :=
  ∑ i, normalKL (q.mean i) (q.logVar i) (p.mean i) (p.logVar i)

theorem normalKL_nonneg (mq vq mp vp : ℝ) : 0 ≤ normalKL mq vq mp vp := by
  have h := Real.add_one_le_exp (vq - vp)
  have hsq : 0 ≤ (mq - mp) ^ 2 / Real.exp vp := div_nonneg (sq_nonneg _) (Real.exp_pos _).le
  unfold normalKL
  linarith

theorem gaussianKL_nonneg {I : Type*} [Fintype I] (q p : Gaussian I) : 0 ≤ gaussianKL q p :=
  Finset.sum_nonneg fun i _ => normalKL_nonneg (q.mean i) (q.logVar i) (p.mean i) (p.logVar i)

@[simp] theorem gaussianKL_self {I : Type*} [Fintype I] (q : Gaussian I) : gaussianKL q q = 0 := by
  simp [gaussianKL, normalKL]

/-- The latent sample can be projected into content positions, leaving the register
positions unperturbed. With the identity projection this is Equation (9). -/
noncomputable def projectedResidual {I H : Type*} [Add H] (project : (I → ℝ) → H)
    (u : H) (g : Gaussian I) (η : I → ℝ) : H :=
  u + project (reparam g η)

end Gram
