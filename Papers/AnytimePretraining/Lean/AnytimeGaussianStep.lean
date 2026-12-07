import Papers.AnytimePretraining.Lean.AnytimeGaussian
import Mathlib.MeasureTheory.Integral.Prod
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory
open scoped InnerProductSpace BigOperators NNReal ENNReal
theorem affine_mean {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω→ℝ) (hi : Integrable Y P) (a b : ℝ) :
    (∫ x,b+a*Y x ∂P)=b+a*(∫ x,Y x ∂P) := by
  rw [integral_add (integrable_const b) (hi.const_mul a),integral_const_mul];simp

theorem affine_square {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (Y : Ω→ℝ) (h : MemLp Y 2 P) (a b : ℝ) :
    Integrable (fun x=>(b+a*Y x)^2) P ∧
    (∫ x,(b+a*Y x)^2 ∂P)=b^2+2*b*a*(∫ x,Y x ∂P)+a^2*(∫ x,Y x^2 ∂P) := by
  have iy:=h.integrable (by norm_num)
  have i2:=(memLp_two_iff_integrable_sq h.aestronglyMeasurable).mp h
  have i1 : Integrable (fun x=>b^2+2*b*a*Y x) P := (integrable_const _).add (iy.const_mul _)
  have eq (x) : (b+a*Y x)^2=b^2+2*b*a*Y x+a^2*Y x^2:=by ring
  simp_rw [eq]
  refine ⟨i1.add (i2.const_mul _),?_⟩
  rw [integral_add i1 (i2.const_mul _),integral_add (integrable_const (b^2)) (iy.const_mul _)]
  simp [integral_const_mul]

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
variable [SecondCountableTopology E]
theorem mul_proj_lp (P : Measure E) [IsGaussian P] (u v : E) :
    MemLp (fun x=>proj u x*proj v x) 2 P := by
  apply (memLp_two_iff_integrable_sq (by dsimp [proj];fun_prop)).mpr
  apply ((proj_pow P u 4).add (proj_pow P v 4)).mono' (by dsimp [proj];fun_prop)
  filter_upwards with x
  rw [Real.norm_of_nonneg (sq_nonneg _)]
  change (proj u x*proj v x)^2 ≤ proj u x^4+proj v x^4
  nlinarith only [sq_nonneg (proj u x^2-proj v x^2),sq_nonneg (proj u x*proj v x)]

def step (η : ℝ) (w : E) (p : E×ℝ) := w-(η*(proj w p.1-p.2)) • p.1
omit [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E] in
theorem step_proj (η : ℝ) (w u x : E) (z : ℝ) :
    proj u (step η w (x,z))=proj u w+(-η)*(proj w x*proj u x)+(η*proj u x)*z := by
  simp [step,proj,inner_sub_right,inner_smul_right];ring

/-- Batch size one with an independent, centered label error of finite variance.
The input law is a Gaussian random element in E, which need not have finite dimension. -/
theorem transition (P : Measure E) [IsGaussian P] (center : Centered P)
    (N : Measure ℝ) [IsProbabilityMeasure N] (noise : MemLp id 2 N)
    (mean0 : (∫ z : ℝ,z ∂N)=0) (v : ℝ) (var : (∫ z : ℝ,z^2 ∂N)=v) (η : ℝ) (w u : E) :
    let data:=P.prod N
    MemLp (fun p=>proj u (step η w p)) 2 data ∧
    (∫ p,proj u (step η w p) ∂data)=proj u w-η*cov P w u ∧
    (∫ p,(proj u (step η w p))^2 ∂data)=(proj u w)^2-2*η*proj u w*cov P w u+
      η^2*(cov P w w*cov P u u+2*(cov P w u)^2+v*cov P u u) := by
  let Y:=fun x=>proj w x*proj u x
  let A:=fun x=>proj u w+(-η)*Y x
  let B:=fun x=>η*proj u x
  let f:=fun p : E×ℝ=>proj u (step η w p)
  let data:=P.prod N
  have fmeas : AEStronglyMeasurable f data:=by dsimp [f,step,proj];fun_prop
  have fy (x z) : f (x,z)=A x+B x*z:=step_proj _ _ _ _ _
  have iy:MemLp Y 2 P:=mul_proj_lp P w u
  have a2:=affine_square P Y iy (-η) (proj u w)
  have b2:Integrable (fun x=>(B x)^2) P := by
    dsimp [B];simp only [mul_pow];exact (proj_pow P u 2).const_mul _
  have inside (x) : Integrable (fun z=>(f (x,z))^2) N ∧
      (∫ z,(f (x,z))^2 ∂N)=A x^2+(B x)^2*v := by
    simp_rw [fy]
    simpa [mean0,var] using affine_square N id noise (B x) (A x)
  have ifsq : Integrable (fun p=>f p^2) data := by
    refine (integrable_prod_iff (fmeas.pow 2)).mpr ⟨Filter.Eventually.of_forall (fun x=>(inside x).1),?_⟩
    change Integrable (fun x=>∫ z,‖(f (x,z))^2‖ ∂N) P
    simp_rw [Real.norm_of_nonneg (sq_nonneg _),(inside _).2]
    exact a2.1.add (b2.mul_const _)
  have hf:MemLp f 2 data := (memLp_two_iff_integrable_sq fmeas).mpr ifsq
  change MemLp f 2 data ∧ (∫ p,f p ∂data)=_ ∧ (∫ p,f p^2 ∂data)=_
  refine ⟨hf,?_,?_⟩
  · rw [integral_prod f (hf.integrable (by norm_num))]
    have eq (x) : (∫ z,f (x,z) ∂N)=A x := by
      simp_rw [fy];simpa [mean0] using affine_mean N id (noise.integrable (by norm_num)) (B x) (A x)
    simp_rw [eq];unfold A
    rw [affine_mean P Y (iy.integrable (by norm_num))]
    change _+(-η)*cov P w u=_;ring
  · rw [integral_prod _ ifsq];simp_rw [(inside _).2]
    rw [integral_add a2.1 (b2.mul_const _),integral_mul_const]
    change (∫ x,(proj u w+(-η)*Y x)^2 ∂P)+(∫ x,(η*proj u x)^2 ∂P)*v=_
    rw [a2.2];simp only [mul_pow,integral_const_mul]
    have L : (∫ x,Y x^2 ∂P)=cov P w w*cov P u u+2*(cov P w u)^2 := by
      simpa only [Y,mul_pow] using wick P center w u
    rw [L]
    change _+_*(cov P w u)+_+η^2*(∫ x,proj u x^2 ∂P)*v=_
    have E : (∫ x,proj u x^2 ∂P)=cov P u u:=by simp [cov,sq]
    rw [E];ring
end
end Recurrent.Anytime.Gaussian
