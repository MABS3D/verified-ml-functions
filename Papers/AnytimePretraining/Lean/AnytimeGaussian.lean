import Papers.AnytimePretraining.Lean.AnytimeInfinite
import Papers.MultiEpochSGD.Lean.MultiEpochFluctuation
import Mathlib.Probability.Distributions.Gaussian.Fernique
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory
open scoped InnerProductSpace BigOperators NNReal ENNReal
/-- The fourth central moment for arbitrary variance, including the point mass at zero. -/
theorem real_fourth (v : ℝ≥0) : (∫ x : ℝ,x^4 ∂gaussianReal 0 v)=3*(v:ℝ)^2 := by
  let c:=Real.sqrt (v:ℝ)
  have hc : c^2=(v:ℝ) := sq_sqrt v.property
  have law : (gaussianReal 0 1).map (fun x : ℝ=>c*x)=gaussianReal 0 v := by
    rw [gaussianReal_map_const_mul,mul_zero,mul_one];congr 1;ext;exact hc
  rw [←law,integral_map (by fun_prop) (by fun_prop)]
  simp_rw [mul_pow,integral_const_mul,Recurrent.MultiEpoch.gaussian_fourth]
  rw [show (4:ℕ)=2*2 by decide,pow_mul,hc];ring

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E]
abbrev proj (u x : E) := ⟪u,x⟫_ℝ
def cov (P : Measure E) (u v : E) := ∫ x,proj u x*proj v x ∂P
def Centered (P : Measure E) := ∀ u : E, (∫ x,proj u x ∂P)=0

theorem proj_lp (P : Measure E) [IsGaussian P] (u : E) (k : ℕ) :
    MemLp (proj u) (k:ℝ≥0∞) P := IsGaussian.memLp_dual P (innerSL ℝ u) _ (by simp)

theorem proj_pow (P : Measure E) [IsGaussian P] (u : E) (k : ℕ) :
    Integrable (fun x=>(proj u x)^k) P := by
  have H:=MemLp.integrable_norm_pow' (proj_lp P u k)
  apply H.mono' (by dsimp [proj];fun_prop)
  filter_upwards with x;simp [Real.norm_eq_abs]

theorem proj_pair (P : Measure E) [IsGaussian P] (u v : E) :
    Integrable (fun x=>proj u x*proj v x) P := by
  have hu : MemLp (proj u) 2 P:=by simpa using proj_lp P u 2
  have hv : MemLp (proj v) 2 P:=by simpa using proj_lp P v 2
  exact hu.integrable_mul hv

theorem proj_fourth (P : Measure E) [IsGaussian P] (h : Centered P) (u : E) :
    (∫ x,proj u x^4 ∂P)=3*(cov P u u)^2 := by
  let L:=innerSL ℝ u
  have m : (∫ x,L x ∂P)=0:=h u
  have va : variance L P=cov P u u := by
    rw [variance_eq_sub (IsGaussian.memLp_dual P L 2 (by simp)),m]
    simp [cov,sq,L,proj]
  have z:=IsGaussian.map_eq_gaussianReal (μ:=P) L
  rw [m] at z
  have pp:0 ≤ variance L P:=variance_nonneg _ _
  change (∫ x,L x^4 ∂P)=_
  rw [←integral_map (φ:=L) (by fun_prop) (by fun_prop : AEStronglyMeasurable (fun x : ℝ=>x^4) _),z,real_fourth,
    Real.coe_toNNReal _ pp,va]

theorem quadratic_polar (P : Measure E) [IsGaussian P] (u v : E) :
    cov P (u+v) (u+v)=cov P u u+2*cov P u v+cov P v v ∧
    cov P (u-v) (u-v)=cov P u u-2*cov P u v+cov P v v := by
  have ip := proj_pair P u v
  have iu := proj_pair P u u
  have iv := proj_pair P v v
  have ib : Integrable (fun x=>2*(proj u x*proj v x)) P := ip.const_mul 2
  have ia : Integrable (fun x=>proj u x*proj u x+2*(proj u x*proj v x)) P := iu.add ib
  have im : Integrable (fun x=>proj u x*proj u x-2*(proj u x*proj v x)) P := iu.sub ib
  unfold cov
  constructor
  · have eq (x) : proj (u+v) x*proj (u+v) x=proj u x*proj u x+2*(proj u x*proj v x)+proj v x*proj v x := by simp [proj,inner_add_left];ring
    simp_rw [eq];rw [integral_add ia iv,integral_add iu ib,integral_const_mul]
  · have eq (x) : proj (u-v) x*proj (u-v) x=proj u x*proj u x-2*(proj u x*proj v x)+proj v x*proj v x := by simp [proj,inner_sub_left];ring
    simp_rw [eq];rw [integral_add im iv,integral_sub iu ib,integral_const_mul]

/-- Wick's identity for two arbitrary, generally correlated, Hilbert projections.
The proof polarizes Gaussian fourth moments. It assumes no independence of these projections. -/
theorem wick (P : Measure E) [IsGaussian P] (h : Centered P) (u v : E) :
    (∫ x,(proj u x)^2*(proj v x)^2 ∂P)=cov P u u*cov P v v+2*(cov P u v)^2 := by
  have B (x) : (proj u x)^2*(proj v x)^2=
      (1/12:ℝ)*((proj (u+v) x)^4+(proj (u-v) x)^4-2*(proj u x)^4-2*(proj v x)^4) := by
    simp only [proj,inner_add_left,inner_sub_left];ring
  have ip := proj_pow P (u+v) 4
  have im := proj_pow P (u-v) 4
  have iu : Integrable (fun x=>2*(proj u x)^4) P := (proj_pow P u 4).const_mul _
  have iv : Integrable (fun x=>2*(proj v x)^4) P := (proj_pow P v 4).const_mul _
  have i1 : Integrable (fun x=>(proj (u+v) x)^4+(proj (u-v) x)^4) P := ip.add im
  have i2 : Integrable (fun x=>(proj (u+v) x)^4+(proj (u-v) x)^4-2*(proj u x)^4) P := i1.sub iu
  simp_rw [B];rw [integral_const_mul,integral_sub i2 iv,integral_sub i1 iu,integral_add ip im]
  simp only [integral_const_mul,proj_fourth P h,(quadratic_polar P u v).1,(quadratic_polar P u v).2];ring
end
end Recurrent.Anytime.Gaussian
