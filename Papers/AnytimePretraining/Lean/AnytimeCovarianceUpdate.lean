import Papers.AnytimePretraining.Lean.AnytimeGeneralPrediction
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
omit [SecondCountableTopology E] in
theorem cov_add (P : Measure E) [IsGaussian P] (w u v : E) :
    cov P w (u+v)=cov P w u+cov P w v := by
  unfold cov;simp only [proj,inner_add_left,mul_add];exact integral_add (proj_pair P w u) (proj_pair P w v)
theorem pair_transition (P : Measure E) [IsGaussian P] (hc : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N]
    (noise : Noise N) (η : ℝ) (w u v : E) :
    let data:=P.prod N
    let F:=fun z p=>proj z (step η w p)
    Integrable (fun p=>F u p*F v p) data ∧
    (∫ p,F u p*F v p ∂data)=proj u w*proj v w-η*(proj u w*cov P w v+proj v w*cov P w u)
      +η^2*((cov P w w+noise.variance)*cov P u v+2*cov P w u*cov P w v) := by
  let data:=P.prod N
  let F:=fun z p=>proj z (step η w p)
  have scalar (z) := transition P hc N noise.sqInt noise.centered noise.variance noise.second η w z
  have I (z) : Integrable (fun p=>(F z p)^2) data:=
    (memLp_two_iff_integrable_sq (scalar z).1.aestronglyMeasurable).mp (scalar z).1
  have X : Integrable (fun p=>F u p*F v p) data:=(scalar u).1.integrable_mul (scalar v).1
  refine ⟨X,?_⟩
  have add (p) : (F (u+v) p)^2=(F u p)^2+2*(F u p*F v p)+(F v p)^2 := by simp [F,proj,inner_add_left];ring
  have L (z) : (∫ p,(F z p)^2 ∂data)=_ := (scalar z).2.2
  have Q:=L (u+v)
  have ix:Integrable (fun p=>2*(F u p*F v p)) data:=X.const_mul _
  have iy:Integrable (fun p=>(F u p)^2+2*(F u p*F v p)) data:=(I u).add ix
  simp_rw [add] at Q
  rw [integral_add iy (I v),integral_add (I u) ix,integral_const_mul,L u,L v,
    (quadratic_polar P u v).1,cov_add P w u v] at Q
  simp only [proj,inner_add_left] at Q
  change (∫ p,F u p*F v p ∂data)=_
  dsimp only [proj];linear_combination Q/2

namespace Spectrum
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
include center
theorem operator_update {Ω : Type*} [MeasurableSpace Ω] (R : Measure Ω) [IsProbabilityMeasure R]
    (W : Ω→E) (wm : Measurable W) (lp : ∀ u,MemLp (fun x=>proj u (W x)) 2 R)
    (hs : Summable (fun i=>D.lam i*(∫ x,(proj (D.basis i) (W x))^2 ∂R)))
    (η : ℝ) (u v : E) :
    let S:=fun a b=>∫ x,proj a (W x)*proj b (W x) ∂R
    let T:=energyInf D.lam (fun j=>∫ x,proj (D.basis j) (W x)^2 ∂R)
    let fresh:=R.prod (P.prod N)
    let X:=fun z (p : Ω×(E×ℝ))=>proj z (step η (W p.1) p.2)
    (∫ p,X u p*X v p ∂fresh)=S u v-η*(S u (D.H v)+S (D.H u) v)+
        η^2*(2*S (D.H u) (D.H v)+(T+noise.variance)*cov P u v) := by
  let data:=P.prod N
  let X:=fun z (p : Ω×(E×ℝ))=>proj z (step η (W p.1) p.2)
  let A:=fun z x=>proj z (W x)
  let S:=fun a b=>∫ x,A a x*A b x ∂R
  let T:=energyInf D.lam (fun j=>∫ x,A (D.basis j) x^2 ∂R)
  have AX (z w : E) : cov P w z = proj (D.H z) w := (D.represent w z).trans (real_inner_comm ..)
  have I (a b) : Integrable (fun x=>A a x*A b x) R := (lp a).integrable_mul (lp b)
  have I2 (a) : Integrable (fun x=>A a x^2) R:=(memLp_two_iff_integrable_sq (lp a).aestronglyMeasurable).mp (lp a)
  have E:=D.expected_energy R W (fun i=>I2 (D.basis i)) hs
  have E1:Integrable (fun x=>cov P (W x) (W x)+noise.variance) R:=E.1.add (integrable_const _)
  have normint (z) : MemLp (X z) 2 (R.prod data) := by
    have m:Measurable (X z):=by dsimp [X,step,proj];fun_prop
    apply (memLp_two_iff_integrable_sq m.aestronglyMeasurable).mpr
    apply (integrable_prod_iff (m.pow_const 2).aestronglyMeasurable).mpr
    have L (x) :=transition P center N noise.sqInt noise.centered noise.variance noise.second η (W x) z
    constructor
    · exact Eventually.of_forall fun x=>(memLp_two_iff_integrable_sq (L x).1.aestronglyMeasurable).mp (L x).1
    · change Integrable (fun x=>∫ p,‖(proj z (step η (W x) p))^2‖ ∂data) R
      have eq (x) : (∫ p,(proj z (step η (W x) p))^2 ∂data)=
          (A z x)^2-(2*η)*(A z x*A (D.H z) x)+η^2*((cov P (W x) (W x)+noise.variance)*cov P z z+2*(A (D.H z) x)^2) := by
        calc
          _ = _ := (L x).2.2
          _ = _ := by dsimp only [A];rw [AX z (W x)];ring
      simp_rw [Real.norm_of_nonneg (sq_nonneg _),eq]
      exact ((I2 z).sub ((I z (D.H z)).const_mul _)).add (((E1.mul_const _).add ((I2 _).const_mul _)).const_mul _)
  have XY:Integrable (fun p=>X u p*X v p) (R.prod data):=(normint u).integrable_mul (normint v)
  change (∫ p,X u p*X v p ∂(R.prod data))=_
  rw [integral_prod _ XY]
  have ix (x) : (∫ p,X u (x,p)*X v (x,p) ∂data)=_ := (pair_transition P center noise η (W x) u v).2
  simp_rw [ix]
  have r (x) : proj u (W x)*proj v (W x)-η*(proj u (W x)*cov P (W x) v+proj v (W x)*cov P (W x) u)+
      η^2*((cov P (W x) (W x)+noise.variance)*cov P u v+2*cov P (W x) u*cov P (W x) v)=
      A u x*A v x-η*(A u x*A (D.H v) x + A (D.H u) x*A v x)+
      η^2*((cov P (W x) (W x)+noise.variance)*cov P u v+2*(A (D.H u) x*A (D.H v) x)) := by
    dsimp [A];rw [AX u (W x),AX v (W x)];ring
  simp_rw [r]
  have Q:Integrable (fun x=>A u x*A (D.H v) x+A (D.H u) x*A v x) R := (I ..).add (I ..)
  have Z:Integrable (fun x=>(cov P (W x) (W x)+noise.variance)*cov P u v+2*(A (D.H u) x*A (D.H v) x)) R :=
    (E1.mul_const _).add ((I ..).const_mul _)
  have Q':Integrable (fun x=>A u x*A v x-η*(A u x*A (D.H v) x+A (D.H u) x*A v x)) R := (I ..).sub (Q.const_mul _)
  rw [integral_add Q' (Z.const_mul _),integral_sub (I ..) (Q.const_mul _),integral_const_mul,integral_const_mul,
    integral_add (I ..) (I ..),integral_add (E1.mul_const _) ((I ..).const_mul _), integral_mul_const,integral_const_mul,
    integral_add E.1 (integrable_const _),E.2]
  simp;ring
end Spectrum
end
end Recurrent.Anytime.Gaussian
