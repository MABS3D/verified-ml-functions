import Papers.AnytimePretraining.Lean.AnytimeHilbertSpectrum
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
structure Noise (N : Measure ℝ) where
  sqInt : MemLp id 2 N
  centered : (∫ z : ℝ,z ∂N)=0
  variance : ℝ
  second : (∫ z : ℝ,z^2 ∂N)=variance
theorem Noise.nonneg {N : Measure ℝ} (n : Noise N) : 0 ≤ n.variance := by
  rw [←n.second];exact integral_nonneg fun x=>sq_nonneg x
namespace Spectrum
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)

include center

theorem conditional_step (η : ℝ) (w : E) (i : ℕ) :
    let l:=D.lam i
    let a:=proj (D.basis i) w
    let f:=fun p=>proj (D.basis i) (step η w p)
    MemLp f 2 (P.prod N) ∧ (∫ p,f p ∂(P.prod N))=(1-η*l)*a ∧
    (∫ p,f p^2 ∂(P.prod N))=diagD (η*l)*a^2+η^2*l*(cov P w w+noise.variance) := by
  dsimp only
  obtain ⟨lp,m,s⟩:=transition P center N noise.sqInt noise.centered noise.variance noise.second η w (D.basis i)
  simp only [D.axis w i,D.diag i] at m s
  refine ⟨lp,m.trans (by ring),s.trans ?_⟩
  unfold diagD;ring

theorem fresh_step {Ω : Type*} [MeasurableSpace Ω] (R : Measure Ω) [IsProbabilityMeasure R]
    (W : Ω→E) (wm : Measurable W) (η : ℝ)
    (hi : ∀ i,Integrable (fun x=>(proj (D.basis i) (W x))^2) R)
    (hs : Summable (fun i=>D.lam i*(∫ x,(proj (D.basis i) (W x))^2 ∂R))) (i : ℕ) :
    let M:=fun j=>∫ x,(proj (D.basis j) (W x))^2 ∂R
    let f:=fun p : Ω×(E×ℝ)=>proj (D.basis i) (step η (W p.1) p.2)
    let law:=R.prod (P.prod N)
    MemLp f 2 law ∧ (∫ p,(f p)^2 ∂law)=diagD (η*D.lam i)*M i+η^2*D.lam i*(energyInf D.lam M+noise.variance) := by
  let f:=fun p : Ω×(E×ℝ)=>proj (D.basis i) (step η (W p.1) p.2)
  let law:=R.prod (P.prod N)
  have fmm : Measurable f := by dsimp [f,step,proj];fun_prop
  have fm : AEStronglyMeasurable f law:=fmm.aestronglyMeasurable
  have E:=D.expected_energy R W hi hs
  have J (x : Ω) : Integrable (fun p=>(f (x,p))^2) (P.prod N) ∧
      (∫ p,(f (x,p))^2 ∂(P.prod N))=diagD (η*D.lam i)*(proj (D.basis i) (W x))^2+
        η^2*D.lam i*(cov P (W x) (W x)+noise.variance) := by
    obtain ⟨a,_,s⟩:=D.conditional_step center noise η (W x) i
    exact ⟨(memLp_two_iff_integrable_sq a.aestronglyMeasurable).mp a,s⟩
  have A:Integrable (fun x=>diagD (η*D.lam i)*(proj (D.basis i) (W x))^2) R:=(hi i).const_mul _
  have B:Integrable (fun x=>cov P (W x) (W x)+noise.variance) R:=E.1.add (integrable_const _)
  have I : Integrable (fun p=>f p^2) law := by
    refine (integrable_prod_iff (fm.pow 2)).mpr ⟨Eventually.of_forall (fun x=>(J x).1),?_⟩
    change Integrable (fun x=>∫ p,‖(f (x,p))^2‖ ∂(P.prod N)) R
    simp_rw [Real.norm_of_nonneg (sq_nonneg _),(J _).2]
    exact A.add (B.const_mul _)
  refine ⟨(memLp_two_iff_integrable_sq fm).mpr I,?_⟩
  change (∫ p,f p^2 ∂law)=_
  rw [integral_prod _ I];simp_rw [(J _).2]
  rw [integral_add A (B.const_mul _),integral_const_mul,integral_const_mul,integral_add E.1 (integrable_const _),E.2]
  simp
end Spectrum
end
end Recurrent.Anytime.Gaussian
