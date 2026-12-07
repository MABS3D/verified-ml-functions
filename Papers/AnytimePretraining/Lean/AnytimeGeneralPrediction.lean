import Papers.AnytimePretraining.Lean.AnytimeUnequalRisk
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal ENNReal
namespace Spectrum
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
include center
theorem online_unequal_bound (w : E) {τ γ : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (trace : Summable D.lam) (cap : τ*(∑' i,D.lam i) ≤ 1/2) (energy : cov P w w ≤ noise.variance)
    {burn n : ℕ} (hb : 0<burn) (hn : 1<n) :
    let init:=fun i=>proj (D.basis i) w^2
    let η:=powerRate τ γ
    let L:=pathLaw (P.prod N) η w (burn+n-1)
    let R:=fun i=>crossRisk (decay (D.lam i) η) (fun t=>stepsInf D.lam init η noise.variance t i) (D.lam i) burn n
    let B:=fun i=>burnBound (D.lam i) (init i) τ γ (7*noise.variance) burn n
    (∫ p,predictionRisk P N (average burn n p) ∂L)-noise.variance/2=∑' i,R i ∧
    (∫ p,predictionRisk P N (average burn n p) ∂L)-noise.variance/2 ≤ ∑' i,B i := by
  let η:=powerRate τ γ
  let init:=fun i=>proj (D.basis i) w^2
  let L:=pathLaw (P.prod N) η w (burn+n-1)
  let R:=fun i=>crossRisk (decay (D.lam i) η) (fun t=>stepsInf D.lam init η noise.variance t i) (D.lam i) burn n
  let avg:=average (E:=E) burn n
  have hi (i):0 ≤ init i:=sq_nonneg _
  have hI : Summable (fun i=>D.lam i*init i):=(D.spec_sum w).summable
  have ein : energyInf D.lam init ≤ noise.variance:=((D.spec_sum w).tsum_eq.le).trans energy
  have rates (j) : 0 ≤ η j ∧ η j ≤ τ := by
    refine ⟨mul_nonneg hτ.le (rpow_nonneg (Nat.cast_nonneg _) _),?_⟩
    simpa [η,powerRate] using rate_anti hτ.le hg.le (Nat.zero_le j)
  have s (t) := (uniform_moment_infinite D.lam init η τ noise.variance D.nonneg hi noise.nonneg hτ.le trace hI cap rates t).1
  have B:=unequal_countable D.lam init hτ hg hh noise.nonneg D.nonneg hi trace hI cap ein hb hn
  have window (i) := D.window_mode center noise w η burn n (burn+n-1) le_rfl s i
  let m:=fun i=>∫ p,(proj (D.basis i) (avg p))^2 ∂L
  have eq (i):D.lam i*m i=2*R i:=by have H: D.lam i/2*m i=R i:=(window i).2; linarith
  have sm : Summable (fun i=>D.lam i*m i):=by simp_rw [eq];exact B.1.mul_left 2
  have E:=D.expected_energy L avg (fun i=>(window i).1) sm
  have sum : energyInf D.lam m=2*∑' i,R i:=by unfold energyInf;simp_rw [eq];rw [tsum_mul_left]
  have V : (∫ p,predictionRisk P N (avg p) ∂L)-noise.variance/2=∑' i,R i := by
    simp_rw [test_risk P noise]
    rw [integral_div,integral_add E.1 (integrable_const _),show (∫ p,cov P (avg p) (avg p) ∂L)=energyInf D.lam m from E.2,sum]
    simp;ring
  exact ⟨V,V.le.trans B.2.2⟩
end Spectrum
end
end Recurrent.Anytime.Gaussian
