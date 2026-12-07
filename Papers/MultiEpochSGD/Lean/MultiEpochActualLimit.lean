import Papers.MultiEpochSGD.Lean.MultiEpochRiskLimit
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {d : ℕ}

/-- Full risk of the stochastic algorithm, including the original labels shared across all epochs. -/
theorem labelled_G1 (P : Measure Ω) [IsProbabilityMeasure P] (Q : Measure Γ) [IsProbabilityMeasure Q]
    (x : Ω→Vec d) (lam u : Vec d) (hx : ∀ i,BVar (fun w=>x w i))
    (cov : intMat P (fun z=>rowH (x z))=diagonal lam) (μ D v a : ℝ)
    (hm : 0<μ) (md : μ ≤ D^2) (hv : 0<v) (ha : 0<a)
    (lower : ∀ i,μ ≤ lam i) (upper : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (j : Fin d) (minEv : lam j=μ) (signal : u j≠0) (K N : ℕ→ℕ) (η : ℕ→ℝ)
    (adm : ∀ᶠ t in atTop,0<K t ∧ 0<N t ∧ 0<η t ∧ η t*D^2 ≤ 1 ∧ a ≤ (K t:ℝ)*(N t:ℝ)*η t)
    (horizon : Tendsto (fun t=>(K t:ℝ)*(N t:ℝ)) atTop atTop)
    (scale : Tendsto (fun t=>η t*(K t)*((K t:ℝ)*(N t))^(3/4:ℝ)) atTop (𝓝 0))
    (Z : (t : ℕ)→Fin (N t)→Γ→ℝ) (lp : ∀ t i,MemLp (Z t i) 2 Q) (mean : ∀ t i,(∫ o,Z t i o ∂Q)=0)
    (noise : ∀ t i j,(∫ o,Z t i o*Z t j o ∂Q)=if i=j then v else 0) :
    Tendsto (fun t=>averagedRisk P Q x (Z t) lam u (η t) (K t)/
      (meanBias lam u (η t) (K t*N t)+paperVariance lam (η t) v (K t) (N t))) atTop (𝓝 1) := by
  simp_rw [fun t=>actual_split P Q x (Z t) lam u (η t) v (K t) hx (fun i=>hm.le.trans (lower i)) (lp t) (mean t) (noise t)]
  exact replay_G1 P x lam u hx cov μ D v a hm md hv ha lower upper bound j minEv signal K N η adm horizon scale
end
end Recurrent.MultiEpoch
