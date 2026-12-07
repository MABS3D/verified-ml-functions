import Papers.MultiEpochSGD.Lean.MultiEpochVarianceReplacement
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] {d n : ℕ}

theorem bias_keeps_zero (x : Fin n→Vec d) (η : ℝ) (s : List (Fin n)) (c : Coeff d n) (h : c.bias=0) :
    (s.foldl (coeffStep x η) c).bias=0 := by
  induction s generalizing c with
  | nil=>exact h
  | cons j t ih=>apply ih;change _ *ᵥ c.bias=0;rw [h,mulVec_zero]

/-- At fixed features and orders the variance component is the test risk of the
centered chain started at zero, reusing one random label per original row. -/
theorem conditionalVariance_integral (P : Measure Ω) [IsProbabilityMeasure P] (x : Fin n→Vec d)
    (u : J→Vec d) (η v : ℝ) (s : List (List (Fin n))) (Z : Fin n→Ω→ℝ)
    (lp : ∀ i,MemLp (Z i) 2 P) (mean : ∀ i,(∫ w,Z i w ∂P)=0)
    (cov : ∀ i j,(∫ w,Z i w*Z j w ∂P)=if i=j then v else 0) :
    let w:=fun o=>s.flatten.foldl (fun t j=>act (sampleStep (x j) (Z j o) η) t) (0:Vec d)
    (∫ o,(1/2:ℝ)*∑ l,(u l ⬝ᵥ w o)^2 ∂P)=conditionalVariance x u η v s := by
  have H:=conditional_excess P x η (0:Vec d) u s.flatten Z (fun _=>v) lp mean cov
  have zero:=bias_keeps_zero x η s.flatten (coeffStart (0:Vec d)) rfl
  dsimp only at H ⊢
  rw [H,conditionalVariance,zero]
  simp only [dotProduct_zero,zero_pow (by decide : 2≠0),zero_add,←mul_sum]
  ring
end
end Recurrent.MultiEpoch
