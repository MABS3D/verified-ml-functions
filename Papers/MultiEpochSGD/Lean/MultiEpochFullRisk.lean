import Papers.MultiEpochSGD.Lean.MultiEpochOnePassRisk
import Papers.MultiEpochSGD.Lean.MultiEpochNoiseLaw
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {d n : ℕ}

theorem bias_coeff (x : Fin n→Vec d) (η : ℝ) (s : List (Fin n)) (c : Coeff d n) :
    (s.foldl (coeffStep x η) c).bias=(chron (fun j=>rowA η (x j)) s).mulVec c.bias := by
  induction s generalizing c with
  | nil=>simp [chron]
  | cons j t ih=>simp only [List.foldl_cons,ih,chron];rw [←mulVec_mulVec];rfl

theorem same_gains (x : Fin n→Vec d) (η : ℝ) (s : List (Fin n)) (c a : Coeff d n) (eq : c.gain=a.gain) :
    (s.foldl (coeffStep x η) c).gain=(s.foldl (coeffStep x η) a).gain := by
  induction s generalizing c a with
  | nil=>exact eq
  | cons j t ih=>apply ih;simp only [coeffStep,eq]

theorem fixed_excess (Q : Measure Γ) [IsProbabilityMeasure Q] (x : Fin n→Vec d) (lam u : Vec d)
    (η v : ℝ) (s : List (List (Fin n))) (Z : Fin n→Γ→ℝ) (hl : ∀ i,0 ≤ lam i)
    (lp : ∀ i,MemLp (Z i) 2 Q) (mean : ∀ i,(∫ w,Z i w ∂Q)=0)
    (cov : ∀ i j,(∫ w,Z i w*Z j w ∂Q)=if i=j then v else 0) :
    let w:=fun o=>s.flatten.foldl (fun t j=>act (sampleStep (x j) (Z j o) η) t) u
    (∫ o,testBias lam (w o) ∂Q)=testBias lam (chron (fun j=>rowA η (x j)) s.flatten *ᵥ u)+
      conditionalVariance x (axisFactor lam) η v s := by
  let c:=s.flatten.foldl (coeffStep x η) (coeffStart u)
  let c0:=s.flatten.foldl (coeffStep x η) (coeffStart (0:Vec d))
  have A (a : Vec d) (i): (axisFactor lam i ⬝ᵥ a)^2=lam i*(a i)^2:=by
    simp [axisFactor,mul_pow,sq_sqrt (hl i)]
  have split:=conditional_excess Q x η u (axisFactor lam) s.flatten Z (fun _=>v) lp mean cov
  simp_rw [A] at split
  have e:c.gain=c0.gain:=same_gains x η s.flatten (coeffStart u) (coeffStart (0:Vec d)) rfl
  change _=(1/2:ℝ)*(∑ l,lam l*((chron _ s.flatten *ᵥ u) l)^2)+conditionalVariance x (axisFactor lam) η v s
  refine split.trans ?_
  change (1/2:ℝ)*(∑ l,(lam l*(c.bias l)^2+∑ i,v*(lam l*(c.gain i l)^2)))=_
  rw [e,bias_coeff,conditionalVariance,sum_add_distrib,mul_add];congr 1
  simp_rw [A,←mul_sum];ring
end
end Recurrent.MultiEpoch
