import Papers.MultiEpochSGD.Lean.MultiEpochInfluence
import Mathlib.MeasureTheory.Function.L2Space
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset MeasureTheory
open scoped BigOperators

/-- Population excess risk with any finite factor of the test covariance.
The rows of the factor can be the square-root-scaled eigenvectors, or a redundant frame. -/
theorem conditional_excess {d n : ℕ} {J Ω : Type*} [Fintype J] [MeasurableSpace Ω]
    (P : Measure Ω) [IsProbabilityMeasure P] (x : Fin n→Vec d) (η : ℝ) (e : Vec d) (u : J→Vec d)
    (order : List (Fin n)) (Z : Fin n→Ω→ℝ) (v : Fin n→ℝ)
    (lp : ∀ i,MemLp (Z i) 2 P) (mean : ∀ i,(∫ w,Z i w ∂P)=0)
    (cov : ∀ i j,(∫ w,Z i w*Z j w ∂P)=if i=j then v i else 0) :
    let c:=order.foldl (coeffStep x η) (coeffStart e)
    let w:=fun o=>order.foldl (fun t j=>act (sampleStep (x j) (Z j o) η) t) e
    (∫ o,(1/2:ℝ)*∑ k,(u k ⬝ᵥ (w o))^2 ∂P)=
      (1/2:ℝ)*∑ k,((u k ⬝ᵥ c.bias)^2+∑ i,v i*(u k ⬝ᵥ c.gain i)^2) := by
  let c:=order.foldl (coeffStep x η) (coeffStart e)
  let w:=fun o=>order.foldl (fun t j=>act (sampleStep (x j) (Z j o) η) t) e
  have intsq (k : J) : Integrable (fun o=>(u k ⬝ᵥ (w o))^2) P := by
    have eq (o) : u k ⬝ᵥ (w o)=u k ⬝ᵥ c.bias+∑ i,(u k ⬝ᵥ c.gain i)*Z i o := by
      change u k ⬝ᵥ (order.foldl _ e)=_
      rw [←coeff_path x η e order (fun i=>Z i o),coeff_proj]
    have L : MemLp (fun o=>(u k ⬝ᵥ c.bias)+∑ i,(u k ⬝ᵥ c.gain i)*Z i o) 2 P :=
      (memLp_const (u k ⬝ᵥ c.bias)).add (memLp_finsetSum univ (fun i _=>(lp i).const_mul _))
    simp_rw [eq];exact (memLp_two_iff_integrable_sq L.aestronglyMeasurable).mp L
  change (∫ o,(1/2:ℝ)*∑ k,(u k ⬝ᵥ (w o))^2 ∂P)=_
  rw [integral_const_mul,integral_finsetSum _ (fun k _=>intsq k)]
  congr 1;apply sum_congr rfl;intro k _;exact conditional_probe P x η e (u k) order Z v lp mean cov

theorem factored_quadratic {d : ℕ} {J : Type*} [Fintype J] (u : J→Vec d) (e : Vec d) :
    e ⬝ᵥ ((∑ k,Matrix.vecMulVec (u k) (u k)).mulVec e)=∑ k,(u k ⬝ᵥ e)^2 := by
  simp only [Matrix.sum_mulVec,outer_action,dotProduct,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  rw [sum_comm];apply sum_congr rfl;intro i _
  rw [sq,sum_mul];apply sum_congr rfl;intro j _;ring
end
end Recurrent.MultiEpoch
