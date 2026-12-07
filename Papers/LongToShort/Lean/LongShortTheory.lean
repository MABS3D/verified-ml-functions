import Papers.LongToShort.Lean.LongShort
namespace Recurrent.LongShort
noncomputable section
open scoped BigOperators
def quad {d} (A : Mat d d) (v : Vec d) := ∑ i, ∑ j, v i*A i j*v j
def rawMoment {k d} (w : Vec k) (v : Mat k d) (i j : Fin d) := ∑ s,w s*v s i*v s j
theorem hutchinson {k d} (w : Vec k) (v : Mat k d) (A : Mat d d)
 (h : ∀ i j, rawMoment w v i j = if i=j then 1 else 0) :
 (∑ s,w s*quad A (v s))=∑ i,A i i := by
 calc
  _ = ∑ s, ∑ i, ∑ j, A i j*(w s*v s i*v s j) := by
   simp only [quad,Finset.mul_sum]
   apply Finset.sum_congr rfl; intro s _
   apply Finset.sum_congr rfl; intro i _
   apply Finset.sum_congr rfl; intro j _; ring
  _ = ∑ i, ∑ j, A i j * rawMoment w v i j := by
   rw [Finset.sum_comm]
   apply Finset.sum_congr rfl; intro i _
   rw [Finset.sum_comm]; simp [rawMoment,Finset.mul_sum]
  _ = _ := by simp [h, mul_ite]
def taylor {d} (gradient step : Vec d) (H : Mat d d) := dot gradient step+quad H step/2
theorem stationary {d} (step : Vec d) (H : Mat d d) : taylor (fun _ => 0) step H=quad H step/2 := by simp [taylor,dot]
def isotropic {d} (H : Mat d d) (step : Vec d) := dot step step/d*(∑ i,H i i)
def normalize (s lo hi : ℝ) : Option ℝ := if hi=lo then none else some ((s-lo)/(hi-lo))
def merged {d} (base reason weights : Vec d) : Vec d := fun j => base j+weights j*(reason j-base j)
theorem no_delta {d} (a weights : Vec d) : merged a a weights=a := by funext j; simp [merged]
end
end Recurrent.LongShort
