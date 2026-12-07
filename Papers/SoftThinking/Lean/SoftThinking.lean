import Papers.Shared.Lean.Basic
namespace Recurrent.SoftThinking
noncomputable section
open scoped BigOperators
def concept {v d} (p : Vec v) (e : Mat v d) : Vec d := fun j => ∑ i,p i*e i j
def entropy {v} (p : Vec v) := -(∑ i,p i*Real.log (p i))
def cold (h τ : ℝ) (prev : ℕ) := if h<τ then prev+1 else 0
def passAt (n c k : ℕ) : ℝ := 1-(Nat.choose (n-c) k : ℝ)/Nat.choose n k
theorem onehot {v d} (i : Fin v) (e : Mat v d) :
 concept (fun k => if k=i then 1 else 0) e = e i := by
 funext j; simp [concept,ite_mul]
theorem affine_exact {v} (p x : Vec v) (a b : ℝ) (hp : ∑ i,p i=1) :
 ∑ i,p i*(a*x i+b)=a*(∑ i,p i*x i)+b := by
 conv_rhs => rhs; rw [← one_mul b, ← hp]
 simp only [Finset.mul_sum,Finset.sum_mul,← Finset.sum_add_distrib]
 apply Finset.sum_congr rfl
 intro _ _
 ring
end
end Recurrent.SoftThinking
