import Papers.Shared.Lean.Basic
namespace Recurrent.ResFormer
noncomputable section
open scoped BigOperators
def mix (p q first current : ℝ) := p*first + q*current
def tied (p first current : ℝ) := mix p (1-p) first current
def neuTreno (a p v₁ v : ℝ) := a + p*(v₁-v)
def dense {n : ℕ} (a v : Vec n) := dot a v
def plusWeight {n : ℕ} (s : ℝ) (u : Vec n) := fun i => s*softmax u i
theorem tied_same (p x : ℝ) : tied p x x = x := by unfold tied mix; ring
theorem attention_distrib {n : ℕ} (a first curr : Vec n) (p q : ℝ) :
 dot a (fun i => mix p q (first i) (curr i)) = mix p q (dot a first) (dot a curr) := by
 simp only [dot, mix, Finset.mul_sum, ← Finset.sum_add_distrib]
 apply Finset.sum_congr rfl
 intro i _
 ring
end
end Recurrent.ResFormer
