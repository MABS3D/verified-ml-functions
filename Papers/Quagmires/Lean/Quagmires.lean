import Papers.SoftThinking.Lean.SoftThinking
namespace Recurrent.Quagmires
noncomputable section
def passRate := SoftThinking.passAt
theorem no_success (n k : ℕ) (h : k≤n) : passRate n 0 k=0 := by
 have hp : (Nat.choose n k : ℝ)≠0 := by exact_mod_cast (Nat.choose_pos h).ne'
 simp [passRate,SoftThinking.passAt,hp]
def heldout {n} (lp : Vec n) := -(∑ i,lp i)/(n:ℝ)
end
end Recurrent.Quagmires
