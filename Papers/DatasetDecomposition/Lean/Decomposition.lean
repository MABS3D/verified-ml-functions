import Papers.Shared.Lean.Basic
namespace Recurrent.Decomposition
def lengths (n cap : ℕ) (hcap : 0<cap) : List ℕ :=
 if _h : n=0 then [] else
 let step := min cap (2^Nat.log2 n)
 step :: lengths (n-step) cap hcap
termination_by n
decreasing_by
 have : 0 < min cap (2^Nat.log2 n) := lt_min hcap (by positivity)
 omega
theorem conserve (n cap : ℕ) (hcap : 0<cap) : (lengths n cap hcap).sum=n := by
 induction n using Nat.strong_induction_on with
 | h n ih =>
   rw [lengths]
   split
   · rename_i h; simp [h]
   · rename_i hn
     have hp : 0 < min cap (2^Nat.log2 n) := lt_min hcap (by positivity)
     have hle : min cap (2^Nat.log2 n) ≤ n := (min_le_right ..).trans (Nat.log2_self_le (by omega))
     simp only [List.sum_cons]
     rw [ih _ (by omega)]; omega
theorem constant_tokens (b s : ℕ) (h : s ∣ b) : b/s*s=b := Nat.div_mul_cancel h
end Recurrent.Decomposition
