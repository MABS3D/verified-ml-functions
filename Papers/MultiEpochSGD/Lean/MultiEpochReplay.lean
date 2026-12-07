import Papers.MultiEpochSGD.Lean.MultiEpochShuffleRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset
open scoped BigOperators
/-- z(0) is the most recently visited example. The recursion first replays
the older examples, then makes the ordinary chronological SGD step. -/
def replay (q η : ℝ) (init : ℝ) (z : ℕ→ℝ) : ℕ→ℝ
  | 0=>init
  | n+1=>q*replay q η init (fun t=>z (t+1)) n+η*z 0
theorem replay_sum (q η init : ℝ) (n : ℕ) (z : ℕ→ℝ) :
    replay q η init z n = q^n*init+η*∑ i∈range n,q^i*z i := by
  induction n generalizing z with
  | zero=>simp [replay]
  | succ n ih=>
    rw [replay,ih,pow_succ,sum_range_succ']
    simp only [pow_zero,one_mul,pow_succ]
    have X : (∑ i∈range n,q^i*q*z (i+1))=q*∑ i∈range n,q^i*z (i+1) := by
      rw [mul_sum];apply sum_congr rfl;intro i _;ring
    rw [X];ring
theorem scalar_step_is_replay {x θ y η l : ℝ} (h : x^2=l) :
    sgd θ x y η=(1-η*l)*θ+η*(x*y) := by rw [affine_update,h];ring

/-- K epochs of the same stable scalar Hessian. Rows are indexed latest first
both within an epoch and across epochs, so the weights factor with no approximation. -/
theorem epoch_replay (q η init : ℝ) (k n : ℕ) (z : ℕ→ℕ→ℝ) :
    replay (q^n) 1 init (fun e=>replay q η 0 (z e) n) k =
     q^(k*n)*init+η*∑ e∈range k,∑ i∈range n,((q^n)^e*q^i)*z e i := by
  rw [replay_sum]
  simp_rw [replay_sum]
  rw [←pow_mul,Nat.mul_comm n k]
  simp only [mul_zero,zero_add,one_mul]
  congr 1
  rw [mul_sum];apply sum_congr rfl;intro e _
  rw [←mul_assoc,mul_sum,mul_sum];apply sum_congr rfl;intro i _;ring
end
end Recurrent.MultiEpoch
