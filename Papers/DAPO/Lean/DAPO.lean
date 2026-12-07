import Papers.Shared.Lean.Basic
namespace Recurrent.DAPO
noncomputable section
def ratio (new old : ℝ) := Real.exp (new-old)
def surrogate (r a lo hi : ℝ) := min (r*a) (max (1-lo) (min (1+hi) r)*a)
def lengthPenalty (len cap buffer : ℝ) := max (-1) (min 0 ((cap-buffer-len)/buffer))
theorem bounded_len (len cap buf : ℝ) : -1≤lengthPenalty len cap buf ∧ lengthPenalty len cap buf≤0 :=
 ⟨le_max_left ..,max_le (by norm_num) (min_le_left ..)⟩
theorem no_adv (r lo hi : ℝ) : surrogate r 0 lo hi=0 := by simp [surrogate]
def td (r γ v nxt : ℝ) := r+γ*nxt-v
end
end Recurrent.DAPO
