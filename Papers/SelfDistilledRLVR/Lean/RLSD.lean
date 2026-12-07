import Papers.Shared.Lean.Basic
namespace Recurrent.RLSD
noncomputable section
def factor (sign delta ε : ℝ) := max (1-ε) (min (1+ε) (Real.exp (sign*delta)))
def credit (a sign delta ε : ℝ) := a*factor sign delta ε
theorem factor_pos (s d ε : ℝ) (he : ε<1) : 0<factor s d ε :=
 lt_of_lt_of_le (sub_pos.mpr he) (le_max_left ..)
theorem direction (a s d ε : ℝ) (he : ε<1) : 0<credit a s d ε ↔ 0<a := by
 exact mul_pos_iff_of_pos_right (factor_pos s d ε he)
theorem bayes_ratio (joint student reference : ℝ) (hs : student≠0) (hr : reference≠0) :
 (joint/reference)/student=(joint/student)/reference := by field_simp
end
end Recurrent.RLSD
