import Papers.Shared.Lean.Basic
namespace Recurrent.HRPO
noncomputable section
def keep (c l r : ℝ) := Real.exp (-c*Real.log (1+Real.exp l)*r)
def hybrid (a token i h : ℝ) := a*token+Real.sqrt (1-a^2)*(i*h)
theorem unit_pair (a : ℝ) (h0 : 0≤a) (h1 : a≤1) :
 a^2+(Real.sqrt (1-a^2))^2=1 := by
 rw [Real.sq_sqrt (by nlinarith [mul_nonneg h0 (sub_nonneg.mpr h1)])]; ring
theorem pure_token (t i h : ℝ) : hybrid 1 t i h=t := by simp [hybrid]
end
end Recurrent.HRPO
