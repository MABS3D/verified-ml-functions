import Papers.Shared.Lean.Basic
namespace Recurrent.MIR
noncomputable section
def objective (clean masked weight : ℝ) := clean+weight*masked
def softQ (n u e a b α ρ : ℝ) := e+(a*n^(-ρ)+b*u^(-ρ/(1+α)))^(α/ρ)
def exponent (a : ℝ) := a/(1+a)
def eff (u r star : ℝ) := u+u*star*(1-Real.exp (-r/star))
theorem first_epoch (u star : ℝ) : eff u 0 star=u := by simp [eff]
theorem sublinear (a : ℝ) (ha : 0<a) : 0<exponent a ∧ exponent a<1 := by
 have hp : 0<1+a := by linarith
 exact ⟨div_pos ha hp,(div_lt_one hp).2 (by linarith)⟩
end
end Recurrent.MIR
