import Papers.Shared.Lean.Basic
namespace Recurrent.ALAR
noncomputable section
def fraction (latent turns : ℕ) : ℝ := (latent:ℝ)/turns
def formatReward (ok : Bool) (a f : ℝ) := if ok then 1+a*f else -(a*f)
def diversity (d f μ : ℝ) := d*|f-μ|
theorem format_gap (a f : ℝ) :
 formatReward true a f-formatReward false a f=1+2*a*f := by simp [formatReward]; ring
theorem fraction_range (l n : ℕ) (h : l≤n) : 0≤fraction l n ∧ fraction l n≤1 := by
 by_cases hn : n=0
 · simp [hn,fraction]
 · have hp : (0:ℝ)<n := by exact_mod_cast Nat.pos_of_ne_zero hn
   constructor
   · unfold fraction; positivity
   · exact (div_le_one hp).2 (by exact_mod_cast h)
end
end Recurrent.ALAR
