import Papers.Shared.Lean.Basic
namespace Recurrent.CompleteP
noncomputable section
/-- Multipliers in Table 1, for hidden residual blocks. m and l are positive width/depth ratios. -/
def residual (l a : ℝ) := l ^ (-a)
def hiddenLR (m l a : ℝ) := l ^ (a-1) / m
def normLR (l a : ℝ) := l ^ (a-1)
def hiddenVar (m : ℝ) := m⁻¹
def hiddenWD (m : ℝ) := m
def hiddenEps (m l a : ℝ) := residual l a / m
def readout (m : ℝ) := m⁻¹
def exponent (a k : ℝ) := -a + k*(a-1)
theorem complete_order (k : ℝ) : exponent 1 k = -1 := by unfold exponent; ring
theorem complete_lr (m l : ℝ) : hiddenLR m l 1 = m⁻¹ := by simp [hiddenLR, one_div]
/-- Exact linear and quadratic parts of a two-factor feature update (Appendix). -/
theorem bilinear_update (u v du dv x : ℝ) :
 ((u+du)*(v+dv)-u*v)*x = du*v*x + u*dv*x + du*dv*x := by ring
def reluVariance (h s l a : ℝ) (k : ℕ) := h * (1+s^2*l^(-2*a)/2)^k
theorem variance_step (h s l a : ℝ) (k : ℕ) :
 reluVariance h s l a (k+1) = reluVariance h s l a k * (1+s^2*l^(-2*a)/2) := by
 simp [reluVariance, pow_succ, mul_assoc]
end
end Recurrent.CompleteP
