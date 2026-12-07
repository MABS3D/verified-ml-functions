import Papers.Shared.Lean.Basic
namespace Recurrent.ReasonScaling
noncomputable section
def pretrain (n t : ℝ) := 6*n*t
def linReward (r slope logc ref : ℝ) := r+slope*(logc-ref)
def intercept (a b g loss : ℝ) := a+b*Real.exp (-g*loss)
def slope (a b g logt logn : ℝ) := a+b*logt+g*logn
theorem per_decade (r b x ref : ℝ) : linReward r b (x+1) ref-linReward r b x ref=b := by unfold linReward; ring
theorem at_ref (r b ref : ℝ) : linReward r b ref ref=r := by simp [linReward]
end
end Recurrent.ReasonScaling
