import Papers.Shared.Lean.Basic
namespace Recurrent.LongShort
noncomputable section
def merge (w d l : ℝ) := w+l*d
def coeff (base a s μ : ℝ) := base+a*(2*s-1-μ)
def saliency (trace delta2 : ℝ) := trace*delta2
theorem mean_shift (base a s : ℝ) : coeff base a s s=base+a*(s-1) := by unfold coeff; ring
theorem hutchinson_two (a b c d : ℝ) :
 ((a+b+c+d)+(a-b-c+d)+(a-b-c+d)+(a+b+c+d))/4=a+d := by ring
end
end Recurrent.LongShort
