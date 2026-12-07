import Papers.Shared.Lean.Basic
namespace Recurrent.LTTuning
noncomputable section
open scoped BigOperators
def fusion (a h e : ℝ) := a*h+(1-a)*e
def risk (a h e r w d : ℝ) := a^2*h+(1-a)^2*e+2*a*(1-a)*r+w*a^2*d^2
def optimum (h e r w d : ℝ) := (e-r)/(h+e-2*r+w*d^2)
theorem minimizer (h e r w d a : ℝ) (hp : 0<h+e-2*r+w*d^2) :
 risk (optimum h e r w d) h e r w d ≤ risk a h e r w d := by
 have ident : risk a h e r w d-risk (optimum h e r w d) h e r w d =
  (h+e-2*r+w*d^2)*(a-optimum h e r w d)^2 := by
   unfold risk optimum; field_simp [ne_of_gt hp]; ring
 linarith [mul_nonneg hp.le (sq_nonneg (a-optimum h e r w d))]
theorem contraction (a h p e : ℝ) (ha : 0≤a) : |fusion a h e-fusion a p e|=a*|h-p| := by
 unfold fusion; rw [show a*h+(1-a)*e-(a*p+(1-a)*e)=a*(h-p) by ring, abs_mul,abs_of_nonneg ha]
theorem mse_split {n} (p x : Vec n) (μ g : ℝ) (hp : ∑ i,p i=1)
 (hm : ∑ i,p i*(x i-μ)=0) :
 (∑ i,p i*(x i-g)^2)=(∑ i,p i*(x i-μ)^2)+(g-μ)^2 := by
 calc
  _ = ∑ i,(p i*(x i-μ)^2+(2*(μ-g))*(p i*(x i-μ))+p i*(g-μ)^2) := by
   apply Finset.sum_congr rfl; intro _ _; ring
  _ = _ := by simp [Finset.sum_add_distrib,← Finset.mul_sum,← Finset.sum_mul,hp,hm]
end
end Recurrent.LTTuning
