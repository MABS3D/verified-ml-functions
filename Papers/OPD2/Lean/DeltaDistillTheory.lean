import Papers.OPD2.Lean.DeltaDistill
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
namespace Recurrent.DeltaDistill.Theory
noncomputable section
open scoped BigOperators
def scoreUpdate {n} (p r score : Vec n) := ∑ i, p i * r i * score i
theorem baseline_invariant {n} (p r s : Vec n) (hs : dot p s=0) :
    scoreUpdate p (centered p r) s = scoreUpdate p r s := by
  simp only [scoreUpdate,centered,mul_sub,sub_mul,Finset.sum_sub_distrib]
  have h : (∑ i, p i * dot p r * s i) = dot p r * dot p s := by
    conv_rhs => rhs; unfold dot
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [h,hs,mul_zero,sub_zero]

/-- Fixed-prefix negative reverse KL is the mean teacher-vs-student token reward. -/
theorem conditional_objective {n} (p t : Vec n) (hp : ∀ i, 0<p i) (ht : ∀ i, 0<t i) :
    -(∑ i, p i * Real.log (p i/t i)) = ∑ i, p i * (Real.log (t i)-Real.log (p i)) := by
  rw [← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.log_div (hp i).ne' (ht i).ne']
  ring

def bernRoot (p : ℝ) :=
  p*(Real.log p - Real.log (1/2)) + (1-p)*(Real.log (1-p)-Real.log (1/2))
def treeKL (c p : ℝ) := bernRoot p + p*c
set_option backward.isDefEq.respectTransparency false in
/-- Eq. 3 is a local score rule. A branch with conditional KL c, independent of p,
contributes p*c to the full trajectory KL. The root is matched at p = 1/2. -/
theorem tree_derivative (c : ℝ) : HasDerivAt (treeKL c) c (1/2:ℝ) := by
  have hi := hasDerivAt_id (1/2:ℝ)
  have hc := hasDerivAt_const (1/2:ℝ) (Real.log (1/2))
  have h1 : HasDerivAt (fun p : ℝ => 1-p) (-1) (1/2) := by
    convert (hasDerivAt_const (1/2:ℝ) (1:ℝ)).sub hi using 1 <;> first | rfl | norm_num
  have hx := (hi.mul ((hi.log (by norm_num)).sub hc)).add (h1.mul ((h1.log (by norm_num)).sub hc))
  have hh := hx.add (hi.mul_const c)
  convert hh using 1 <;> first | rfl | norm_num [bernRoot,treeKL,Pi.sub_apply,id_eq]

def conditionalExample := (1/2:ℝ) * Real.log ((1/2)/(1/4)) + (1/2:ℝ)*Real.log ((1/2)/(3/4))
theorem conditionalExample_pos : 0<conditionalExample := by
  have eq : conditionalExample = (1/2:ℝ)*Real.log (4/3) := by
    unfold conditionalExample
    rw [← mul_add,← Real.log_mul (by norm_num) (by norm_num)]
    norm_num
  rw [eq]
  exact mul_pos (by norm_num) (Real.log_pos (by norm_num))
end
end Recurrent.DeltaDistill.Theory
