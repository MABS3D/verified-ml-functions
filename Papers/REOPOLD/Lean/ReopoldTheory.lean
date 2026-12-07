import Papers.REOPOLD.Lean.Reopold
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
namespace Recurrent.Reopold
noncomputable section
open scoped BigOperators
def scoreNorm {v} (p : Vec v) (y : Fin v) := 1-2*p y+dot p p
theorem score_identity {v} (p : Vec v) (hp : ∑ i,p i=1) :
 (∑ i,p i*scoreNorm p i)=1-dot p p := by
 have hs (i : Fin v) : p i*scoreNorm p i = p i-2*(p i*p i)+p i*dot p p := by unfold scoreNorm; ring
 simp only [hs,Finset.sum_add_distrib,Finset.sum_sub_distrib,←Finset.mul_sum,←Finset.sum_mul,hp,one_mul,dot]
 ring
def shannon {v} (p : Vec v) := -(∑ i,p i*Real.log (p i))
theorem energy_entropy {v} (p : Vec v) (hp : ∑ i,p i=1) (hn : ∀ i, 0≤p i) :
 1-dot p p ≤ shannon p := by
 have hi (i : Fin v) : p i-p i*p i≤ -(p i*Real.log (p i)) := by
  by_cases z : p i=0
  · simp [z]
  · have e := Real.log_le_sub_one_of_pos (lt_of_le_of_ne (hn i) (Ne.symm z))
    nlinarith [mul_le_mul_of_nonneg_left e (hn i)]
 have h := Finset.sum_le_sum (s:=Finset.univ) (fun i _ => hi i)
 simpa [dot,shannon,Finset.sum_sub_distrib,hp] using h
def isRatio (new old : ℝ) := Real.exp (new-old)
def policyTerm (new old reward : ℝ) := isRatio new old*reward
theorem log_credit_upper (x l : ℝ) (hx : 0<x) (hl : 0<l) (hl1 : l<1) :
 Real.log x ≤ Real.log ((1-l)*x+l)/(1-l) := by
 let z := (1-l)*x+l
 have ha : 0<1-l := sub_pos.mpr hl1
 have hz : 0<z := by dsimp [z]; positivity
 have h1 := Real.log_le_sub_one_of_pos (div_pos hx hz)
 have h2 := Real.log_le_sub_one_of_pos (div_pos (by norm_num : (0:ℝ)<1) hz)
 rw [Real.log_div hx.ne' hz.ne'] at h1
 rw [Real.log_div (by norm_num : (1:ℝ)≠0) hz.ne',Real.log_one] at h2
 have he : (1-l)*(x/z-1)+l*(1/z-1)=0 := by field_simp [hz.ne']; dsimp [z]; ring
 apply (le_div_iff₀ ha).2
 change Real.log x*(1-l) ≤ Real.log z
 nlinarith [mul_le_mul_of_nonneg_left h1 ha.le,mul_le_mul_of_nonneg_left h2 hl.le]
def sequenceObjective (p : ℝ) := p*(Real.log (1/2)-Real.log p)+(1-p)/2*(Real.log (1/2)-Real.log (1-p))
set_option backward.isDefEq.respectTransparency false in
/-- One rollout stops after the first token with probability p; the other has length two
and a deterministic last token. The teacher and the frozen sampling policy use p0=1/2.
At p0 all detached log-ratios vanish. Differentiating the literal non-detached
length-normalised Eq. 16 still gives a nonzero derivative. -/
theorem variable_length_derivative :
 HasDerivAt sequenceObjective (-(1/2)) (1/2:ℝ) := by
 have hi := hasDerivAt_id (1/2:ℝ)
 have hc := hasDerivAt_const (1/2:ℝ) (Real.log (1/2))
 have h1 : HasDerivAt (fun p : ℝ => 1-p) (-1) (1/2) := by
  convert (hasDerivAt_const (1/2:ℝ) (1:ℝ)).sub hi using 1 <;> first | rfl | norm_num
 have h := (hi.mul (hc.sub (Real.hasDerivAt_log (by norm_num : (1/2:ℝ)≠0)))).add
  ((h1.div_const 2).mul (hc.sub (h1.log (by norm_num))))
 convert h using 1 <;> first | rfl | norm_num [sequenceObjective,Pi.sub_apply,id_eq]
end
end Recurrent.Reopold
