import Papers.Shared.Lean.Basic
namespace Recurrent.DeltaDistill
noncomputable section
open scoped BigOperators
def centered {d} (p r : Vec d) : Vec d := fun i => r i-dot p r
def agree (delta opd : ℝ) := if delta*opd>0 then delta else 0
theorem compatible (d o : ℝ) : 0≤agree d o*o := by
 unfold agree; split <;> rename_i h
 · exact le_of_lt h
 · simp
theorem center_zero {d} (p r : Vec d) (hp : ∑ i,p i=1) : dot p (centered p r)=0 := by
 unfold centered dot; simp [mul_sub,Finset.sum_sub_distrib,← Finset.sum_mul,hp]
end
end Recurrent.DeltaDistill
