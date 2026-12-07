import Papers.ALM.Lean.ALM
import Papers.OPD2.Lean.DeltaDistill
namespace Recurrent.Alignment
noncomputable section
open scoped BigOperators
/-- Each next-token outcome has an event ID, such as a first byte, EOF or another shared special.
Pushing the two vocabularies to the same partition yields distributions on the same event space. -/
def push {v b : ℕ} (group : Fin v → Fin b) (p : Vec v) : Vec b :=
 fun j => ∑ i, if group i=j then p i else 0
theorem push_sum {v b : ℕ} (group : Fin v → Fin b) (p : Vec v) :
 ∑ j, push group p j = ∑ i, p i := by
 unfold push
 rw [Finset.sum_comm]
 simp
def tail {b} (s : Finset (Fin b)) (p : Vec b) := ∑ j ∈ Finset.univ \ s, p j
theorem selected_tail {b} (s : Finset (Fin b)) (p : Vec b) :
 (∑ j ∈ s, p j)+tail s p=∑ j, p j := by
 unfold tail
 rw [add_comm,Finset.sum_sdiff (Finset.subset_univ s)]
def eventKL {b} (s : Finset (Fin b)) (t p : Vec b) :=
 (∑ j ∈ s, t j*Real.log (t j/p j)) + tail s t*Real.log (tail s t/tail s p)
def binaryCenter (p chosen other : ℝ) := chosen-(p*chosen+(1-p)*other)
theorem center_formula (p chosen other : ℝ) :
 binaryCenter p chosen other=(1-p)*(chosen-other) := by unfold binaryCenter; ring
theorem equal_KL {b} (s : Finset (Fin b)) (p : Vec b) : eventKL s p p=0 := by
 simp [eventKL]
end
end Recurrent.Alignment
