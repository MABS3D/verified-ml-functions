import Papers.DatasetDecomposition.Lean.Decomposition
import Mathlib.Algebra.BigOperators.Intervals
namespace Recurrent.Decomposition
open scoped BigOperators
/-- Each returned bucket is itself a power of two, even for the short remainder. -/
theorem dyadic_bounded (n k s : ℕ) (hm : s∈lengths n (2^k) (by positivity)) :
 (∃ j : ℕ,s=2^j) ∧ s≤2^k := by
 induction n using Nat.strong_induction_on with
 | h n ih =>
   rw [lengths] at hm
   split at hm
   · simp at hm
   · rename_i hn
     have hp : 0<min (2^k) (2^Nat.log2 n) := lt_min (by positivity) (by positivity)
     rcases List.mem_cons.mp hm with he|ht
     · subst s
       constructor
       · by_cases h : 2^k ≤ 2^Nat.log2 n
         · exact ⟨k,min_eq_left h⟩
         · exact ⟨_,min_eq_right (by omega)⟩
       · exact min_le_left _ _
     · exact ih _ (by omega) ht

/-- Twice the accumulated context over every position, including empty documents. -/
theorem context_sum (l : List ℕ) :
 2*(l.map (fun n=>∑ j ∈ Finset.range n,j)).sum = (l.map (fun n=>n*(n-1))).sum := by
 induction l with
 | nil => simp
 | cons n l ih =>
   simp only [List.map_cons,List.sum_cons,Nat.mul_add,ih]
   rw [Nat.mul_comm 2,Finset.sum_range_id_mul_two]

def successorTarget (doc nextDoc token : Int) : Option Int :=
 if 0≤doc ∧ doc=nextDoc then some token else none

theorem target_iff (doc nextDoc token y : Int) :
 successorTarget doc nextDoc token=some y ↔ 0≤doc ∧ doc=nextDoc ∧ token=y := by
 unfold successorTarget
 constructor
 · intro h
   split at h
   · rename_i hc
     exact ⟨hc.1,hc.2,Option.some.inj h⟩
   · contradiction
 · rintro ⟨hn,hd,rfl⟩
   rw [if_pos ⟨hn,hd⟩]
end Recurrent.Decomposition
