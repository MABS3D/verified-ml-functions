import Papers.MultiEpochSGD.Lean.MultiEpochChronology
import Papers.MultiEpochSGD.Lean.MultiEpochVarianceBound
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω α : Type*} [MeasurableSpace Ω] {d n : ℕ}

theorem flat_lengths (bs : List (List α)) : (∑ j : Fin bs.length,(bs.get j).length)=bs.flatten.length := by
  induction bs with
  | nil=>simp
  | cons h t ih=>
    change (∑ j : Fin (t.length+1),((h::t).get j).length)=_
    rw [Fin.sum_univ_succ];change h.length+∑ j : Fin t.length,(t.get j).length=_
    rw [ih,List.flatten_cons,List.length_append]

theorem sampled_list {I Ω : Type*} (A : Ω→Sq d) (z : I→Ω) (s : List I) :
    epochProd A s.length (fun i=>z (s.get i))=chron (fun i=>A (z i)) s := by
  induction s with
  | nil=>rfl
  | cons h t ih=>change epochProd A t.length (fun i=>z (t.get i))*A (z h)=chron (fun i=>A (z i)) t*A (z h);rw [ih]

theorem sampled_flat {I Ω : Type*} (A : Ω→Sq d) (z : I→Ω) (bs : List (List I)) :
    blockProd bs.length (fun j=>epochProd A (bs.get j).length (fun i=>z ((bs.get j).get i)))=
    chron (fun i=>A (z i)) bs.flatten := by
  rw [chron_blocks]
  apply congrArg (blockProd bs.length);funext j;exact sampled_list A z (bs.get j)

theorem actual_list_energy (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (η D : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2)
    (bound : ∀ w,venergy (x w) ≤ D^2) (bs : List (List (Fin n))) (nd : ∀ t∈bs,t.Nodup) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    (∫ z,frob2 (chron (fun i=>A (z i)) bs.flatten-R^bs.flatten.length) ∂(batchLaw P n)) ≤
      (bs.length:ℝ)*bs.flatten.length*η^2*D^4 := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  let len:=fun j : Fin bs.length=>(bs.get j).length
  let order (j : Fin bs.length) : Fin (len j)↪Fin n :=
    ⟨(bs.get j).get,List.nodup_iff_injective_get.mp (nd _ (List.get_mem bs j))⟩
  have H:=arbitrary_bounded_replay P x m η D he stable bound n bs.length len order
  have s : (∑ j,len j)=bs.flatten.length:=flat_lengths bs
  have sr : (∑ j,(len j:ℝ))=(bs.flatten.length:ℝ):=by rw [←Nat.cast_sum,s]
  change (∫ z,frob2 (blockProd bs.length (fun j=>epochProd A (bs.get j).length (fun i=>z ((bs.get j).get i)))-R^(∑ j,len j)) ∂(batchLaw P n)) ≤ (bs.length:ℝ)*(∑ j,(len j:ℝ))*η^2*D^4 at H
  simp_rw [sampled_flat A _ bs,s,sr] at H
  exact H

theorem suffix_size_bounds (bs : List (List (Fin n))) (nd : ∀ t∈bs,t.Nodup) (i : Fin n) (j : Fin bs.length) :
    let L:=suffixSchedule bs i j
    L.length ≤ bs.length ∧ L.flatten.length ≤ bs.length*n ∧ (∀ t∈L,t.Nodup) := by
  let L:=suffixSchedule bs i j
  have V:=suffix_valid bs i j nd n (fun t ht=>by simpa using (nd t ht).length_le_card)
  obtain ⟨num,du,bound⟩:=V
  refine ⟨num,?_,du⟩
  rw [←flat_lengths]
  have C:=sum_le_sum (s:=univ) (fun t : Fin L.length=>fun _=>bound (L.get t) (List.get_mem L t))
  exact C.trans (by simpa [Nat.mul_comm] using Nat.mul_le_mul_right n num)

theorem chron_observable {F : Ω→α→Sq d} (a : ∀ i,BMat (fun w=>F w i)) (s : List α) :
    BMat (fun w=>chron (F w) s) := by
  induction s with
  | nil=>exact BMat.constant _
  | cons h t ih=>exact ih.mul (a h)

theorem actual_suffix_energy (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (η D : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2)
    (bound : ∀ w,venergy (x w) ≤ D^2) (bs : List (List (Fin n))) (nd : ∀ t∈bs,t.Nodup)
    (i : Fin n) (j : Fin bs.length) :
    let L:=suffixSchedule bs i j
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    (∫ z,frob2 (chron (fun l=>A (z l)) L.flatten-R^L.flatten.length) ∂(batchLaw P n)) ≤
      (bs.length:ℝ)^2*n*η^2*D^4 := by
  let L:=suffixSchedule bs i j
  obtain ⟨num,len,du⟩:=suffix_size_bounds bs nd i j
  refine (actual_list_energy P x m η D he stable bound L du).trans ?_
  have N: (L.length:ℝ) ≤ bs.length:=by exact_mod_cast num
  have T: (L.flatten.length:ℝ) ≤ bs.length*n:=by exact_mod_cast len
  have Z:=mul_le_mul N T (Nat.cast_nonneg _) (Nat.cast_nonneg _)
  rw [←mul_assoc,←sq] at Z
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right Z (sq_nonneg _)) (by positivity)
end
end Recurrent.MultiEpoch
