import Papers.MultiEpochSGD.Lean.MultiEpochIntegralReplay
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {α : Type*} {n d : ℕ}

def chron (A : α→Sq d) : List α→Sq d
  | []=>1
  | j::rest=>chron A rest*A j
theorem chron_append (A : α→Sq d) (s t : List α) : chron A (s++t)=chron A t*chron A s := by
  induction s with
  | nil=>simp [chron]
  | cons j s ih=>simp [chron,ih,mul_assoc]
theorem chron_get (A : α→Sq d) (s : List α) : chron A s=epochProd A s.length s.get := by
  induction s with
  | nil=>rfl
  | cons j s ih=>change chron A s*A j=epochProd A s.length s.get*A j;rw [ih]
theorem chron_blocks (A : α→Sq d) (s : List (List α)) :
    chron A s.flatten=blockProd s.length (fun j=>chron A (s.get j)) := by
  induction s with
  | nil=>rfl
  | cons h t ih=>
    rw [List.flatten_cons,chron_append]
    change chron A t.flatten*chron A h=blockProd t.length (fun j=>chron A (t.get j))*chron A h;rw [ih]
theorem chron_contractive (A : α→Sq d) (s : List α) (h : ∀ i,Contractive (A i)) :
    Contractive (chron A s) := by rw [chron_get];exact epoch_contractive A h _ _

def afterRow [DecidableEq α] (i : α) : List α→List α
  | []=>[]
  | j::rest=>if j=i then rest else afterRow i rest
theorem after_nodup [DecidableEq α] (i : α) (s : List α) (h : s.Nodup) : (afterRow i s).Nodup := by
  induction s with
  | nil=>exact List.nodup_nil
  | cons j s ih=>simp only [afterRow];split_ifs <;> first | exact (List.nodup_cons.mp h).2 | exact ih (List.nodup_cons.mp h).2
theorem after_length [DecidableEq α] (i : α) (s : List α) : (afterRow i s).length ≤ s.length := by
  induction s with
  | nil=>rfl
  | cons j s ih=>simp only [afterRow,List.length_cons];split_ifs <;> omega
/-- Each row's actual chronological suffix after its visit in epoch j. Epochs in the
suffix remain separate, so every retained list samples without replacement. -/
def suffixSchedule [DecidableEq α] : (s : List (List α))→α→Fin s.length→List (List α)
  | [],_,j=>Fin.elim0 j
  | h::t,i,j=>Fin.cases (afterRow i h::t) (fun l=>suffixSchedule t i l) j

theorem suffix_valid [DecidableEq α] (s : List (List α)) (i : α) (j : Fin s.length)
    (h : ∀ t∈s,t.Nodup) (N : ℕ) (len : ∀ t∈s,t.length ≤ N) :
    let b:=suffixSchedule s i j
    b.length ≤ s.length ∧ (∀ t∈b,t.Nodup) ∧ (∀ t∈b,t.length ≤ N) := by
  induction s with
  | nil=>exact Fin.elim0 j
  | cons hd tl ih=>
    have H (t) (ht:t∈tl):t.Nodup:=h t (List.mem_cons_of_mem _ ht)
    have L (t) (ht:t∈tl):t.length ≤ N:=len t (List.mem_cons_of_mem _ ht)
    refine Fin.cases ?_ (fun k=>?_) j
    · simp only [suffixSchedule,Fin.cases_zero,List.length_cons,le_refl,true_and]
      constructor
      · intro t ht;rcases List.mem_cons.mp ht with eq|hit
        · exact eq ▸ after_nodup i hd (h hd (by simp))
        · exact H t hit
      · intro t ht;rcases List.mem_cons.mp ht with eq|hit
        · exact eq ▸ (after_length i hd).trans (len hd (by simp))
        · exact L t hit
    · obtain ⟨le,du,ls⟩:=ih k H L
      exact ⟨le.trans (Nat.le_succ _),du,ls⟩

theorem gain_one_epoch (x : Fin n→Vec d) (η : ℝ) (s : List (Fin n)) (hs : s.Nodup)
    (c : Coeff d n) (i : Fin n) :
    let A:=fun j=>rowA η (x j)
    (s.foldl (coeffStep x η) c).gain i= (chron A s).mulVec (c.gain i)+
      (if i∈s then η • ((chron A (afterRow i s)).mulVec (x i)) else 0) := by
  let A:=fun j=>rowA η (x j)
  induction s generalizing c with
  | nil=>simp [chron]
  | cons j s ih=>
    obtain ⟨absent,nd⟩:=List.nodup_cons.mp hs
    rw [List.foldl_cons,ih nd]
    change (chron A s).mulVec ((A j).mulVec (c.gain i)+(if i=j then η • x j else 0))+_=_
    by_cases h : j=i
    · subst j
      simp [A,absent,afterRow,mulVec_add,mulVec_smul,chron,mulVec_mulVec]
    · simp [A,afterRow,h,Ne.symm h,chron,mulVec_mulVec]

theorem gain_all_epochs (x : Fin n→Vec d) (η : ℝ) (s : List (List (Fin n)))
    (hs : ∀ t∈s,t.Nodup) (allRows : ∀ t∈s,∀ i : Fin n,i∈t) (c : Coeff d n) (i : Fin n) :
    let A:=fun j=>rowA η (x j)
    (s.flatten.foldl (coeffStep x η) c).gain i= (chron A s.flatten).mulVec (c.gain i)+
      η • ∑ j : Fin s.length,(chron A (suffixSchedule s i j).flatten).mulVec (x i) := by
  let A:=fun j=>rowA η (x j)
  induction s generalizing c with
  | nil=>simp [chron]
  | cons h t ih=>
    have H (v) (hv:v∈t):v.Nodup:=hs v (List.mem_cons_of_mem _ hv)
    have L (v) (hv:v∈t):∀ i : Fin n,i∈v:=allRows v (List.mem_cons_of_mem _ hv)
    simp only [List.flatten_cons,List.foldl_append]
    have split (f : Fin (h::t).length→Vec d) : (∑ j,f j)=f 0+∑ j : Fin t.length,f j.succ := Fin.sum_univ_succ f
    rw [ih H L,gain_one_epoch x η h (hs h (by simp)) c i,if_pos (allRows h (by simp) i),split]
    simp only [suffixSchedule,Fin.cases_zero,Fin.cases_succ,List.flatten_cons,chron_append,mulVec_add,mulVec_smul,mulVec_mulVec,smul_add,add_assoc]
end
end Recurrent.MultiEpoch
