import Papers.MultiEpochSGD.Lean.MultiEpochChronology
namespace Recurrent.MultiEpoch
noncomputable section
variable {I : Type*}

theorem fresh_partition (L : ℕ) (lp : 0<L) (s : List I) (nd : s.Nodup) :
    ∃ b : List (List I),b.flatten=s ∧ (∀ t∈b,t.Nodup ∧ t.length ≤ L ∧ 0<t.length) ∧
      b.length*L ≤ s.length+L := by
  by_cases short:s.length ≤ L
  · by_cases emp:s=[]
    · subst s;exact ⟨[],by simp⟩
    · exact ⟨[s],by simp,by simpa using And.intro nd (And.intro short (List.length_pos_iff.mpr emp)),by simp⟩
  · have less:(s.drop L).length<s.length:=by rw [List.length_drop];omega
    obtain ⟨b,eq,valid,size⟩:=fresh_partition L lp (s.drop L) nd.drop
    refine ⟨s.take L::b,?_,?_,?_⟩
    · simp [eq]
    · intro t ht;rcases List.mem_cons.mp ht with h|h
      · subst t;rw [List.length_take,min_eq_left (by omega : L ≤ s.length)];exact ⟨nd.take,le_rfl,lp⟩
      · exact valid _ h
    · rw [List.length_cons,Nat.succ_mul];rw [List.length_drop] at size;omega
termination_by s.length

theorem schedule_partition (L : ℕ) (lp : 0<L) (s : List (List I)) (nd : ∀ t∈s,t.Nodup) :
    ∃ b : List (List I),b.flatten=s.flatten ∧ (∀ t∈b,t.Nodup ∧ t.length ≤ L ∧ 0<t.length) ∧
      b.length*L ≤ s.flatten.length+s.length*L := by
  induction s with
  | nil=>exact ⟨[],by simp⟩
  | cons h t ih=>
    obtain ⟨f,fe,fv,fl⟩:=fresh_partition L lp h (nd _ (by simp))
    obtain ⟨b,be,bv,bl⟩:=ih (fun u hu=>nd u (List.mem_cons_of_mem _ hu))
    refine ⟨f++b,by simp [fe,be],?_,?_⟩
    · intro u hu;rcases List.mem_append.mp hu with H|H
      · exact fv u H
      · exact bv u H
    · simp only [List.length_append,List.flatten_cons,List.length_cons,Nat.add_mul,Nat.succ_mul];omega
end
end Recurrent.MultiEpoch
