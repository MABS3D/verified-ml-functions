import Papers.MultiEpochSGD.Lean.MultiEpochChronology
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators
variable {α : Type*} [DecidableEq α]

theorem after_get_length (s : List α) (nd : s.Nodup) (j : Fin s.length) :
    (afterRow (s.get j) s).length=s.length-1-j.val := by
  induction s with
  | nil=>exact Fin.elim0 j
  | cons h t ih=>
    obtain ⟨absent,nt⟩:=List.nodup_cons.mp nd
    refine Fin.cases ?_ (fun l=>?_) j
    · simp [afterRow]
    · have ne:h≠t.get l:=by intro he;exact absent (he ▸ List.get_mem t l)
      change (afterRow (t.get l) (h::t)).length=(t.length+1)-1-(l.val+1)
      rw [afterRow,if_neg ne,ih nt];omega

omit [DecidableEq α] in
theorem equal_flat_length (s : List (List α)) (n : ℕ) (len : ∀ t∈s,t.length=n) :
    s.flatten.length=s.length*n := by
  induction s with
  | nil=>simp
  | cons h t ih=>rw [List.flatten_cons,List.length_append,len h (by simp),ih (fun z hz=>len z (List.mem_cons_of_mem _ hz)),List.length_cons,Nat.succ_mul,Nat.add_comm]

/-- The factor on the row in the very first epoch has the product for every later epoch on its left. -/
def suffixWeights (q : ℝ) (s : List (List α)) (i : α) := ∑ j : Fin s.length,q^(suffixSchedule s i j).flatten.length
theorem weights_cons (q : ℝ) (h : List α) (t : List (List α)) (i : α) (n : ℕ) (lt : ∀ z∈t,z.length=n) :
    suffixWeights q (h::t) i=(q^n)^t.length*q^(afterRow i h).length+suffixWeights q t i := by
  unfold suffixWeights
  change (∑ j : Fin (t.length+1),q^(suffixSchedule (h::t) i j).flatten.length)=_
  rw [Fin.sum_univ_succ];simp only [suffixSchedule,Fin.cases_zero,Fin.cases_succ,List.flatten_cons,List.length_append]
  rw [equal_flat_length t n lt,pow_add,←pow_mul,Nat.mul_comm t.length n,mul_comm]

abbrev Shuffle (n : ℕ) := Equiv.Perm (Fin n)
def permSteps {n : ℕ} (p : Shuffle n) := List.ofFn (fun j=>p j)
def scheduleOf {n k : ℕ} (p : Fin k→Shuffle n) := List.ofFn (fun j=>permSteps (p j))
def posAge {n : ℕ} (p : Shuffle n) (i : Fin n) := (p.symm i).rev.val

theorem permSteps_nodup {n : ℕ} (p : Shuffle n) : (permSteps p).Nodup := by
  rw [permSteps,List.nodup_ofFn];exact p.injective

theorem permSteps_mem {n : ℕ} (p : Shuffle n) (i : Fin n) : i∈permSteps p := by
  simp [permSteps,p.surjective i]

theorem permSteps_age {n : ℕ} (p : Shuffle n) (i : Fin n) : (afterRow i (permSteps p)).length=posAge p i := by
  let j:Fin (permSteps p).length:=⟨(p.symm i).val,by simpa only [permSteps,List.length_ofFn] using (p.symm i).isLt⟩
  have E:(permSteps p).get j=i:=by simp [permSteps,j]
  rw [←E,after_get_length _ (permSteps_nodup p),E];simp [posAge,permSteps,j,Fin.rev];omega

theorem schedule_nodup {n k : ℕ} (p : Fin k→Shuffle n) : ∀ t∈scheduleOf p,t.Nodup := by
  intro t ht;rcases List.mem_ofFn.mp ht with ⟨j,rfl⟩;exact permSteps_nodup _
theorem schedule_all {n k : ℕ} (p : Fin k→Shuffle n) : ∀ t∈scheduleOf p,∀ i : Fin n,i∈t := by
  intro t ht;rcases List.mem_ofFn.mp ht with ⟨j,rfl⟩;exact permSteps_mem _
theorem schedule_len {n k : ℕ} (p : Fin k→Shuffle n) : ∀ t∈scheduleOf p,t.length=n := by
  intro t ht;rcases List.mem_ofFn.mp ht with ⟨j,rfl⟩;simp [permSteps]

theorem weights_new_shuffle {n k : ℕ} (p : Shuffle n) (t : Fin k→Shuffle n) (q : ℝ) (i : Fin n) :
    suffixWeights q (scheduleOf (Fin.cons p t)) i=(q^n)^k*q^(posAge p i)+suffixWeights q (scheduleOf t) i := by
  have S:scheduleOf (Fin.cons p t)=permSteps p::scheduleOf t:=by
    simp only [scheduleOf,List.ofFn_succ,Fin.cons_zero,Fin.cons_succ]
  rw [S,weights_cons q _ _ i n (schedule_len _),permSteps_age]
  simp [scheduleOf]
end
end Recurrent.MultiEpoch
