import Papers.DeepCrossAttention.Lean.DCAGatedClasses
namespace Recurrent.DCA
noncomputable section
open scoped BigOperators

private theorem sum_range {d} (S : Submodule ℝ (Vec d)) (xs : List (Sq d))
    (h : ∀ A∈xs,A.mulVecLin.range ≤ S) : xs.sum.mulVecLin.range ≤ S := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rintro y ⟨z,rfl⟩
    rw [List.sum_cons, Matrix.mulVecLin_add, LinearMap.add_apply]
    exact S.add_mem (h a (by simp) (LinearMap.mem_range_self _ z))
      (ih (fun A hA => h A (List.mem_cons_of_mem _ hA)) (LinearMap.mem_range_self _ z))

private theorem group_range {d} (S : Submodule ℝ (Vec d)) (rs : List ℕ) (xs : List (Sq d))
    (h : ∀A∈xs,A.rank ≤ 1 ∧ A.mulVecLin.range ≤ S) (hl : xs.length ≤ rs.sum) :
    ∃ ys : List (Sq d), List.Forall₂ (fun r (A : Sq d) => A.rank ≤ r) rs ys ∧
      ys.sum=xs.sum ∧ ∀A∈ys,A.mulVecLin.range ≤ S := by
  induction rs generalizing xs with
  | nil =>
    have : xs=[] := List.length_eq_zero_iff.mp (by simpa using hl)
    subst xs; exact ⟨[],.nil,rfl,by simp⟩
  | cons r rs ih =>
    have hd : (xs.drop r).length ≤ rs.sum := by
      simp only [List.length_drop, List.sum_cons] at *; omega
    obtain ⟨ys,hy,hs,hr⟩ := ih (xs.drop r) (fun A hA => h _ (List.mem_of_mem_drop hA)) hd
    let A := (xs.take r).sum
    have ha : A.rank ≤ r := (sum_rank_one _ (fun x hx => (h x (List.mem_of_mem_take hx)).1)).trans
      (by simp [List.length_take])
    refine ⟨A::ys,.cons ha hy,?_,?_⟩
    · rw [List.sum_cons,hs,← List.take_append_drop r xs, List.sum_append]
      simp [A]
    · intro M hm
      rcases List.mem_cons.mp hm with rfl|hm
      · exact sum_range S _ fun x hx => (h x (List.mem_of_mem_take hx)).2
      · exact hr _ hm

/-- Each hidden layer's first (embedding) source is exposed unchanged by GRN-v3. -/
theorem embedding_read {d t} (x : Vec d) (old : History t d) :
    grn3 (Fin.cons (fun _ => 1) (fun _ _ => 0)) (Fin.cons x old) (fun _ => 0) = x := by
  funext i; simp [grn3,dot,Fin.sum_univ_succ]

private theorem eval_sum {d} (xs : List (Sq d)) (x : Vec d) (i : Fin d) :
    (∑ j : Fin xs.length, (xs.get j).mulVecLin x i) = xs.sum.mulVecLin x i := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    simp [Fin.sum_univ_succ, Matrix.mulVecLin_add]
    simpa using ih

/-- A sufficient reachable subset with the literal shared query. All low-rank
maps can read the original input by embedding_read. Their ranges are inside
the range of M and are therefore killed by the final query. -/
theorem reachable_witness {d} (M : Sq d) (D w : Vec d) (rs : List ℕ)
    (hr : M.rank ≤ rs.sum) (hw : ∀z∈M.mulVecLin.range, dot w z=0) :
    ∃ ys : List (Sq d), List.Forall₂ (fun r (A : Sq d) => A.rank ≤ r) rs ys ∧
    ∀ x, grn3 (Fin.cons D (fun _ _ => 1))
      (Fin.cons x (fun i : Fin ys.length => (ys.get i).mulVecLin x)) w =
      reluWitness (Matrix.diagonal D) M w x := by
  obtain ⟨xs,hl,hs,h⟩ := rangeRankOneList M
  obtain ⟨ys,hy,he,hm⟩ := group_range M.mulVecLin.range rs xs h (hl.le.trans hr)
  refine ⟨ys,hy,?_⟩
  intro x
  have hh (i : Fin ys.length) : dot w ((ys.get i).mulVecLin x)=0 :=
    hw _ (hm _ (List.get_mem ..) (LinearMap.mem_range_self _ x))
  funext k
  have hm' : mv (Matrix.diagonal D + M) x k = D k*x k + M.mulVecLin x k := by
    change ((Matrix.diagonal D+M).mulVecLin x) k = _
    rw [Matrix.mulVecLin_add]
    change (∑ i, Matrix.diagonal D k i*x i) + _ = _
    simp [Matrix.diagonal_apply]
  simp only [grn3,Fin.sum_univ_succ,Fin.cons_zero,Fin.cons_succ,hh,max_self,add_zero,one_mul,
    reluWitness,hm',eval_sum,he,hs]
  ring
end
end Recurrent.DCA
