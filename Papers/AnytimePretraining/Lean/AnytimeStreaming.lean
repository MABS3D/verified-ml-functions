import Papers.AnytimePretraining.Lean.AnytimeWindowRisk
namespace Recurrent.Anytime
noncomputable section
open Real Finset
open scoped BigOperators

def before (W : Finset ℕ) (t : ℕ) := W.filter (·<t)
def streaming (a m : ℕ→ℝ) (W : Finset ℕ) : ℕ→ℝ×ℝ
  | 0 => (0,0)
  | t+1 =>
    let p:=streaming a m W t
    if t∈W then ((p.1+m t)*a t,p.2+2*p.1+m t) else (p.1*a t,p.2)

theorem cross_next (a m : ℕ→ℝ) {j t : ℕ} (h : j ≤ t) :
    cross a m j (t+1)=cross a m j t*a t := by
  simp only [cross,min_eq_left h,max_eq_right h,min_eq_left (show j ≤ t+1 by omega),max_eq_right (show j ≤ t+1 by omega)]
  rw [impulse_step,if_neg (by omega : j≠t+1),add_zero];ring
theorem cross_comm (a m : ℕ→ℝ) (i j : ℕ) : cross a m i j=cross a m j i := by
  unfold cross;rw [min_comm,max_comm]
theorem cross_self (a m : ℕ→ℝ) (t : ℕ) : cross a m t t=m t := by simp [cross,impulse_self]

/-- At time t, c sums the cross moments with time t and b sums all completed pairs.
The proof also covers noncontiguous, empty, and singleton sets of iterate indices. -/
theorem streaming_exact (a m : ℕ→ℝ) (W : Finset ℕ) (t : ℕ) :
    (streaming a m W t).1=∑ i∈before W t,cross a m i t ∧
    (streaming a m W t).2=∑ i∈before W t,∑ j∈before W t,cross a m i j := by
  induction t with
  | zero=>simp [streaming,before]
  | succ t ih=>
    let D:=before W t
    have old {i} (h : i∈D) : i<t:=(mem_filter.mp h).2
    have no:t∉D:=fun h=>(lt_irrefl t) (old h)
    have G:(∑ i∈D,cross a m i (t+1))=(∑ i∈D,cross a m i t)*a t := by
      rw [sum_mul];exact sum_congr rfl fun i hi=>cross_next a m (old hi).le
    by_cases h:t∈W
    · have eq:before W (t+1)=insert t D:=by
        ext i;simp only [before,D,mem_filter,mem_insert];constructor
        · intro ⟨hw,hh⟩;by_cases he:i=t
          · exact Or.inl he
          · exact Or.inr ⟨hw,by omega⟩
        · rintro (rfl|⟨hw,hh⟩)
          · exact ⟨h,by omega⟩
          · exact ⟨hw,by omega⟩
      have sym:(∑ j∈D,cross a m t j)=∑ j∈D,cross a m j t:=sum_congr rfl fun j _=>cross_comm ..
      simp only [streaming,if_pos h,eq,Finset.sum_insert no,Finset.sum_add_distrib,ih.1,ih.2,cross_self,G,sym]
      dsimp only [D] at *;rw [cross_next a m le_rfl,cross_self];constructor <;> ring
    · have eq:before W (t+1)=D:=by
        ext i;simp only [before,D,mem_filter];constructor
        · intro ⟨hw,hh⟩
          exact ⟨hw,lt_of_le_of_ne (by omega) (fun he=>h (he ▸ hw))⟩
        · exact fun ⟨hw,hh⟩=>⟨hw,by omega⟩
      simp only [streaming,if_neg h,eq,G,ih.1,ih.2,D,and_self]
theorem streaming_risk (a m : ℕ→ℝ) (l : ℝ) (s n : ℕ) :
    crossRisk a m l s n=l/(2*(n:ℝ)^2)*(streaming a m (Ico s (s+n)) (s+n)).2 := by
  rw [(streaming_exact a m (Ico s (s+n)) (s+n)).2]
  have E:before (Ico s (s+n)) (s+n)=Ico s (s+n):=by ext i;simp [before]
  rw [E];rfl
end
end Recurrent.Anytime
