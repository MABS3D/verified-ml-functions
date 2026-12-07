import Papers.AnytimePretraining.Lean.AnytimeInfinite
import Mathlib.Algebra.BigOperators.Intervals
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators
open Finset Real
/-- Unit impulse introduced at time b, propagated to t. -/
def impulse (a : ℕ → ℝ) (b t : ℕ) : ℝ := if b ≤ t then ∏ k∈Ico b t,a k else 0
theorem impulse_self (a : ℕ → ℝ) (b : ℕ) : impulse a b b=1 := by simp [impulse]
theorem impulse_late (a : ℕ → ℝ) {b t : ℕ} (h : t<b) : impulse a b t=0 := by simp [impulse,h.not_ge]
theorem impulse_step (a : ℕ → ℝ) (b t : ℕ) :
    impulse a b (t+1)=impulse a b t*a t + if b=t+1 then 1 else 0 := by
  by_cases h : b ≤ t
  · simp [impulse,h,Nat.le_succ_of_le h,show b≠t+1 by omega,Finset.prod_Ico_succ_top]
  · rcases (show b=t+1 ∨ t+1<b by omega) with rfl|hb
    · simp [impulse]
    · simp [impulse_late _ hb,impulse_late _ (show t<b by omega),hb.ne']
theorem impulse_bounds (a : ℕ→ℝ) (ha : ∀ k,0 ≤ a k ∧ a k ≤ 1) (b t : ℕ) :
    0 ≤ impulse a b t ∧ impulse a b t ≤ 1 := by
  unfold impulse;split
  · exact ⟨prod_nonneg fun k _=>(ha k).1,prod_le_one (fun k _=>(ha k).1) (fun k _=>(ha k).2)⟩
  · norm_num
theorem impulse_chain (a : ℕ→ℝ) {b i j : ℕ} (hbi : b ≤ i) (hij : i ≤ j) :
    impulse a b i * impulse a i j = impulse a b j := by
  simpa only [impulse,if_pos hbi,if_pos hij,if_pos (hbi.trans hij)] using prod_Ico_consecutive a hbi hij
theorem impulse_cross (a : ℕ→ℝ) (b : ℕ) {i j : ℕ} (hij : i ≤ j) :
    impulse a b i*impulse a b j=(impulse a b i)^2*impulse a i j := by
  by_cases hb : b ≤ i
  · rw [←impulse_chain a hb hij];ring
  · simp [impulse_late _ (by omega : i<b)]

def windowMass (a : ℕ→ℝ) (s N b : ℕ) := ∑ t∈Ico s (s+N),impulse a b t
theorem mass_bounds (a : ℕ→ℝ) (ha : ∀ k,0 ≤ a k ∧ a k ≤ 1) (s N b : ℕ) :
    0 ≤ windowMass a s N b ∧ windowMass a s N b ≤ N := by
  constructor
  · exact sum_nonneg fun i _=>(impulse_bounds a ha b i).1
  · simpa [windowMass] using sum_le_sum (s:=Ico s (s+N)) (fun k _=>(impulse_bounds a ha b k).2)

/-- The sum of responses is bounded by the inverse of the smallest contraction on the window.
The birth may precede the window, be inside the window, or lie after its end. -/
theorem mass_geometric (a : ℕ→ℝ) (ha : ∀ k,0 ≤ a k ∧ a k ≤ 1) (s N b : ℕ)
    (u : ℝ) (h : ∀ t∈Ico s (s+N),u ≤ 1-a t) : u*windowMass a s N b  ≤  1 := by
  let q:=impulse a b
  have one (t) (ht : t∈Ico s (s+N)) :
      u*q t  ≤  (q t-q (t+1))+(if b=t+1 then 1 else 0) := by
    have H:=mul_le_mul_of_nonneg_right (h t ht) (impulse_bounds a ha b t).1
    dsimp [q];rw [impulse_step];linarith
  have H := sum_le_sum (s:=Ico s (s+N)) one
  have tel : (∑ x∈Ico s (s+N),(q x-q (x+1)))=q s-q (s+N) := by
    have H' := Finset.sum_Ico_sub (fun k=> -q k) (show s ≤ s+N by omega)
    simpa only [neg_sub_neg] using H'
  rw [←mul_sum,sum_add_distrib,tel] at H
  have end0 := (impulse_bounds a ha b (s+N)).1
  change u*(∑ t∈Ico s (s+N),q t) ≤ 1
  by_cases hb : b ≤ s
  · have zz : (∑ t∈Ico s (s+N), (if b=t+1 then (1:ℝ) else 0))=0 := by
      exact sum_eq_zero fun t ht=>if_neg (by have := (mem_Ico.mp ht).1;omega)
    rw [zz] at H;dsimp [q] at *;linarith [(impulse_bounds a ha b s).2]
  · have z : q s=0 := impulse_late _ (by omega)
    have ee : ∀ t∈Ico s (s+N), (if b=t+1 then (1:ℝ) else 0) = if t=b-1 then 1 else 0 := by
      intro t _;by_cases ht : b=t+1 <;> simp [ht,show ¬b=t+1 → t≠b-1 by omega]
    have w : (∑ t∈Ico s (s+N), (if t=b-1 then (1:ℝ) else 0)) ≤ 1 := by simp;split <;> norm_num
    rw [sum_congr rfl ee,z] at H;dsimp [q] at *;linarith

/-- Expected cross-products obtained from the tower property in the eigenbasis. -/
def cross (a m : ℕ→ℝ) (i j : ℕ) := m (min i j)*impulse a (min i j) (max i j)
def covMajor (a noise : ℕ→ℝ) (H i j : ℕ) :=
  ∑ b∈range (H+1),noise b*impulse a b i*impulse a b j
theorem covMajor_step (a noise : ℕ→ℝ) (H : ℕ) {t : ℕ} (ht : t<H) :
    covMajor a noise H (t+1) (t+1)=a t^2*covMajor a noise H t t+noise (t+1) := by
  have e (b) : noise b*impulse a b (t+1)*impulse a b (t+1)=
      a t^2*(noise b*impulse a b t*impulse a b t)+(if b=t+1 then noise b else 0) := by
    by_cases h : b=t+1
    · subst b;simp [impulse_self,impulse_late _ (Nat.lt_succ_self t)]
    · simp [impulse_step,h];ring
  simp only [covMajor,e,sum_add_distrib,←mul_sum]
  simp [show t+1<H+1 by omega]
theorem covMajor_cross (a noise : ℕ→ℝ) (H : ℕ) {i j : ℕ} (hij : i ≤ j) :
    covMajor a noise H i j=covMajor a noise H i i*impulse a i j := by
  unfold covMajor;rw [sum_mul]
  apply sum_congr rfl;intro b _
  calc
    _ = noise b*(impulse a b i*impulse a b j) := by ring
    _ = _ := by rw [impulse_cross a b hij];ring
theorem cross_bound (a m noise : ℕ→ℝ) (ha : ∀ t,0 ≤ a t ∧ a t ≤ 1) (H : ℕ)
    (h0 : m 0 ≤ noise 0) (hh : ∀ t<H,m (t+1) ≤ a t^2*m t+noise (t+1)) {i j : ℕ}
    (hi : i ≤ H) (hj : j ≤ H) : cross a m i j  ≤  covMajor a noise H i j := by
  have diag (t) (ht : t ≤ H) : m t ≤ covMajor a noise H t t := by
    induction t with
    | zero =>
      have ee (b) : noise b*impulse a b 0*impulse a b 0=if b=0 then noise b else 0 := by
        by_cases hb : b=0 <;> simp_all [impulse]
      simpa [covMajor,ee] using h0
    | succ t ih =>
      rw [covMajor_step a noise H (by omega)]
      exact (hh t (by omega)).trans (add_le_add (mul_le_mul_of_nonneg_left (ih (by omega)) (sq_nonneg _)) le_rfl)
  have f {t u : ℕ} (h : t ≤ u) (ht : t ≤ H) : m t*impulse a t u  ≤  covMajor a noise H t u := by
    rw [covMajor_cross a noise H h];exact mul_le_mul_of_nonneg_right (diag t ht) (impulse_bounds a ha t u).1
  rcases le_total i j with hij|hji
  · simpa [cross,min_eq_left hij,max_eq_right hij] using f hij hi
  · have he : covMajor a noise H j i=covMajor a noise H i j := by
      unfold covMajor;apply sum_congr rfl;intro b _;ring
    apply le_trans _ he.le;simpa [cross,min_eq_right hji,max_eq_left hji] using f hji hj

theorem window_gram (a noise : ℕ→ℝ) (H s N : ℕ) :
    (∑ i∈Ico s (s+N),∑ j∈Ico s (s+N),covMajor a noise H i j)=
    ∑ b∈range (H+1),noise b*(windowMass a s N b)^2 := by
  unfold covMajor windowMass
  conv_lhs => arg 2;intro i;rw [sum_comm]
  rw [sum_comm]
  apply sum_congr rfl;intro b _
  simp only [← mul_sum, mul_assoc, ← sum_mul]
  ring

end
end Recurrent.Anytime
