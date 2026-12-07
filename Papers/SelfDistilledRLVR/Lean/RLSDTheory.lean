import Papers.SelfDistilledRLVR.Lean.RLSD
namespace Recurrent.RLSD
noncomputable section
open scoped BigOperators
def bary {r v} (w : Vec r) (P : Mat r v) : Vec v := fun j => ∑ i, w i*P i j
def KL {v} (p q : Vec v) := ∑ j, p j*(Real.log (p j)-Real.log (q j))
def expectedKL {r v} (w : Vec r) (P : Mat r v) (q : Vec v) := ∑ i, w i*KL (P i) q
theorem finite_fubini {r v} (w : Vec r) (P : Mat r v) (f : Vec v) :
 (∑ i, w i*(∑ j, P i j*f j))=∑ j, bary w P j*f j := by
 simp only [Finset.mul_sum,bary,Finset.sum_mul]
 rw [Finset.sum_comm]
 simp only [mul_assoc]
/-- E[KL(P_r||q)] = I(Y;R) + KL(E[P_r]||q) for each fixed prefix. -/
theorem conditional_KL {r v} (w : Vec r) (P : Mat r v) (q : Vec v) :
 expectedKL w P q=expectedKL w P (bary w P)+KL (bary w P) q := by
 let b := bary w P
 have cell (i : Fin r) : KL (P i) q=KL (P i) b+(∑ j,P i j*(Real.log (b j)-Real.log (q j))) := by
  unfold KL; rw [←Finset.sum_add_distrib]; apply Finset.sum_congr rfl; intro _ _; ring
 unfold expectedKL
 simp only [cell,mul_add,Finset.sum_add_distrib,finite_fubini]
 rfl
theorem KL_nonnegative {v} (p q : Vec v) (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i)
 (sp : ∑ i,p i=1) (sq : ∑ i,q i=1) : 0≤KL p q := by
 have cell (i : Fin v) : p i-q i≤p i*(Real.log (p i)-Real.log (q i)) := by
  have h := Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))
  rw [Real.log_div (hq i).ne' (hp i).ne'] at h
  have h' := mul_le_mul_of_nonneg_left h (hp i).le
  rw [mul_sub (p i) (q i / p i) 1,mul_one,mul_comm (p i) (q i / p i),div_mul_cancel₀ _ (hp i).ne'] at h'
  nlinarith
 have h := Finset.sum_le_sum (s:=Finset.univ) (fun i _ => cell i)
 rwa [Finset.sum_sub_distrib,sp,sq,sub_self] at h
theorem posterior_optimal {r v} (w : Vec r) (P : Mat r v) (q : Vec v)
 (hb : ∀ i, 0<bary w P i) (hq : ∀ i, 0<q i)
 (sb : ∑ i,bary w P i=1) (sq : ∑ i,q i=1) :
 expectedKL w P (bary w P) ≤ expectedKL w P q := by
 rw [conditional_KL w P q]; linarith [KL_nonnegative _ _ hb hq sb sq]
def scoreGrad {v p} (prob : Vec v) (score : Mat v p) : Vec p := fun i => -(∑ j, prob j*score j i)
theorem mean_deviation {r v} (w : Vec r) (P : Mat r v) (j : Fin v) (sw : ∑ i,w i=1) :
 ∑ i, w i*(P i j-bary w P j)=0 := by
 simp [mul_sub,Finset.sum_sub_distrib,←Finset.sum_mul,sw,bary]
theorem total_drift (fixedOld fixedNew currentNew : ℝ) :
 currentNew-fixedOld=(fixedNew-fixedOld)+(currentNew-fixedNew) := by ring
theorem telescope (p : ℕ → ℝ) (hp : ∀ t,p t≠0) (t : ℕ) :
 (∏ i ∈ Finset.range t,p (i+1)/p i)=p t/p 0 := by
 induction t with
 | zero => simp [hp]
 | succ t ih => rw [Finset.prod_range_succ,ih]; field_simp [hp]
theorem covariance_expand {v} (d f : Vec v) : (dot d f)^2=∑ i, ∑ j, (d i*d j)*(f i*f j) := by
 simp only [dot,pow_two,Finset.sum_mul,Finset.mul_sum]
 apply Finset.sum_congr rfl; intro _ _; apply Finset.sum_congr rfl; intro _ _; ring
end
end Recurrent.RLSD
