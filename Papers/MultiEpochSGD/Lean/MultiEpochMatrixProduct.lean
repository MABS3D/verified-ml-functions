import Papers.MultiEpochSGD.Lean.MultiEpochWord
import Papers.MultiEpochSGD.Lean.MultiEpochMatrixMoments
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators
variable {I : Type*} [Fintype I] {d : ℕ}

theorem mean_mul_fixed (p : I→ℝ) (A : I→Sq d) (R : Sq d) :
    matrixMean p (fun k=>A k*R)=matrixMean p A*R := by
  ext i j;simp only [matrixMean,Matrix.mul_apply,Finset.mul_sum,Finset.sum_mul]
  rw [sum_comm];apply sum_congr rfl;intro l _;apply sum_congr rfl;intro k _;ring

/-- Each row in an epoch is used once. Independent rows imply the exact mean
product, including when products for a realized design do not commute. -/
theorem epoch_mean (p : I→ℝ) (A : I→Sq d) (n : ℕ) :
    matrixMean (wordMass p (n:=n)) (epochProd A n)=(matrixMean p A)^n := by
  let R:=matrixMean p A
  induction n with
  | zero=>ext i j;simp [matrixMean,wordMass,epochProd]
  | succ n ih=>
    ext i j
    change wordAvg p (n+1) (fun x=>epochProd A (n+1) x i j)=_
    rw [word_cons,pow_succ]
    have idf (t : Fin n→I) : (∑ k,p k*epochProd A (n+1) (Fin.cons k t) i j)=
        (epochProd A n t*R) i j := by
      change matrixMean p (fun k=>epochProd A (n+1) (Fin.cons k t)) i j=_
      simp only [epochProd,Fin.cons_zero,Fin.cons_succ];exact congrFun (congrFun (mean_times p _ A) i) j
    simp_rw [idf]
    change matrixMean (wordMass p (n:=n)) (fun t=>epochProd A n t*R) i j=_
    rw [mean_mul_fixed,ih]

theorem epoch_squared_error (p : I→ℝ) (A : I→Sq d) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1)
    (con : ∀ i,Contractive (A i)) (conR : Contractive (matrixMean p A).transpose)
    (b : ℝ) (single : (∑ k,p k*frob2 (A k-matrixMean p A)) ≤ b) (n : ℕ) :
    wordAvg p n (fun x=>frob2 (epochProd A n x-(matrixMean p A)^n)) ≤ n*b := by
  let R:=matrixMean p A
  induction n with
  | zero=>simp [wordAvg,wordMass,epochProd,frob2,venergy]
  | succ n ih=>
    rw [word_cons,pow_succ]
    simp only [epochProd,Fin.cons_zero,Fin.cons_succ]
    let f:=fun x=>frob2 (epochProd A n x-R^n)
    let v:=∑ k,p k*frob2 (A k-R)
    have h (x : Fin n→I) := conditional_epoch_error p A hp tot (epochProd A n x) (R^n) (epoch_contractive A con n x) conR
    have H:=word_mono p hp h
    change _ ≤ wordAvg p n (fun x=>f x+v) at H
    rw [word_add p n f (fun _=>v),word_const p tot] at H
    change wordAvg p n f ≤ _ at ih
    refine H.trans ?_
    have V : v ≤ b := single
    push_cast;linarith only [ih,V]

/-- For any finite bounded feature law this proves the second moment in actual IID data.
A uniform permutation of that data has the same bound, even if the same rows are then
reused in another epoch. No assertion of independence between epochs enters here. -/
theorem bounded_epoch_bound (p : I→ℝ) (x : I→Vec d) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1)
    (η D : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2) (bound : ∀ i,venergy (x i) ≤ D^2)
    (n : ℕ) (perm : Equiv.Perm (Fin n)) :
    let A:=fun i=>rowA η (x i)
    let R:=matrixMean p A
    wordAvg p n (fun t=>frob2 (epochProd A n (t ∘ perm)-R^n)) ≤ n*η^2*D^4 := by
  let A:=fun i=>rowA η (x i)
  let R:=matrixMean p A
  have C (i) : Contractive (A i):=row_contractive _ he ((mul_le_mul_of_nonneg_left (bound i) he).trans stable)
  have sym:R.transpose=R:=by
    ext j k
    change (∑ i,p i*A i k j)=∑ i,p i*A i j k
    apply sum_congr rfl;intro i _
    exact congrArg (p i*·) (congrFun (congrFun (row_symmetric η (x i)) j) k)
  have conR : Contractive R.transpose:=sym ▸ mean_contractive p A hp tot C
  have H:=epoch_squared_error p A hp tot C conR _ (row_centered_energy p x hp tot η D bound) n
  change wordAvg p n (fun t=>frob2 (epochProd A n (t ∘ perm)-R^n)) ≤ _
  rw [word_perm p n perm (fun t=>frob2 (epochProd A n t-R^n))]
  simpa only [mul_assoc] using H
end
end Recurrent.MultiEpoch
