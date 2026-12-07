import Papers.MultiEpochSGD.Lean.MultiEpochMatrixContraction
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators
variable {I : Type*} [Fintype I] {d : ℕ}

theorem mean_times (p : I→ℝ) (S : Sq d) (A : I→Sq d) :
    matrixMean p (fun k=>S*A k)=S*matrixMean p A := by
  ext i j;simp only [matrixMean,Matrix.mul_apply,Finset.mul_sum]
  rw [sum_comm];apply sum_congr rfl;intro l _;apply sum_congr rfl;intro k _;ring

theorem mean_sub_mean (p : I→ℝ) (tot : ∑ i,p i=1) (A : I→Sq d) :
    matrixMean p (fun k=>A k-matrixMean p A)=0:=by
  ext i j;simp only [matrixMean,Matrix.sub_apply,Matrix.zero_apply,mul_sub,sum_sub_distrib,←sum_mul,tot,one_mul,sub_self]

theorem expected_frob (p : I→ℝ) (A : I→Sq d) :
    (∑ k,p k*frob2 (A k))=∑ j,∑ i,∑ k,p k*(A k i j)^2 := by
  simp only [frob2,venergy,Finset.mul_sum]
  rw [sum_comm];apply sum_congr rfl;intro j _;rw [sum_comm]

theorem square_add_centered (p y : I→ℝ) (tot : ∑ i,p i=1) (cen : ∑ i,p i*y i=0) (b : ℝ) :
    (∑ i,p i*(y i+b)^2)=(∑ i,p i*(y i)^2)+b^2 := by
  have eq (i):p i*(y i+b)^2=p i*(y i)^2+2*b*(p i*y i)+p i*b^2:=by ring
  simp_rw [eq,sum_add_distrib,←mul_sum,←sum_mul,tot,cen];ring

theorem frob_center_add (p : I→ℝ) (A : I→Sq d) (B : Sq d) (tot : ∑ i,p i=1) (H : matrixMean p A=0) :
    (∑ k,p k*frob2 (A k+B))=(∑ k,p k*frob2 (A k))+frob2 B := by
  have c (i j) : (∑ k,p k*A k i j)=0:=congrFun (congrFun H i) j
  rw [expected_frob,expected_frob]
  simp only [Matrix.add_apply,square_add_centered p _ tot (c _ _),Finset.sum_add_distrib]
  rfl

theorem matrix_centered_energy (p : I→ℝ) (A : I→Sq d) (tot : ∑ i,p i=1) :
    (∑ k,p k*frob2 (A k-matrixMean p A))=(∑ k,p k*frob2 (A k))-frob2 (matrixMean p A) := by
  have H:=frob_center_add p (fun k=>A k-matrixMean p A) (matrixMean p A) tot (mean_sub_mean p tot A)
  simp only [sub_add_cancel] at H;linarith

theorem mean_row_matrix (p : I→ℝ) (x : I→Vec d) (tot : ∑ i,p i=1) (η : ℝ) :
    matrixMean p (fun i=>rowA η (x i))=1-η • matrixMean p (fun i=>rowH (x i)) := by
  ext j k;simp only [matrixMean,rowA,Matrix.sub_apply,Matrix.smul_apply,smul_eq_mul,mul_sub,Finset.sum_sub_distrib,←Finset.sum_mul,tot,one_mul]
  congr 1;rw [mul_sum];apply sum_congr rfl;intro i _;ring

/-- Dimension-free bound on a single bounded rank-one data matrix, in squared Frobenius norm. -/
theorem row_centered_energy (p : I→ℝ) (x : I→Vec d) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1)
    (η D : ℝ) (bound : ∀ i,venergy (x i) ≤ D^2) :
    let A:=fun i=>rowA η (x i)
    (∑ k,p k*frob2 (A k-matrixMean p A)) ≤ η^2*D^4 := by
  let B:=fun i=>rowH (x i)
  let A:=fun i=>rowA η (x i)
  have eq (i) : A i-matrixMean p A=(-η) • (B i-matrixMean p B) := by
    change rowA η (x i)-matrixMean p (fun i=>rowA η (x i))=_
    rw [mean_row_matrix p x tot];ext j k;simp [rowA,B];ring
  change (∑ k,p k*frob2 (A k-matrixMean p A)) ≤ _
  simp_rw [eq,frob_smul,neg_sq,mul_left_comm (p _) (η^2)];rw [←mul_sum,matrix_centered_energy p B tot]
  have C:=sum_le_sum (s:=univ) (fun i _=>mul_le_mul_of_nonneg_left (sq_le_sq' (show -(D^2) ≤ venergy (x i) by
    exact (neg_nonpos.mpr (sq_nonneg _)).trans (sum_nonneg fun j _=>sq_nonneg _)) (bound i)) (hp i))
  rw [←sum_mul,tot,one_mul] at C
  have E: (∑ i,p i*frob2 (B i))=∑ i,p i*(venergy (x i))^2:=by simp [B,frob_rank_one]
  rw [E];apply mul_le_mul_of_nonneg_left _ (sq_nonneg η)
  nlinarith only [C,frob_pos (matrixMean p B)]

theorem conditional_epoch_error (p : I→ℝ) (A : I→Sq d) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1)
    (Q M : Sq d) (hQ : Contractive Q) (hR : Contractive (matrixMean p A).transpose) :
    let R:=matrixMean p A
    (∑ k,p k*frob2 (Q*A k-M*R)) ≤ frob2 (Q-M)+∑ k,p k*frob2 (A k-R) := by
  let R:=matrixMean p A
  let U:=fun k=>Q*(A k-R)
  let V:=(Q-M)*R
  have eq (k):Q*A k-M*R=U k+V:=by dsimp only [U,V];noncomm_ring
  have center : matrixMean p U=0:=by dsimp only [U,R];rw [mean_times,mean_sub_mean p tot,mul_zero]
  change (∑ k,p k*frob2 (Q*A k-M*R)) ≤ frob2 (Q-M)+∑ k,p k*frob2 (A k-R)
  simp_rw [eq]
  rw [frob_center_add p U V tot center]
  have C:=sum_le_sum (s:=univ) (fun k _=>mul_le_mul_of_nonneg_left (frob_contract_left hQ (A k-R)) (hp k))
  have D:=frob_contract_right hR (Q-M)
  dsimp only [U,V];linarith only [C,D]
end
end Recurrent.MultiEpoch
