import Papers.MultiEpochSGD.Lean.MultiEpochInfluence
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators

def venergy {d : ℕ} (u : Vec d) := ∑ j,u j^2
def frob2 {d : ℕ} (A : Sq d) := ∑ j,venergy (fun i=>A i j)
def Contractive {d : ℕ} (A : Sq d) := ∀ u,venergy (A.mulVec u) ≤ venergy u
def rowH {d : ℕ} (x : Vec d) := Matrix.vecMulVec x x
def rowA {d : ℕ} (η : ℝ) (x : Vec d) : Sq d := 1-η • rowH x
theorem frob_pos {d : ℕ} (A : Sq d) : 0 ≤ frob2 A:=sum_nonneg fun _ _=>sum_nonneg fun _ _=>sq_nonneg _
theorem venergy_step {d : ℕ} (u x : Vec d) (c : ℝ) :
    venergy (u-c • x)=venergy u-2*c*(x ⬝ᵥ u)+c^2*venergy x := by
  unfold venergy dotProduct
  simp only [Pi.sub_apply,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,←Finset.sum_sub_distrib,←Finset.sum_add_distrib]
  apply sum_congr rfl;intro i _;ring
theorem row_contractive {d : ℕ} (x : Vec d) {η : ℝ} (h : 0 ≤ η) (stable : η*venergy x ≤ 2) :
    Contractive (rowA η x) := by
  intro u
  rw [rowA,sub_mulVec,one_mulVec,smul_mulVec,rowH,outer_action,smul_smul,venergy_step]
  have z:=mul_nonneg (mul_nonneg h (sq_nonneg (x ⬝ᵥ u))) (sub_nonneg.mpr stable)
  nlinarith only [z]
theorem row_symmetric {d : ℕ} (η : ℝ) (x : Vec d) : (rowA η x).transpose=rowA η x := by
  ext i j;simp [rowA,rowH,Matrix.vecMulVec,Matrix.one_apply,mul_comm (x i),eq_comm]
theorem one_contractive (d : ℕ) : Contractive (1:Sq d) := fun u=>by rw [one_mulVec]
theorem mul_contractive {d : ℕ} {A B : Sq d} (a : Contractive A) (b : Contractive B) :
    Contractive (A*B) := fun u=>by rw [←mulVec_mulVec];exact (a _).trans (b u)
theorem frob_transpose {d : ℕ} (A : Sq d) : frob2 A.transpose=frob2 A:=by
  dsimp [frob2,venergy];rw [Finset.sum_comm]
theorem frob_contract_left {d : ℕ} {A : Sq d} (h : Contractive A) (B : Sq d) :
    frob2 (A*B) ≤ frob2 B := by
  apply sum_le_sum;intro j _;exact h (fun i=>B i j)
theorem frob_contract_right {d : ℕ} {B : Sq d} (h : Contractive B.transpose) (A : Sq d) :
    frob2 (A*B) ≤ frob2 A := by
  rw [←frob_transpose (A*B),transpose_mul,←frob_transpose A];exact frob_contract_left h _
theorem frob_rank_one {d : ℕ} (x : Vec d) : frob2 (rowH x)=(venergy x)^2 := by
  dsimp [frob2,venergy,rowH,Matrix.vecMulVec];simp only [mul_pow,sq (∑ i,x i^2),Finset.sum_mul,Finset.mul_sum]
theorem frob_smul {d : ℕ} (c : ℝ) (A : Sq d) : frob2 (c • A)=c^2*frob2 A := by
  dsimp [frob2,venergy];simp [mul_pow,Finset.mul_sum]

/-- Jensen on a finite probability space, proved by centering the square. -/
theorem weighted_square {I : Type*} [Fintype I] (p y : I→ℝ) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1) :
    (∑ i,p i*y i)^2 ≤ ∑ i,p i*(y i)^2 := by
  let m:=∑ i,p i*y i
  have E:(∑ i,p i*(y i-m)^2)=(∑ i,p i*(y i)^2)-m^2:=by
    have e (i):p i*(y i-m)^2=p i*(y i)^2-2*m*(p i*y i)+m^2*p i:=by ring
    simp_rw [e];rw [sum_add_distrib,sum_sub_distrib,←mul_sum,←mul_sum,tot]
    change _-2*m*m+m^2*1=_;ring
  have H:=sum_nonneg (s:=univ) (fun i _=>mul_nonneg (hp i) (sq_nonneg (y i-m)))
  rw [E] at H;dsimp [m] at H;linarith
def matrixMean {I : Type*} [Fintype I] {d : ℕ} (p : I→ℝ) (A : I→Sq d) : Sq d :=
  fun i j=>∑ k,p k*A k i j
theorem matrixMean_vec {I : Type*} [Fintype I] {d : ℕ} (p : I→ℝ) (A : I→Sq d) (u : Vec d) (j : Fin d) :
    (matrixMean p A *ᵥ u) j=∑ i,p i*(A i *ᵥ u) j := by
  simp only [Matrix.mulVec,dotProduct,matrixMean,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm];apply sum_congr rfl;intro i _;apply sum_congr rfl;intro k _;ring
theorem mean_contractive {I : Type*} [Fintype I] {d : ℕ} (p : I→ℝ) (A : I→Sq d)
    (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1) (con : ∀ i,Contractive (A i)) :
    Contractive (matrixMean p A) := by
  intro u
  unfold venergy
  simp_rw [matrixMean_vec]
  have H:=sum_le_sum (s:=univ) (fun j _=> weighted_square p (fun i=>(A i *ᵥ u) j) hp tot)
  rw [Finset.sum_comm] at H
  refine H.trans ?_
  simp_rw [←mul_sum]
  have G:=sum_le_sum (s:=univ) (fun i _=>mul_le_mul_of_nonneg_left (con i u) (hp i))
  rw [←sum_mul,tot,one_mul] at G;exact G
end
end Recurrent.MultiEpoch
