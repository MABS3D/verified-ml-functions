import Papers.MultiEpochSGD.Lean.MultiEpochGram
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem int_mat_add (P : Measure Ω) [IsFiniteMeasure P] {A B : Ω→Sq d} (a : BMat A) (b : BMat B) :
    intMat P (fun z=>A z+B z)=intMat P A+intMat P B := by ext i j;exact integral_add ((a i j).int P) ((b i j).int P)
theorem int_mat_sub (P : Measure Ω) [IsFiniteMeasure P] {A B : Ω→Sq d} (a : BMat A) (b : BMat B) :
    intMat P (fun z=>A z-B z)=intMat P A-intMat P B := by ext i j;exact integral_sub ((a i j).int P) ((b i j).int P)
theorem int_mat_smul (P : Measure Ω) (c : ℝ) (A : Ω→Sq d) :
    intMat P (fun z=>c • A z)=c • intMat P A := by ext i j;exact integral_const_mul _ _
theorem BMat.scale {A : Ω→Sq d} (a : BMat A) (c : ℝ) : BMat (fun z=>c • A z) := fun i j=>(BVar.constant c).mul (a i j)

theorem row_sandwich (x : Vec d) (G : Sq d) (i j : Fin d) :
    (rowH x*G*rowH x) i j=∑ l,∑ k,G k l*(x i*x k*x l*x j) := by
  simp only [Matrix.mul_apply,rowH,Matrix.vecMulVec,Matrix.of_apply,Finset.sum_mul]
  apply sum_congr rfl;intro l _;apply sum_congr rfl;intro k _;ring

def fourthMoment (P : Measure Ω) (x : Ω→Vec d) (i k l j : Fin d) := ∫ z,x z i*x z k*x z l*x z j ∂P

theorem fourth_contraction (P : Measure Ω) [IsFiniteMeasure P] (x : Ω→Vec d) (h : ∀ j,BVar (fun z=>x z j))
    (G : Sq d) (i j : Fin d) :
    intMat P (fun z=>rowH (x z)*G*rowH (x z)) i j=∑ l,∑ k,G k l*fourthMoment P x i k l j := by
  unfold intMat;simp_rw [row_sandwich]
  have rv (l k) : BVar (fun z=>G k l*(x z i*x z k*x z l*x z j)) :=
    (BVar.constant _).mul ((((h i).mul (h k)).mul (h l)).mul (h j))
  rw [integral_finsetSum _ (fun l _=>(BVar.sum fun k=>rv l k).int P)]
  apply sum_congr rfl;intro l _;rw [integral_finsetSum _ (fun k _=>(rv l k).int P)]
  simp only [integral_const_mul,fourthMoment]

/-- Fourth moments determine the complete quadratic transfer for fresh least-squares updates. -/
theorem gramMap_moments (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (h : ∀ j,BVar (fun z=>x z j))
    (η : ℝ) (G : Sq d) :
    let H:=intMat P (fun z=>rowH (x z))
    gramMap P (fun z=>rowA η (x z)) G=
      G-η • (H*G+G*H)+η^2 • intMat P (fun z=>rowH (x z)*G*rowH (x z)) := by
  let B:=fun z=>rowH (x z)
  have b:BMat B:=bounded_outer h
  have g:BMat (fun _ : Ω=>G):=BMat.constant G
  have f (z) : (rowA η (x z)).transpose*G*rowA η (x z)=G-η • (B z*G+G*B z)+η^2 • (B z*G*B z) := by
    rw [row_symmetric];change (1-η • B z)*G*(1-η • B z)=_
    simp only [sub_mul,mul_sub,smul_mul_assoc,mul_smul_comm,one_mul,mul_one,smul_sub,smul_smul,smul_add,sq];abel
  unfold gramMap;simp_rw [f]
  rw [int_mat_add P (g.sub (((b.mul g).add (g.mul b)).scale η)) (((b.mul g).mul b).scale _),
    int_mat_sub P g (((b.mul g).add (g.mul b)).scale η),int_mat_smul,int_mat_smul,
    int_mat_add P (b.mul g) (g.mul b),int_left_mul P G b,int_right_mul P G b]
  have c:intMat P (fun _ : Ω=>G)=G:=by ext i j;simp [intMat]
  rw [c]
end
end Recurrent.MultiEpoch
