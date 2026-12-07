import Papers.MultiEpochSGD.Lean.MultiEpochMGF
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory ProbabilityTheory Finset Filter
open scoped BigOperators NNReal
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem int_probe (P : Measure Ω) [IsFiniteMeasure P] {A : Ω→Sq d} (a : BMat A) (u v : Vec d) :
    (∫ w,probe u (A w) v ∂P)=probe u (intMat P A) v := by
  have b (i): BVar (fun w=>(A w *ᵥ v) i):=BVar.sum fun j=>(a i j).mul (BVar.constant (v j))
  change (∫ w,∑ i,u i*(A w *ᵥ v) i ∂P)=∑ i,u i*(intMat P A *ᵥ v) i
  rw [integral_finsetSum _ (fun i _=>((b i).int P).const_mul _)];apply sum_congr rfl;intro i _
  rw [integral_const_mul];congr 1
  change (∫ w,∑ j,A w i j*v j ∂P)=∑ j,(∫ w,A w i j ∂P)*v j
  rw [integral_finsetSum _ (fun j _=>((a i j).int P).mul_const _)];simp only [integral_mul_const]

theorem rank_probe_bound (u v x : Vec d) (hu : venergy u ≤ 1) (hv : venergy v ≤ 1) :
    |probe u (rowH x) v| ≤ venergy x := by
  have U:vsize u ≤ 1:=(sqrt_le_one.mpr hu)
  have V:vsize v ≤ 1:=(sqrt_le_one.mpr hv)
  have B:= (dot_bound u x).trans (mul_le_of_le_one_left (sqrt_nonneg _) U)
  have C:= (dot_bound x v).trans (mul_le_of_le_one_right (sqrt_nonneg _) V)
  change |u ⬝ᵥ ((Matrix.vecMulVec x x) *ᵥ v)| ≤ _
  rw [outer_action,dotProduct_smul,smul_eq_mul,abs_mul]
  exact (mul_le_mul C B (abs_nonneg _) (sqrt_nonneg _)).trans_eq (by rw [←sq];exact sq_sqrt (vpos _))

theorem row_mgf (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (η D : ℝ)
    (hx : ∀ i,BVar (fun w=>x w i)) (he : 0 ≤ η) (bound : ∀ w,venergy (x w) ≤ D^2)
    (u v : Vec d) (hu : venergy u ≤ 1) (hv : venergy v ≤ 1) (s : ℝ) :
    let A:=fun w=>rowA η (x w)
    (∫ w,exp (s*probe u (A w-intMat P A) v) ∂P) ≤ exp ((η*D^2)^2*s^2/2) := by
  let Y:=fun w=>(-η)*probe u (rowH (x w)) v
  let r:=η*D^2
  have r0:0 ≤ r:=mul_nonneg he (sq_nonneg _)
  have yy:BVar Y:=(BVar.constant (-η)).mul ((bounded_outer hx).probe u v)
  have bounds (w) : Y w∈Set.Icc (-r) r:=by
    apply abs_le.mp
    dsimp only [Y];rw [abs_mul,abs_neg,abs_of_nonneg he]
    exact mul_le_mul_of_nonneg_left ((rank_probe_bound u v (x w) hu hv).trans (bound w)) he
  have hg:=hasSubgaussianMGF_of_mem_Icc (μ:=P) yy.meas.aemeasurable (Eventually.of_forall bounds)
  have E (w):probe u (rowA η (x w)-intMat P (fun z=>rowA η (x z))) v=Y w-(∫ z,Y z ∂P):=by
    unfold Y
    rw [integral_const_mul,int_probe P (bounded_outer hx),int_row_mean P hx η]
    change probe u ((1-η • rowH (x w))-(1-η • intMat P (fun z=>rowH (x z)))) v=_
    simp only [probe,sub_mulVec,dotProduct_sub,smul_mulVec,dotProduct_smul,smul_eq_mul];ring
  dsimp only;simp_rw [E];have H:=hg.mgf_le s
  change (∫ w,exp (s*(Y w-∫ z,Y z ∂P)) ∂P) ≤ _ at H
  have e:((↑((‖r - -r‖₊ / 2)^2 : ℝ≥0)):ℝ)=r^2:=by
    push_cast;rw [Real.norm_eq_abs,abs_of_nonneg (by linarith only [r0])];ring
  rw [e] at H;exact H

theorem batch_subGaussian (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (η D : ℝ)
    (hx : ∀ i,BVar (fun w=>x w i)) (he : 0 ≤ η) (bound : ∀ w,venergy (x w) ≤ D^2)
    (stable : η*D^2 ≤ 2) (u v : Vec d) (hu : venergy u ≤ 1) (hv : venergy v ≤ 1) (n : ℕ) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    HasSubgaussianMGF (fun z=>probe u (epochProd A n z-R^n) v)
      ⟨(n:ℝ)*(η*D^2)^2,by positivity⟩ (batchLaw P n) := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  have a:=bounded_rowA hx η
  have c (w) : Contractive (A w):=row_contractive _ he ((mul_le_mul_of_nonneg_left (bound w) he).trans stable)
  have cR : Contractive R.transpose:=(int_row_sym P η (x:=x)) ▸ int_contractive P a c
  have bv:BVar (fun z=>probe u (epochProd A n z-R^n) v):=((a.epoch n).sub (BMat.constant (R^n))).probe u v
  constructor
  · intro s;exact ((BVar.constant s).mul bv).exp_obs.int _
  · intro s;exact product_mgf P a c cR (η*D^2) (row_mgf P x η D hx he bound) n u v hu hv s
end
end Recurrent.MultiEpoch
