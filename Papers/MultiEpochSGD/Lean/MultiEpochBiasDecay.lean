import Papers.MultiEpochSGD.Lean.MultiEpochVarianceTheorem
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem int_quadratic (P : Measure Ω) [IsFiniteMeasure P] {A : Ω→Sq d} (a : BMat A) (u : Vec d) :
    (∫ w,u ⬝ᵥ (A w *ᵥ u) ∂P)=u ⬝ᵥ (intMat P A *ᵥ u) := by
  have rv (i) : BVar (fun w=>(A w *ᵥ u) i) := BVar.sum fun j=>(a i j).mul (BVar.constant (u j))
  change (∫ w,∑ i,u i*(A w *ᵥ u) i ∂P)=∑ i,u i*(intMat P A *ᵥ u) i
  rw [integral_finsetSum _ (fun i _=>((rv i).int P).const_mul _)];apply sum_congr rfl;intro i _
  rw [integral_const_mul];congr 1
  change (∫ w,∑ j,A w i j*u j ∂P)=∑ j,(∫ w,A w i j ∂P)*u j
  rw [integral_finsetSum _ (fun j _=>((a i j).int P).mul_const _)];simp only [integral_mul_const]

theorem quadratic_data (P : Measure Ω) [IsFiniteMeasure P] {x : Ω→Vec d}
    (h : ∀ i,BVar (fun w=>x w i)) (u : Vec d) :
    (∫ w,(x w ⬝ᵥ u)^2 ∂P)=u ⬝ᵥ (intMat P (fun z=>rowH (x z)) *ᵥ u) := by
  rw [←int_quadratic P (bounded_outer h)]
  apply integral_congr_ae;filter_upwards with w
  rw [rowH,outer_action,dotProduct_smul,dotProduct_comm u (x w)];simp [sq]

theorem lower_diag (lam : Vec d) {μ : ℝ} (h : ∀ i,μ ≤ lam i) (u : Vec d) :
    μ*venergy u ≤ u ⬝ᵥ ((diagonal lam) *ᵥ u) := by
  rw [venergy,mul_sum];apply sum_le_sum;intro i _
  change μ*(u i)^2 ≤ u i*(diagonal lam *ᵥ u) i;rw [mulVec_diagonal]
  nlinarith only [mul_le_mul_of_nonneg_right (h i) (sq_nonneg (u i))]

/-- Beta=1-eta mu(2-eta D²) contracts the expected squared norm of one fresh SGD update. -/
theorem one_mean_decay (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (h : ∀ i,BVar (fun w=>x w i)) (u : Vec d) (η D μ : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2)
    (bound : ∀ w,venergy (x w) ≤ D^2) (strong : μ*venergy u ≤ u ⬝ᵥ (intMat P (fun z=>rowH (x z)) *ᵥ u)) :
    (∫ w,venergy (rowA η (x w) *ᵥ u) ∂P) ≤ (1-η*μ*(2-η*D^2))*venergy u := by
  let c:=η*(2-η*D^2)
  have cp:0 ≤ c:=mul_nonneg he (sub_nonneg.mpr stable)
  let f:=fun w=>x w ⬝ᵥ u
  have bf:BVar f:=BVar.sum fun i=>(h i).mul (BVar.constant (u i))
  have a:=bounded_rowA h η
  have ra:BVar (fun w=>venergy (rowA η (x w) *ᵥ u)) :=
    BVar.sum (fun i=>(BVar.sum (fun j=>(a i j).mul (BVar.constant (u j)))).square)
  have step (w) : venergy (rowA η (x w) *ᵥ u) ≤ venergy u-c*(f w)^2 := by
    rw [rowA,sub_mulVec,one_mulVec,smul_mulVec,rowH,outer_action,smul_smul,venergy_step]
    have L:=mul_le_mul_of_nonneg_left (bound w) (mul_nonneg (sq_nonneg η) (sq_nonneg (x w ⬝ᵥ u)))
    dsimp only [c,f];nlinarith only [L]
  have L:=integral_mono (ra.int P) (((BVar.constant (venergy u)).sub ((BVar.constant c).mul bf.square)).int P) step
  rw [integral_sub (integrable_const _) ((bf.square.int P).const_mul _),integral_const_mul,integral_const,probReal_univ,one_smul] at L
  have S:μ*venergy u ≤ ∫ w,(f w)^2 ∂P:=(quadratic_data P h u).symm ▸ strong
  have G:=mul_le_mul_of_nonneg_left S cp
  dsimp only [c] at *;nlinarith only [G,L]

theorem integrated_frob_decay (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (sym : ∀ w,(A w).transpose=A w) (β : ℝ) (h : ∀ u,(∫ w,venergy (A w *ᵥ u) ∂P) ≤ β*venergy u) (Q : Sq d) :
    (∫ w,frob2 (Q*A w) ∂P) ≤ β*frob2 Q := by
  have eq (w) : frob2 (Q*A w)=frob2 (A w*Q.transpose):=by rw [←frob_transpose (Q*A w),transpose_mul,sym w]
  simp_rw [eq]
  let u:=fun j i=>Q.transpose i j
  have intj (j) : Integrable (fun w=>venergy (A w *ᵥ u j)) P:=
    (BVar.sum (fun i=>(BVar.sum (fun l=>(a i l).mul (BVar.constant (u j l)))).square)).int P
  change (∫ w,∑ j,venergy (A w *ᵥ u j) ∂P) ≤ _
  rw [integral_finsetSum _ (fun j _=>intj j),←frob_transpose Q]
  exact (sum_le_sum (s:=univ) (fun j _=>h (u j))).trans_eq (mul_sum ..).symm

theorem frob_identity (d : ℕ) : frob2 (1:Sq d)=d := by simp [frob2,venergy,Matrix.one_apply,ite_pow]

theorem epoch_norm_decay (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (β : ℝ) (hb : 0 ≤ β) (dec : ∀ Q,(∫ w,frob2 (Q*A w) ∂P) ≤ β*frob2 Q) (t : ℕ) :
    (∫ z,frob2 (epochProd A t z) ∂(batchLaw P t)) ≤ β^t*d := by
  induction t with
  | zero=>simp [epochProd,frob_identity]
  | succ t ih=>
    obtain ⟨intg,eq⟩:=integrate_first P t (a.epoch (t+1)).energy
    rw [eq]
    have E (z : Fin t→Ω) : (∫ j,frob2 (epochProd A (t+1) (Fin.cons j z)) ∂P) ≤ β*frob2 (epochProd A t z):=by
      simp only [epochProd,Fin.cons_zero,Fin.cons_succ];exact dec (epochProd A t z)
    have H:=integral_mono intg ((((a.epoch t).energy).int _).const_mul β) E
    rw [integral_const_mul] at H;rw [pow_succ]
    exact H.trans ((mul_le_mul_of_nonneg_left ih hb).trans_eq (by ring))
end
end Recurrent.MultiEpoch
