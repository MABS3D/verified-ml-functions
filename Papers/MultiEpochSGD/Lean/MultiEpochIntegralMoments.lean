import Papers.MultiEpochSGD.Lean.MultiEpochBoundedRV
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

def intMat (P : Measure Ω) (A : Ω→Sq d) : Sq d := fun i j=>∫ w,A w i j ∂P

theorem int_square_shift (P : Measure Ω) [IsProbabilityMeasure P] {f : Ω→ℝ} (h : BVar f) (b : ℝ) :
    (∫ w,(f w+b)^2 ∂P)=(∫ w,(f w)^2 ∂P)+2*b*(∫ w,f w ∂P)+b^2 := by
  have E (w) : (f w+b)^2=(f w)^2+2*b*f w+b^2:=by ring
  have h2:Integrable (fun w=>(f w)^2) P:=h.square.int P
  have h1:Integrable (fun w=>2*b*f w) P:=(h.int P).const_mul _
  have hx:Integrable (fun w=>(f w)^2+2*b*f w) P:=h2.add h1
  simp_rw [E];rw [integral_add hx (integrable_const _),integral_add h2 h1,integral_const_mul];simp

theorem int_jensen (P : Measure Ω) [IsProbabilityMeasure P] {f : Ω→ℝ} (h : BVar f) :
    (∫ w,f w ∂P)^2 ≤ ∫ w,(f w)^2 ∂P := by
  have E:=int_square_shift P h (-(∫ w,f w ∂P))
  have pos : 0 ≤ ∫ w,(f w+ -(∫ z,f z ∂P))^2 ∂P := integral_nonneg (fun _=>sq_nonneg _)
  nlinarith only [E,pos]

theorem int_frob (P : Measure Ω) [IsFiniteMeasure P] {A : Ω→Sq d} (a : BMat A) :
    (∫ w,frob2 (A w) ∂P)=∑ j,∑ i,∫ w,(A w i j)^2 ∂P := by
  unfold frob2 venergy
  rw [integral_finsetSum _ (fun j _=>(BVar.sum fun i=>(a i j).square).int P)]
  apply sum_congr rfl;intro j _;exact integral_finsetSum _ (fun i _=>(a i j).square.int P)

theorem int_frob_shift (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) (B : Sq d)
    (cen : intMat P A=0) :
    (∫ w,frob2 (A w+B) ∂P)=(∫ w,frob2 (A w) ∂P)+frob2 B := by
  rw [int_frob P (a.add (BMat.constant B)),int_frob P a]
  have zeroMean (i j) : (∫ w,A w i j ∂P)=0:=congrFun (congrFun cen i) j
  simp only [Matrix.add_apply,int_square_shift P (a _ _),zeroMean,mul_zero,add_zero,sum_add_distrib]
  rfl

theorem int_mean_sub (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) :
    intMat P (fun w=>A w-intMat P A)=0 := by
  ext i j;change (∫ w,A w i j-(∫ w,A w i j ∂P) ∂P)=0
  rw [integral_sub ((a i j).int P) (integrable_const _)];simp

theorem int_centered_energy (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) :
    (∫ w,frob2 (A w-intMat P A) ∂P)=(∫ w,frob2 (A w) ∂P)-frob2 (intMat P A) := by
  have E:=int_frob_shift P (a.sub (BMat.constant (intMat P A))) (intMat P A) (int_mean_sub P a)
  simp only [sub_add_cancel] at E;linarith

theorem int_left_mul (P : Measure Ω) [IsFiniteMeasure P] (Q : Sq d) {A : Ω→Sq d} (a : BMat A) :
    intMat P (fun w=>Q*A w)=Q*intMat P A := by
  ext i j;change (∫ w,∑ l,Q i l*A w l j ∂P)=∑ l,Q i l*(∫ w,A w l j ∂P)
  rw [integral_finsetSum _ (fun l _=>((a l j).int P).const_mul _)];simp only [integral_const_mul]

theorem int_right_mul (P : Measure Ω) [IsFiniteMeasure P] (Q : Sq d) {A : Ω→Sq d} (a : BMat A) :
    intMat P (fun w=>A w*Q)=intMat P A*Q := by
  ext i j;change (∫ w,∑ l,A w i l*Q l j ∂P)=∑ l,(∫ w,A w i l ∂P)*Q l j
  rw [integral_finsetSum _ (fun l _=>((a i l).int P).mul_const _)];simp only [integral_mul_const]

theorem int_row_mean (P : Measure Ω) [IsProbabilityMeasure P] {x : Ω→Vec d}
    (h : ∀ i,BVar (fun w=>x w i)) (η : ℝ) :
    intMat P (fun w=>rowA η (x w))=1-η • intMat P (fun w=>rowH (x w)) := by
  ext i j
  change (∫ w,(1:Sq d) i j-η*rowH (x w) i j ∂P)=_
  rw [integral_sub (integrable_const _) (((bounded_outer h i j).int P).const_mul _),integral_const_mul]
  simp [intMat]

theorem int_row_variance (P : Measure Ω) [IsProbabilityMeasure P] {x : Ω→Vec d}
    (h : ∀ i,BVar (fun w=>x w i)) (η D : ℝ) (bound : ∀ w,venergy (x w) ≤ D^2) :
    let A:=fun w=>rowA η (x w)
    (∫ w,frob2 (A w-intMat P A) ∂P) ≤ η^2*D^4 := by
  let B:=fun w=>rowH (x w)
  let A:=fun w=>rowA η (x w)
  have eq (w) : A w-intMat P A=(-η) • (B w-intMat P B) := by
    change rowA η (x w)-intMat P (fun w=>rowA η (x w))=_
    rw [int_row_mean P h];ext j k;simp [rowA,B];ring
  change (∫ w,frob2 (A w-intMat P A) ∂P) ≤ _
  simp_rw [eq,frob_smul,neg_sq];rw [integral_const_mul,int_centered_energy P (bounded_outer h)]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg η)
  have u (w) : frob2 (B w) ≤ D^4 := by
    rw [show frob2 (B w)=(venergy (x w))^2 from frob_rank_one _]
    have V : 0 ≤ venergy (x w):=sum_nonneg fun i _=>sq_nonneg _
    have E:=sq_le_sq' ((neg_nonpos.mpr (sq_nonneg D)).trans V) (bound w);nlinarith only [E]
  have z:=integral_mono ((bounded_outer h).energy.int P) (integrable_const (D^4)) u
  simp only [integral_const,probReal_univ,one_smul] at z
  linarith only [z,frob_pos (intMat P B)]

theorem int_contractive (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (c : ∀ w,Contractive (A w)) : Contractive (intMat P A) := by
  intro u
  have rv (i) : BVar (fun w=>(A w *ᵥ u) i) := BVar.sum fun l=>(a i l).mul (BVar.constant (u l))
  have eq (i) : (intMat P A *ᵥ u) i=∫ w,(A w *ᵥ u) i ∂P := by
    change (∑ l,(∫ w,A w i l ∂P)*u l)=(∫ w,∑ l,A w i l*u l ∂P)
    rw [integral_finsetSum _ (fun l _=>((a i l).int P).mul_const _)];simp [integral_mul_const]
  unfold venergy;simp_rw [eq]
  have z:=sum_le_sum (s:=univ) (fun i _=>int_jensen P (rv i))
  refine z.trans ?_
  rw [←integral_finsetSum _ (fun i _=>(rv i).square.int P)]
  have l:=integral_mono ((BVar.sum fun i=>(rv i).square).int P) (integrable_const (venergy u)) (fun w=>c w u)
  simpa only [integral_const,probReal_univ,one_smul,venergy] using l

theorem int_conditional_error (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (Q M : Sq d) (hQ : Contractive Q) (hR : Contractive (intMat P A).transpose) :
    let R:=intMat P A
    (∫ w,frob2 (Q*A w-M*R) ∂P) ≤ frob2 (Q-M)+∫ w,frob2 (A w-R) ∂P := by
  let R:=intMat P A
  let U:=fun w=>Q*(A w-R)
  let V:=(Q-M)*R
  have eq (w):Q*A w-M*R=U w+V:=by dsimp only [U,V];noncomm_ring
  have b:=a.sub (BMat.constant R)
  have u:BMat U:=(BMat.constant Q).mul b
  have ctr:intMat P U=0:=by dsimp only [U];rw [int_left_mul P Q b,int_mean_sub P a,mul_zero]
  change (∫ w,frob2 (Q*A w-M*R) ∂P) ≤ _
  simp_rw [eq];rw [int_frob_shift P u V ctr]
  have C:=integral_mono (u.energy.int P) (b.energy.int P) (fun w=>frob_contract_left hQ (A w-R))
  have D:=frob_contract_right hR (Q-M)
  dsimp only [V];linarith only [C,D]
end
end Recurrent.MultiEpoch
