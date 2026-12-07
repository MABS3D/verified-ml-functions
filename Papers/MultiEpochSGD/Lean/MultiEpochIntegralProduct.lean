import Papers.MultiEpochSGD.Lean.MultiEpochIntegralMoments
import Papers.MultiEpochSGD.Lean.MultiEpochPiIntegral
import Papers.MultiEpochSGD.Lean.MultiEpochSegments
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem iid_product_mean (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) (n : ℕ) :
    intMat (batchLaw P n) (epochProd A n)=(intMat P A)^n := by
  let R:=intMat P A
  induction n with
  | zero=>ext i j;simp [intMat,epochProd]
  | succ n ih=>
    ext i j
    change (∫ x,epochProd A (n+1) x i j ∂(batchLaw P (n+1)))=_
    rw [(integrate_first P n (a.epoch (n+1) i j)).2,pow_succ]
    have eq (t : Fin n→Ω) : (∫ s,epochProd A (n+1) (Fin.cons s t) i j ∂P)=(epochProd A n t*R) i j := by
      simp only [epochProd,Fin.cons_zero,Fin.cons_succ]
      exact congrFun (congrFun (int_left_mul P (epochProd A n t) a) i) j
    simp_rw [eq]
    change intMat (batchLaw P n) (fun t=>epochProd A n t*R) i j=_
    rw [int_right_mul (batchLaw P n) R (a.epoch n),ih]

theorem iid_product_error (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (con : ∀ w,Contractive (A w)) (conR : Contractive (intMat P A).transpose)
    (b : ℝ) (single : (∫ w,frob2 (A w-intMat P A) ∂P) ≤ b) (n : ℕ) :
    (∫ z,frob2 (epochProd A n z-(intMat P A)^n) ∂(batchLaw P n)) ≤ n*b := by
  let R:=intMat P A
  induction n with
  | zero=>simp [epochProd,frob2,venergy]
  | succ n ih=>
    let f:=fun z=>frob2 (epochProd A (n+1) z-R^(n+1))
    have obs : BVar f := ((a.epoch (n+1)).sub (BMat.constant (R^(n+1)))).energy
    obtain ⟨intg,eq⟩:=integrate_first P n obs
    change (∫ z,f z ∂_) ≤ _;rw [eq]
    let v:=∫ w,frob2 (A w-R) ∂P
    let g:=fun z=>frob2 (epochProd A n z-R^n)
    have hg:BVar g:=((a.epoch n).sub (BMat.constant (R^n))).energy
    have H (t : Fin n→Ω) : (∫ j,f (Fin.cons j t) ∂P) ≤ g t+v:=by
      simp only [f,g,epochProd,Fin.cons_zero,Fin.cons_succ,pow_succ]
      exact int_conditional_error P a (epochProd A n t) (R^n) (epoch_contractive A con n t) conR
    have L:=integral_mono intg ((hg.add (BVar.constant v)).int _) H
    rw [integral_add (hg.int _) (integrable_const v),integral_const,probReal_univ,one_smul] at L
    change (∫ z,g z ∂(batchLaw P n)) ≤ _ at ih
    have V:v ≤ b:=single
    push_cast;linarith only [L,ih,V]

theorem int_row_sym {x : Ω→Vec d} (P : Measure Ω) (η : ℝ) :
    (intMat P (fun z=>rowA η (x z))).transpose=intMat P (fun z=>rowA η (x z)) := by
  ext i j;apply integral_congr_ae;exact Eventually.of_forall (fun w=>congrFun (congrFun (row_symmetric η (x w)) i) j)

/-- Actual finite sample from an arbitrary probability distribution of bounded features.
Operators may be noncommuting and the feature law need not be discrete. -/
theorem arbitrary_bounded_epoch (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (η D : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2)
    (bound : ∀ w,venergy (x w) ≤ D^2) (n : ℕ) (order : Equiv.Perm (Fin n)) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    (∫ t,frob2 (epochProd A n (t ∘ order)-R^n) ∂(batchLaw P n)) ≤ n*η^2*D^4 := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  have obs:=bounded_feature m bound
  have C (w) : Contractive (A w):=row_contractive _ he ((mul_le_mul_of_nonneg_left (bound w) he).trans stable)
  have cR : Contractive R.transpose:=(int_row_sym P η (x:=x)) ▸ int_contractive P (bounded_rowA obs η) C
  have H:=iid_product_error P (bounded_rowA obs η) C cR _ (int_row_variance P obs η D bound) n
  change (∫ t,frob2 (epochProd A n (t ∘ order)-R^n) ∂_) ≤ _
  rw [batch_reindex P order (fun t=>frob2 (epochProd A n t-R^n))]
  simpa only [mul_assoc] using H
end
end Recurrent.MultiEpoch
