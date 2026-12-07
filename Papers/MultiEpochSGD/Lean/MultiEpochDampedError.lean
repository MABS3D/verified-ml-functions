import Papers.MultiEpochSGD.Lean.MultiEpochBiasDecay
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem frob_submult (Q B : Sq d) : frob2 (Q*B) ≤ frob2 Q*frob2 B := by
  change (∑ j,venergy (Q *ᵥ (fun i=>B i j))) ≤ frob2 Q*(∑ j,venergy (fun i=>B i j))
  rw [mul_sum];exact sum_le_sum (fun j _=>frob_vec_energy Q _)

theorem frob_right_diagonal (q : Vec d) (α : ℝ) (h : ∀ i,(q i)^2 ≤ α) (W : Sq d) :
    frob2 (W*diagonal q) ≤ α*frob2 W := by
  unfold frob2 venergy;simp only [mul_sum,Matrix.mul_diagonal,mul_pow]
  apply sum_le_sum;intro j _;apply sum_le_sum;intro i _
  exact (mul_le_mul_of_nonneg_left (h j) (sq_nonneg _)).trans_eq (mul_comm ..)

theorem damped_local (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) (Q M : Sq d)
    (β b : ℝ) (dec : ∀ W,frob2 (W*intMat P A) ≤ β*frob2 W)
    (v : (∫ w,frob2 (A w-intMat P A) ∂P) ≤ b) :
    let R:=intMat P A
    (∫ w,frob2 (Q*A w-M*R) ∂P) ≤ b*frob2 Q+β*frob2 (Q-M) := by
  let R:=intMat P A
  let U:=fun w=>Q*(A w-R)
  let V:=(Q-M)*R
  have eq (w):Q*A w-M*R=U w+V:=by dsimp only [U,V];noncomm_ring
  have z:=a.sub (BMat.constant R)
  have u:BMat U:=(BMat.constant Q).mul z
  have ctr:intMat P U=0:=by dsimp only [U];rw [int_left_mul P Q z,int_mean_sub P a,mul_zero]
  change (∫ w,frob2 (Q*A w-M*R) ∂P) ≤ _
  simp_rw [eq];rw [int_frob_shift P u V ctr]
  have C:=integral_mono (u.energy.int P) ((z.energy.int P).const_mul (frob2 Q)) (fun w=>frob_submult Q (A w-R))
  rw [integral_const_mul] at C
  have B:=C.trans (mul_le_mul_of_nonneg_left v (frob_pos Q))
  exact add_le_add (B.trans_eq (mul_comm ..)) (dec (Q-M))

theorem iid_damped_error (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (β b : ℝ) (hb : 0 ≤ β) (vb : 0 ≤ b) (single : (∫ w,frob2 (A w-intMat P A) ∂P) ≤ b)
    (meanDecay : ∀ W,frob2 (W*intMat P A) ≤ β*frob2 W)
    (realDecay : ∀ Q,(∫ w,frob2 (Q*A w) ∂P) ≤ β*frob2 Q) (t : ℕ) :
    (∫ z,frob2 (epochProd A (t+1) z-(intMat P A)^(t+1)) ∂(batchLaw P (t+1))) ≤
      (t+1:ℝ)*b*d*β^t := by
  let R:=intMat P A
  let err:=fun s=>∫ z,frob2 (epochProd A s z-R^s) ∂(batchLaw P s)
  have succ (s : ℕ) : err (s+1) ≤ b*(β^s*d)+β*err s:=by
    let f:=fun z=>frob2 (epochProd A (s+1) z-R^(s+1))
    have obs : BVar f:=((a.epoch (s+1)).sub (BMat.constant (R^(s+1)))).energy
    obtain ⟨intg,eq⟩:=integrate_first P s obs
    have localB (z : Fin s→Ω) : (∫ j,f (Fin.cons j z) ∂P) ≤ b*frob2 (epochProd A s z)+β*frob2 (epochProd A s z-R^s) := by
      simp only [f,epochProd,Fin.cons_zero,Fin.cons_succ,pow_succ]
      exact damped_local P a _ _ β b meanDecay single
    have i1:=((a.epoch s).energy.int (batchLaw P s)).const_mul b
    have i2:=(((a.epoch s).sub (BMat.constant (R^s))).energy.int (batchLaw P s)).const_mul β
    have C:=integral_mono intg (i1.add i2) localB
    simp only [Pi.add_apply] at C
    rw [integral_add i1 i2,integral_const_mul,integral_const_mul] at C
    change (∫ z,f z ∂_) ≤ _
    exact eq.le.trans (C.trans (add_le_add_left (mul_le_mul_of_nonneg_left (epoch_norm_decay P a β hb realDecay s) vb) _))
  change err (t+1) ≤ _
  induction t with
  | zero=>
    have H:=succ 0
    simpa [err,epochProd,frob2,venergy] using H
  | succ t ih=>
    refine (succ (t+1)).trans ?_
    have B:=mul_le_mul_of_nonneg_left ih hb
    rw [pow_succ];push_cast;nlinarith only [B]

theorem bounded_damped_error (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ) (hc : η*D^2 ≤ 1) (μD : μ ≤ D^2)
    (lb : ∀ i,μ ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2) (t : ℕ) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    let β:=1-η*μ*(2-η*D^2)
    (∫ z,frob2 (epochProd A (t+1) z-R^(t+1)) ∂(batchLaw P (t+1))) ≤
      (t+1:ℝ)*(η^2*D^4)*d*β^t := by
  let A:=fun w=>rowA η (x w)
  let β:=1-η*μ*(2-η*D^2)
  have α:(1-η*μ)^2 ≤ β:=by
    have E:=mul_nonneg (mul_nonneg (sq_nonneg η) hm) (sub_nonneg.mpr μD);dsimp [β];nlinarith only [E]
  have a:=bounded_rowA hx η
  have q (i) : (1-η*lam i)^2 ≤ β:=by
    have q0:0 ≤ 1-η*lam i:=sub_nonneg.mpr ((mul_le_mul_of_nonneg_left (ub i) he).trans hc)
    exact (pow_le_pow_left₀ q0 (sub_le_sub_left (mul_le_mul_of_nonneg_left (lb i) he) _) 2).trans α
  have det (W : Sq d) : frob2 (W*intMat P A) ≤ β*frob2 W:=by
    rw [mean_step_diagonal P x hx lam cov η];exact frob_right_diagonal _ β q W
  have dec u : (∫ w,venergy (A w *ᵥ u) ∂P) ≤ β*venergy u := by
    refine one_mean_decay P x hx u η D μ he (hc.trans (by norm_num)) bound ?_
    rw [cov];exact lower_diag lam lb _
  exact iid_damped_error P a β (η^2*D^4) ((sq_nonneg _).trans α) (by positivity)
    (int_row_variance P hx η D bound) det (integrated_frob_decay P a (fun w=>row_symmetric η (x w)) β dec) t
end
end Recurrent.MultiEpoch
