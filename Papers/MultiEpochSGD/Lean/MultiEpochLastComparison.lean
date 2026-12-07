import Papers.MultiEpochSGD.Lean.MultiEpochFreshVariance
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d n : ℕ}

theorem gain_last (x : Fin n→Vec d) (η : ℝ) (s : List (Fin n)) (p : Shuffle n) (i : Fin n) :
    gains x η (s++permSteps p) i=chron (fun j=>rowA η (x j)) (permSteps p) *ᵥ gains x η s i+
      gains x η (permSteps p) i := by
  let c:=s.foldl (coeffStep x η) (coeffStart (0:Vec d))
  unfold gains;rw [List.foldl_append]
  change ((permSteps p).foldl (coeffStep x η) c).gain i=_
  rw [gain_one_epoch x η _ (permSteps_nodup p) c i,if_pos (permSteps_mem p i)]
  rw [show ((permSteps p).foldl (coeffStep x η) (coeffStart (0:Vec d))).gain i=gains x η (permSteps p) i by rfl,one_gain]

theorem conditional_last_lower (x : Fin n→Vec d) (lam : Vec d) (η D v : ℝ)
    (he : 0 ≤ η) (hv : 0 ≤ v) (stable : η*D^2 ≤ 2) (bound : ∀ i,venergy (x i) ≤ D^2)
    (lp : ∀ i,0 ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (s : List (List (Fin n))) (p : Shuffle n) :
    let M:=s.flatten.length*(η*|D|)
    let A:=chron (fun j=>rowA η (x j)) (permSteps p)
    conditionalVariance x (axisFactor lam) η v [permSteps p]/2-v*n*(D^2/2*M^2)*frob2 A ≤
      conditionalVariance x (axisFactor lam) η v (s++[permSteps p]) := by
  let M:ℝ:=s.flatten.length*(η*|D|)
  let A:=chron (fun j=>rowA η (x j)) (permSteps p)
  let prev:=gains x η s.flatten
  let last:=gains x η (permSteps p)
  let next:=gains x η (s.flatten++permSteps p)
  have e (i) : venergy (prev i) ≤ M^2:=by
    have H:=coeff_size x η D he bound stable s.flatten (coeffStart (0:Vec d)) i
    change vsize (prev i) ≤ vsize 0+M at H;simp only [vsize,venergy,Pi.zero_apply,zero_pow (by decide : 2≠0),sum_const_zero,sqrt_zero,zero_add] at H
    change sqrt (venergy (prev i)) ≤ M at H
    exact (sq_sqrt (vpos (prev i))) ▸ pow_le_pow_left₀ (sqrt_nonneg _) H 2
  have P (i) : testBias lam (A *ᵥ prev i) ≤ D^2/2*M^2*frob2 A:=
    (point_bias_bound lam ub (prev i) A (sq_nonneg _)).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (e i) (by positivity)) (frob_pos _))
  have each (i) : (1/2:ℝ)*testBias lam (last i)-(D^2/2*M^2)*frob2 A ≤ testBias lam (next i):=by
    have H:=test_bias_add_lower lam lp (A *ᵥ prev i) (last i)
    change _ ≤ testBias lam (gains x η (s.flatten++permSteps p) i)
    rw [gain_last];linarith only [H,P i]
  simp only [variance_by_row x lam η v _ lp,List.flatten_append,List.flatten_cons,List.flatten_nil,List.append_nil]
  change v*(∑ i,testBias lam (last i))/2-v*n*(D^2/2*M^2)*frob2 A ≤ v*∑ i,testBias lam (next i)
  have S:=sum_le_sum (s:=univ) (fun i _=>each i)
  rw [sum_sub_distrib,←mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at S
  nlinarith only [mul_le_mul_of_nonneg_left S hv]

theorem epoch_compose {I J : Type*} (A : J→Sq d) (z : I→J) {m : ℕ} (p : Fin m→I) :
    epochProd (fun j=>A (z j)) m p=epochProd A m (z ∘ p) := by
  induction m with
  | zero=>rfl
  | succ m ih=>simp only [epochProd,Function.comp_apply];rw [ih];rfl

theorem shuffled_decay (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ) (md : μ ≤ D^2) (stable : η*D^2 ≤ 1)
    (bound : ∀ w,venergy (x w) ≤ D^2) (lower : ∀ i,μ ≤ lam i) (p : Shuffle n) :
    (∫ z,frob2 (chron (fun j=>rowA η (x (z j))) (permSteps p)) ∂(batchLaw P n)) ≤ d*exp (-μ*η*n) := by
  let A:=fun w=>rowA η (x w)
  let β:=1-η*μ
  have β0:0 ≤ β:=sub_nonneg.mpr ((mul_le_mul_of_nonneg_left md he).trans stable)
  have a:=bounded_rowA hx η
  have dec (u : Vec d) : (∫ w,venergy (A w *ᵥ u) ∂P) ≤ β*venergy u:=by
    have H:=one_mean_decay P x hx u η D μ he (stable.trans (by norm_num)) bound (by rw [cov];exact lower_diag lam lower u)
    apply H.trans;apply mul_le_mul_of_nonneg_right _ (vpos _)
    dsimp only [β];nlinarith only [mul_nonneg (mul_nonneg he hm) (sub_nonneg.mpr stable)]
  have H:=epoch_norm_decay P a β β0 (integrated_frob_decay P a (fun w=>row_symmetric η (x w)) β dec) n
  let f:=fun z=>frob2 (epochProd A n z)
  have eq (z : Fin n→Ω) : frob2 (chron (fun j=>rowA η (x (z j))) (permSteps p))=f (z ∘ p):=by
    rw [permSteps,chron_ofFn];exact congrArg frob2 (epoch_compose A z p)
  simp_rw [eq,batch_reindex P p f]
  have E:=step_exp ((mul_le_mul_of_nonneg_left md he).trans stable) n
  apply H.trans;rw [mul_comm (d:ℝ)];apply mul_le_mul_of_nonneg_right _ (Nat.cast_nonneg d)
  exact E.trans_eq (by congr 1;ring)
end
end Recurrent.MultiEpoch
