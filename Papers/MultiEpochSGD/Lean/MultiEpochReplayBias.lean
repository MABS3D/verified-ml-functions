import Papers.MultiEpochSGD.Lean.MultiEpochBlockScale
import Papers.MultiEpochSGD.Lean.MultiEpochBiasBlock
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

/-- Finite-sample bias term of multi-epoch SGD on a single dataset reshuffled K times.
The bound separates a relative fluctuation and an exponentially small exceptional event. -/
theorem replay_bias_bound (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam u : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ : ℝ) (he : 0<η) (hm : 0<μ) (md : μ ≤ D^2) (stable : η*D^2 ≤ 1)
    (lower : ∀ i,μ ≤ lam i) (upper : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (k n : ℕ) (hk : 0<k) (hn : 0<n) (small : 2*(((k:ℝ)*n)^(3/4:ℝ))*(η*μ) ≤ 1/2) :
    let T:ℝ:=(k:ℝ)*n
    let C:=D^2/2*venergy u
    |actualBias P x lam u η k n-meanBias lam u η (k*n)| ≤
      C*((1-η*μ)^(k*n))^2*(exp (8*d*D^2*(η*k*T^(3/4:ℝ)))-1)+C*(4*(d:ℝ)^2*T*exp (-(T^(1/4:ℝ))/4)) := by
  let T:ℝ:=(k:ℝ)*n
  let α:=1-η*μ
  let C:=D^2/2*venergy u
  let A:=fun z=>rowA η (x z)
  let R:=intMat P A
  let L:=blockLen T
  have B:=mean_step_diagonal P x hx lam cov η
  have lp:∀ i,0 ≤ lam i:=fun i=>hm.le.trans (lower i)
  have a0:0 ≤ α:=sub_nonneg.mpr ((mul_le_mul_of_nonneg_left md he.le).trans stable)
  have a1:α ≤ 1:=sub_le_self _ (mul_nonneg he.le hm.le)
  have r : OpBound R α:=by
    change OpBound (intMat P (fun z=>rowA η (x z))) α;rw [B]
    apply diagonal_op _ a0;intro i
    rw [abs_of_nonneg (sub_nonneg.mpr ((mul_le_mul_of_nonneg_left (upper i) he.le).trans stable))]
    exact sub_le_sub_left (mul_le_mul_of_nonneg_left (lower i) he.le) _
  have kp:(1:ℝ) ≤ k:=by exact_mod_cast hk
  have np:(1:ℝ) ≤ n:=by exact_mod_cast hn
  have kt:(k:ℝ) ≤ T:=le_mul_of_one_le_right (Nat.cast_nonneg _) np
  have tp:1 ≤ T:=kp.trans kt
  obtain ⟨lenpos,_,lmax⟩:=block_geometry tp
  have short : (L:ℝ)*(1-α) ≤ 1/2:=by
    dsimp only [α];rw [sub_sub_cancel];exact (mul_le_mul_of_nonneg_right lmax (mul_nonneg he.le hm.le)).trans small
  have c0:0 ≤ C:=mul_nonneg (by positivity) (vpos _)
  let f:=fun (p : Fin k→Shuffle n)=>∫ z,testBias lam (chron (fun j=>A (z j)) (scheduleOf p).flatten *ᵥ u) ∂(batchLaw P n)
  let B0:=meanBias lam u η (k*n)
  let M:=C*(α^(k*n))^2*(exp (8*d*D^2*(η*k*T^(3/4:ℝ)))-1)+C*(4*(d:ℝ)^2*T*exp (-(T^(1/4:ℝ))/4))
  have point (p : Fin k→Shuffle n) : |f p-B0| ≤ M:=by
    let s:=scheduleOf p
    have sn:s.length=k:=by simp [s,scheduleOf]
    have fl:s.flatten.length=k*n:=(equal_flat_length s n (schedule_len _)).trans (by rw [sn])
    obtain ⟨b,be,bv,jb⟩:=schedule_partition L lenpos s (schedule_nodup p)
    have J:(b.length:ℝ)*blockLen T ≤ T+k*blockLen T:=by
      rw [fl,sn] at jb;change (b.length:ℝ)*L ≤ (k:ℝ)*n+k*(L:ℝ);exact_mod_cast jb
    obtain ⟨ex,pr⟩:=block_exponents (D:=D) (d:=d) tp kp kt he.le J
    have H:=partition_bias_error P x lam u hx η D α he (hm.trans_le md) bound (stable.trans (by norm_num)) lp upper a0 a1 r b L bv short T (zero_le_one.trans tp)
    dsimp only at H;rw [be,fl] at H
    change |f p-testBias lam ((intMat P (fun z=>rowA η (x z)))^(k*n) *ᵥ u)| ≤ _ at H
    rw [B,mean_bias_diag] at H
    exact H.trans (add_le_add (mul_le_mul_of_nonneg_left (sub_le_sub_right (exp_le_exp.mpr ex) 1) (by positivity))
      (mul_le_mul_of_nonneg_left pr c0))
  have H:=averaged_error (shuffleMass n) (fun _=>by unfold shuffleMass;positivity) (shuffle_mass_one n) k f (fun _=>B0) M point
  rw [word_const _ (shuffle_mass_one _)] at H;exact H
end
end Recurrent.MultiEpoch
