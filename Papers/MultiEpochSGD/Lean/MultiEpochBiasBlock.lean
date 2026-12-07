import Papers.MultiEpochSGD.Lean.MultiEpochReplayTail
import Papers.MultiEpochSGD.Lean.MultiEpochAveragedRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d n : ℕ}

theorem close_risk {A R : Sq d} (lam u : Vec d) {L m z : ℝ} (l0 : 0 ≤ L)
    (hl : ∀ i,|lam i| ≤ L) (m0 : 0 ≤ m) (z1 : 1 ≤ z) (r : OpBound R m)
    (err : OpBound (A-R) (m*(z-1))) :
    |testBias lam (A *ᵥ u)-testBias lam (R *ᵥ u)| ≤ L/2*venergy u*m^2*(z^2-1) := by
  have a : OpBound A (m*z):=by
    have H:=err.plus r;simpa only [sub_add_cancel,show m*(z-1)+m=m*z by ring] using H
  have x:=err u;rw [sub_mulVec] at x
  have e:=mul_le_mul_of_nonneg_left x (div_nonneg l0 (by norm_num : (0:ℝ) ≤ 2))
  have p:=add_le_add (a u) (r u)
  have f:=mul_le_mul e p (add_nonneg (sqrt_nonneg _) (sqrt_nonneg _))
    (mul_nonneg (div_nonneg l0 (by norm_num)) (mul_nonneg (mul_nonneg m0 (sub_nonneg.mpr z1)) (sqrt_nonneg _)))
  refine (risk_lipschitz lam l0 hl _ _).trans (f.trans_eq ?_)
  have V:(vsize u)^2=venergy u:=sq_sqrt (vpos _)
  rw [←V];ring

theorem risk_range (lam u : Vec d) {L : ℝ} (lp : ∀ i,0 ≤ lam i) (hl : ∀ i,lam i ≤ L)
    (l0 : 0 ≤ L) (A : Sq d) (c : Contractive A) :
    0 ≤ testBias lam (A *ᵥ u) ∧ testBias lam (A *ᵥ u) ≤ L/2*venergy u := by
  unfold testBias;constructor
  · exact mul_nonneg (by norm_num) (sum_nonneg fun i _=>mul_nonneg (lp i) (sq_nonneg _))
  · have H:=sum_le_sum (s:=univ) (fun i _=>mul_le_mul_of_nonneg_right (hl i) (sq_nonneg ((A *ᵥ u) i)))
    rw [←mul_sum] at H
    change _ ≤ L*venergy (A *ᵥ u) at H
    nlinarith only [H,mul_le_mul_of_nonneg_left (c u) l0]

theorem subblock_floor {α : ℝ} {L : ℕ} (a0 : 0 ≤ α) (a1 : α ≤ 1) (short : (L:ℝ)*(1-α) ≤ 1/2)
    {t : ℕ} (len : t ≤ L) : 1/2 ≤ α^t := by
  have H:=one_add_mul_le_pow (a:=α-1) (by linarith : -2 ≤ α-1) t
  rw [show 1+(α-1)=α by ring] at H
  have E:=mul_le_mul_of_nonneg_right (show (t:ℝ) ≤ L by exact_mod_cast len) (sub_nonneg.mpr a1)
  linarith only [H,E,short]

/-- Bias approximation for a fixed schedule of blocks. The data reused between blocks need
not be independent. L controls the largest block, and T controls the failure probability. -/
theorem partition_bias_error (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam u : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (η D α : ℝ) (he : 0<η) (dp : 0<D^2)
    (bound : ∀ w,venergy (x w) ≤ D^2) (stable : η*D^2 ≤ 2)
    (lp : ∀ i,0 ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (a0 : 0 ≤ α) (a1 : α ≤ 1)
    (r : OpBound (intMat P (fun z=>rowA η (x z))) α)
    (b : List (List (Fin n))) (L : ℕ) (valid : ∀ t∈b,t.Nodup ∧ t.length ≤ L ∧ 0<t.length)
    (short : (L:ℝ)*(1-α) ≤ 1/2) (T : ℝ) (tp : 0 ≤ T) :
    let A:=fun z=>rowA η (x z)
    let R:=intMat P A
    let J:ℝ:=b.length
    let h:=2*d*(η*D^2*sqrt T)
    let C:=D^2/2*venergy u
    |(∫ z,testBias lam (chron (fun j=>A (z j)) b.flatten *ᵥ u) ∂(batchLaw P n))-testBias lam (R^b.flatten.length *ᵥ u)| ≤
      C*(α^b.flatten.length)^2*(exp (2*J*h)-1)+C*(J*(d:ℝ)^2*2*exp (-T/(2*L))) := by
  let A:=fun z=>rowA η (x z)
  let R:=intMat P A
  let e:=η*D^2*sqrt T
  let h:=2*d*e
  let s:=badBlocks A R b e
  let f:=fun (z : Fin n→Ω)=>testBias lam (chron (fun j=>A (z j)) b.flatten *ᵥ u)
  let B:=testBias lam (R^b.flatten.length *ᵥ u)
  let C:=D^2/2*venergy u
  let m:=α^b.flatten.length
  let Z:=(1+h)^b.length
  have a:=bounded_rowA hx η
  have e0:0 ≤ e:=by dsimp only [e];positivity
  have h0:0 ≤ h:=by dsimp only [h];positivity
  have c0:0 ≤ C:=mul_nonneg (by positivity) (vpos _)
  have m0:0 ≤ m:=pow_nonneg a0 _
  have z1:1 ≤ Z:=one_le_pow₀ (by linarith)
  have hv:=bias_rv (chron_observable (fun j=>a.comp (measurable_pi_apply j)) b.flatten) lam u
  have con (z) : Contractive (A z):=row_contractive _ he.le ((mul_le_mul_of_nonneg_left (bound z) he.le).trans stable)
  have Rcon:=int_contractive P a con
  have rb:=risk_range lam u lp ub dp.le _ (pow_contractive Rcon b.flatten.length)
  have allz (z) : |f z-B| ≤ C:=by
    have V:=risk_range lam u lp ub dp.le _ (chron_contractive (fun j=>A (z j)) b.flatten (fun j=>con (z j)))
    exact abs_sub_le_iff.mpr ⟨sub_le_self _ rb.1 |>.trans V.2,sub_le_self _ V.1 |>.trans rb.2⟩
  have good (z : Fin n→Ω) (hz : z∉s) : |f z-B| ≤ C*m^2*(Z^2-1):=by
    have ok (t) (ht:t∈b) : OpBound (chron (fun j=>A (z j)) t-R^t.length) (α^t.length*h):=by
      obtain ⟨i,hi⟩:=List.mem_iff_get.mp ht
      have cert (i1 i2) : |(chron (fun j=>A (z j)) t-R^t.length) i1 i2| ≤ e:=by
        apply le_of_not_ge;intro he'
        apply hz;apply Set.mem_iUnion.mpr;exact ⟨i,i1,i2,by simpa only [hi] using he'⟩
      have c:=subblock_floor a0 a1 short (valid t ht).2.1
      refine (entry_op e0 cert).increase ?_
      dsimp only [h];nlinarith only [mul_le_mul_of_nonneg_right c (show 0 ≤ (d:ℝ)*e by positivity)]
    exact close_risk lam u dp.le (fun i=>by rw [abs_of_nonneg (lp i)];exact ub i) m0 z1 (r.power a0 _)
      (relative_product _ R α h a0 h0 r b ok)
  have zsq:0 ≤ Z^2-1:=by nlinarith only [z1,sq_nonneg (Z-1)]
  have I:=bad_integral (batchLaw P n) s (measurable_bad a R b e) (fun z=>f z-B)
    (hv.sub (BVar.constant B)) (C*m^2*(Z^2-1)) C (by positivity) allz good
  rw [integral_sub (hv.int _) (integrable_const B),integral_const,probReal_univ,one_smul] at I
  have tail:=all_blocks_tail P x η D hx he dp bound stable b L valid T tp
  have zg: Z^2 ≤ exp (2*(b.length:ℝ)*h):=by
    have H:=pow_le_pow_left₀ (by linarith only [h0] : 0 ≤ 1+h) (by linarith only [add_one_le_exp h] : 1+h ≤ exp h) b.length
    rw [←exp_nat_mul] at H
    have V:=pow_le_pow_left₀ (show 0 ≤ Z from zero_le_one.trans z1) H 2
    refine V.trans_eq ?_;rw [←exp_nat_mul];congr 1;push_cast;ring
  change |(∫ z,f z ∂(batchLaw P n))-B| ≤ C*m^2*(exp (2*(b.length:ℝ)*h)-1)+C*_
  exact I.trans (add_le_add (mul_le_mul_of_nonneg_left (sub_le_sub_right zg 1) (by positivity))
    ((mul_le_mul_of_nonneg_right tail c0).trans_eq (mul_comm _ _)))
end
end Recurrent.MultiEpoch
