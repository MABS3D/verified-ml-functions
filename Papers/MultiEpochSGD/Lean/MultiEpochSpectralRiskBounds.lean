import Papers.MultiEpochSGD.Lean.MultiEpochSpectralEnvelope
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem clip_sum {a M C : ℝ} (ha : 1<a) (mp : 2 ≤ M) (cp : 0 ≤ C) (d : ℕ) (f : ℕ→ℝ)
    (cap : ∀ i<d,f i ≤ C*M^(-a)) (raw : ∀ i<d,f i ≤ (idx i)^(-a)) :
    ∑ i∈range d,f i ≤ (C+(1/2:ℝ)^(1-a)/(a-1))*M^(1-a) :=by
  let m:=⌊M⌋₊;have M0:0<M:=by linarith
  have mh:(m:ℝ) ≤ M:=Nat.floor_le M0.le
  have mm:M/2 ≤ (m:ℝ):=by linarith only [Nat.lt_floor_add_one M,mp]
  have m0:0<m:=by exact_mod_cast (half_pos M0).trans_le mm
  have S:C*M^(1-a)=M*(C*M^(-a)):=by rw [sub_eq_add_neg,Real.rpow_add M0,rpow_one];ring
  have H (j : ℕ) (jd:j ≤ d) (jm:(j:ℝ) ≤ M) : ∑ i∈range j,f i ≤ C*M^(1-a):=by
    have V:=sum_le_sum (s:=range j) (fun i hi=>cap i ((mem_range.mp hi).trans_le jd))
    simp only [sum_const,card_range,nsmul_eq_mul] at V
    rw [S];exact V.trans (mul_le_mul_of_nonneg_right jm (mul_nonneg cp (rpow_nonneg M0.le _)))
  have V:0 ≤ (1/2:ℝ)^(1-a)/(a-1)*M^(1-a):=by positivity [sub_pos.mpr ha]
  by_cases hd:d ≤ m
  · have Z:=H d le_rfl ((by exact_mod_cast hd : (d:ℝ) ≤ m).trans mh)
    rw [add_mul];exact Z.trans (le_add_of_nonneg_right V)
  · have md:=le_of_not_ge hd
    have T:=sum_le_sum (s:=Ico m d) (fun i hi=>raw i (mem_Ico.mp hi).2)
    have U:=Recurrent.Anytime.power_tail_interval ha m0 md
    have P: (m:ℝ)^(1-a) ≤ ((1/2:ℝ)*M)^(1-a):=rpow_le_rpow_of_nonpos (by positivity)
      (by linarith only [mm]) (by linarith)
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 1/2) M0.le] at P
    rw [←sum_range_add_sum_Ico (f:=f) md,add_mul]
    apply add_le_add (H m md mh)
    exact (T.trans U).trans ((div_le_div_of_nonneg_right P (sub_nonneg.mpr ha.le)).trans_eq (by ring))

theorem survive_near {p z B : ℝ} (hp : p∈Set.Icc (0:ℝ) 1) (hz : z∈Set.Icc (0:ℝ) 1)
    (k n : ℕ) (np : 0<n) (big : 2*B ≤ n) (short : (n:ℝ)*p*hit z k ≤ B) :
    exp (-2*B) ≤ survives p z k n :=by
  let h:=p*hit z k
  have nr:0<(n:ℝ):=by exact_mod_cast np
  have h0:0 ≤ h:=mul_nonneg hp.1 (hit_in_unit hz k).1
  have hh:h ≤ 1/2:=by
    apply le_of_mul_le_mul_left (a:=(n:ℝ)) _ nr;dsimp only [h];linarith only [short,big]
  have h1:h<1:=by linarith
  apply le_trans (exp_le_exp.mpr ?_) (survival_single_lower h1 n)
  rw [le_div_iff₀ (sub_pos.mpr h1)]
  have b0:0 ≤ B:=(mul_nonneg (Nat.cast_nonneg n : 0 ≤ (n:ℝ)) h0).trans (by simpa only [mul_assoc] using short)
  have V:=mul_le_mul_of_nonneg_left hh b0
  change _ ≤ -((n:ℝ)*h);change (n:ℝ)*p*hit z k ≤ B at short
  dsimp only [h] at V ⊢;linarith only [V,short]

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
theorem risk_upper {k n d : ℕ} {M c u : ℝ} (mp : 2 ≤ M) (cp : 0<c) (up : 0<u)
    (cn:c ≤ s.norm d) (T : u*M^a ≤ (k:ℝ)*n) (N : u*M^a ≤ (n:ℝ)*s.B M) :
    let U:=1+2*((a/q)^(a/q)/(u*c/(2*s.J))^(a/q))
    s.risk d k n ≤ (U+(1/2:ℝ)^(1-a)/(a-1))*M^(1-a) :=by
  have qp:=zero_lt_one.trans s.exponent;have ap:=zero_lt_one.trans s.ae;have Jp:=zero_lt_one.trans_le s.factor
  apply clip_sum s.ae mp (by positivity)
  · intro i hi;exact s.coordinate_upper hi (by linarith) cp up cn T N
  · intro i hi
    have P:=s.prob_unit hi;have Z:=hit_in_unit (s.hit_unit i) k
    have U:survives (s.prob d i) (s.hit2 i) k n ≤ 1:=pow_le_one₀
      (sub_nonneg.mpr (((mul_le_mul_of_nonneg_left Z.2 P.1).trans_eq (mul_one _)).trans P.2))
      (sub_le_self 1 (mul_nonneg P.1 Z.1))
    exact (mul_le_mul_of_nonneg_left U (rpow_nonneg (idx_pos i).le (-a))).trans_eq (mul_one _)

theorem risk_lower {k n d : ℕ} {M b D : ℝ} (mp : 0<M) (bp : 0<b) (b1 : 2*b ≤ 1) (Dp : 0<D)
    (room : 2*b*M ≤ d) (long : 2 ≤ b*M) (np : 0<n) (dn : 0<d)
    (nc : s.norm d ≤ 1) (big : 2*(2*D*(b/2)^(-a)) ≤ n)
    (near : (k:ℝ)*n ≤ D*M^a ∨ (n:ℝ)*s.B M ≤ D*M^a) :
    b/2*(2*b)^(-a)*exp (-2*(2*D*(b/2)^(-a)))*M^(1-a) ≤ s.risk d k n :=by
  let l:=⌊b*M⌋₊
  let B:=2*D*(b/2)^(-a)
  have ap:=zero_lt_one.trans s.ae
  have lr:(l:ℝ) ≤ b*M:=Nat.floor_le (mul_pos bp mp).le
  have ll:b/2*M ≤ (l:ℝ):=by linarith only [Nat.lt_floor_add_one (b*M),long]
  have ld:l+l ≤ d:=by exact_mod_cast (show (l:ℝ)+(l:ℝ) ≤ (d:ℝ) by linarith only [lr,room])
  have E:M^a*M^(-a)=1:=by rw [←rpow_add mp,add_neg_cancel,rpow_zero]
  let f:=fun i=>wt (a:=a) i*survives (s.prob d i) (s.hit2 i) k n
  have F (i) (hi : i<d) : 0 ≤ f i:=by
    have P:=s.prob_unit hi;have Z:=hit_in_unit (s.hit_unit i) k
    exact mul_nonneg (rpow_nonneg (idx_pos i).le _) (pow_nonneg (sub_nonneg.mpr (((mul_le_mul_of_nonneg_left Z.2 P.1).trans_eq (mul_one _)).trans P.2)) n)
  obtain ⟨c,cp,C⟩:=s.norm_bounds
  have term (i) (hi : i∈Ico l (l+l)) : (2*b)^(-a)*M^(-a)*exp (-2*B) ≤ f i:=by
    obtain ⟨lo,up⟩:=mem_Ico.mp hi
    have id:=up.trans_le ld;have P:=s.prob_unit id
    have xL:b/2*M ≤ idx i:=ll.trans (by unfold idx;exact_mod_cast (by omega : l ≤ i+1))
    have xU:idx i ≤ 2*b*M:=by
      have A:idx i ≤ (l:ℝ)+l:=by unfold idx;exact_mod_cast (by omega : i+1 ≤ l+l)
      linarith only [A,lr]
    have xM: idx i ≤ M:=xU.trans ((mul_le_mul_of_nonneg_right b1 mp.le).trans_eq (one_mul _))
    have wl:=rpow_le_rpow_of_nonpos (idx_pos i) xU (neg_nonpos.mpr ap.le)
    have wu:=rpow_le_rpow_of_nonpos (mul_pos (half_pos bp) mp) xL (neg_nonpos.mpr ap.le)
    rw [Real.mul_rpow (by positivity : 0 ≤ 2*b) mp.le] at wl
    rw [Real.mul_rpow (half_pos bp).le mp.le] at wu
    have raw:n*s.prob d i*hit (s.hit2 i) k ≤ B:=by
      have Z:=s.hit_unit i
      rcases near with H|H
      · have V:=mul_le_mul_of_nonneg_left ((hit_bounds Z.1 Z.2 k).2.trans (min_le_right ..)) (mul_nonneg (Nat.cast_nonneg n : 0 ≤ (n:ℝ)) P.1)
        have Y: s.prob d i*s.hit2 i ≤ 2*((b/2)^(-a)*M^(-a)):=by
          have X:=(s.exposure d i (cp.le.trans (C d dn).1)).2
          rw [div_eq_mul_inv,←rpow_neg (idx_pos i).le] at X
          exact X.trans (mul_le_mul (by linarith : 2*s.norm d ≤ 2) wu (rpow_nonneg (idx_pos i).le _) (by norm_num))
        have A:=mul_le_mul H Y (mul_nonneg P.1 Z.1) (mul_nonneg Dp.le (rpow_nonneg mp.le a))
        apply V.trans
        calc _ = ((k:ℝ)*n)*(s.prob d i*s.hit2 i) :=by ring
             _ ≤ _ :=A
             _ = B :=by dsimp only [B];linear_combination 2*D*(b/2)^(-a)*E
      · have V:=mul_le_mul_of_nonneg_left (hit_in_unit Z k).2 (mul_nonneg (Nat.cast_nonneg n : 0 ≤ (n:ℝ)) P.1)
        have bx:=s.mono (idx_one i) ((idx_one i).trans xM) xM
        have Y:s.norm d*(idx i)^(-a) ≤ (b/2)^(-a)*M^(-a):=(mul_le_of_le_one_left (rpow_nonneg (idx_pos i).le _) nc).trans wu
        have A:=mul_le_mul ((mul_le_mul_of_nonneg_left bx (Nat.cast_nonneg n)).trans H) Y
          (mul_nonneg (cp.le.trans (C d dn).1) (rpow_nonneg (idx_pos i).le _)) (mul_nonneg Dp.le (rpow_nonneg mp.le _))
        rw [mul_one] at V
        apply V.trans
        calc _ = ((n:ℝ)*s.B (idx i))*(s.norm d*(idx i)^(-a)) :=by dsimp only [prob,mass];rw [rpow_neg (idx_pos i).le];ring
             _ ≤ _ :=A
             _ = D*(b/2)^(-a) :=by linear_combination D*(b/2)^(-a)*E
             _ ≤ B :=by dsimp only [B];linarith only [mul_nonneg Dp.le (rpow_nonneg (half_pos bp).le (-a))]
    have surv:=survive_near P (s.hit_unit i) k n np big raw
    exact mul_le_mul wl surv (exp_pos _).le (rpow_nonneg (idx_pos i).le _)
  have H:=sum_le_sum (s:=Ico l (l+l)) term
  simp only [sum_const,Nat.card_Ico,Nat.add_sub_cancel_left,nsmul_eq_mul] at H
  have V:=sum_le_sum_of_subset_of_nonneg (f:=f) (s:=Ico l (l+l)) (t:=range d)
    (fun i hi=>mem_range.mpr ((mem_Ico.mp hi).2.trans_le ld)) (fun i hi _=>F i (mem_range.mp hi))
  apply le_trans _ (H.trans V)
  have L:=mul_le_mul_of_nonneg_right ll (show 0 ≤ (2*b)^(-a)*M^(-a)*exp (-2*B) by positivity)
  rw [sub_eq_add_neg,Real.rpow_add mp,rpow_one];dsimp only [B] at L ⊢;nlinarith only [L]
end SpectralShape
end
end Recurrent.MultiEpoch
