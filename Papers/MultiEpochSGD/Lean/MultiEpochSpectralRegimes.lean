import Papers.MultiEpochSGD.Lean.MultiEpochSpectralRate
import Papers.MultiEpochSGD.Lean.MultiEpochSpectralFidelity
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem comparable_congr {f g F G : ℕ→ℝ} (h : comparable f g) (fEq : ∀ᶠ n in atTop,f n=F n)
    (gEq : ∀ᶠ n in atTop,g n=G n) : comparable F G:=by
  obtain ⟨l,lp,U,up,B⟩:=h;refine ⟨l,lp,U,up,?_⟩
  filter_upwards [B,fEq,gEq] with n H F G;simpa only [←F,←G] using H

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
theorem actual_rate {d K N : ℕ→ℕ} {g : ℕ→ℝ} (L : ℝ) (lp : 0<L) (dp : ∀ᶠ n in atTop,0<d n)
    (pos : ∀ᶠ n in atTop,0 ≤ g n) (r : comparable (fun n=>s.risk (d n) (K n) (N n)) g) :
    comparable (fun n=>s.axisOptimum L (d n) (K n) (N n)) g:=by
  obtain ⟨c,cp,norm⟩:=s.norm_bounds
  obtain ⟨l,h,U,v,B⟩:=r
  refine ⟨c*L/2*l,by positivity,L/2*U,by positivity,?_⟩
  filter_upwards [dp,pos,B] with n dpos g0 H
  obtain ⟨CL,CU⟩:=norm (d n) dpos
  have P:0 ≤ s.norm (d n)*L/2:=by positivity [cp.le.trans CL]
  rw [s.optimum_value lp];constructor
  · have V:=mul_le_mul (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right CL lp.le) (by norm_num : (0:ℝ) ≤ 2)) H.1 (mul_nonneg h.le g0) P
    simpa only [mul_assoc] using V
  · have C:s.norm (d n)*L/2 ≤ L/2:=div_le_div_of_nonneg_right (mul_le_of_le_one_left lp.le CU) (by norm_num)
    have V:=mul_le_mul C H.2 ((mul_nonneg h.le g0).trans H.1) (half_pos lp).le
    simpa only [mul_assoc] using V

theorem small_rate (K d : ℕ→ℕ) (L : ℝ) (lp : 0<L) (hk : ∀ᶠ n in atTop,0<K n)
    (room : dimensionalRoom d (spectralSize a K)) (low : Tendsto (fun n=>(K n:ℝ)/s.B (spectralSize a K n)) atTop (𝓝 0)) :
    comparable (fun n=>s.axisOptimum L (d n) (K n) n) (fun n=>(rounds K n)^((1-a)/a)) :=by
  let M:=spectralSize a K
  have ap:=zero_lt_one.trans s.ae;have top:=spectral_size_top ap K hk
  obtain ⟨b,bp,rm⟩:=room
  have dp:∀ᶠ n in atTop,0<d n:=by
    filter_upwards [rm,top.eventually_gt_atTop 0] with n H m;exact_mod_cast (mul_pos (by positivity : 0<2*b) m).trans_le H
  have A:=s.laws K id d M (u:=1) (D:=1) zero_lt_one zero_lt_one top tendsto_id ⟨_,bp,rm⟩ (by
    filter_upwards [top.eventually_ge_atTop 1,low.eventually_le_const zero_lt_one] with n m h
    have H: (K n:ℝ) ≤ s.B (M n):=(div_le_one (s.b_pos m)).mp h
    simp only [one_mul,id_eq,←spectral_size_time ap K n,M]
    exact ⟨le_rfl,(mul_le_mul_of_nonneg_right H (Nat.cast_nonneg n)).trans_eq (mul_comm ..),Or.inl le_rfl⟩)
  have V:=s.actual_rate L lp dp ((top.eventually_gt_atTop 0).mono fun _ m=>(rpow_pos_of_pos m (1-a)).le) A
  apply comparable_congr V (Eventually.of_forall fun _=>rfl)
  filter_upwards [top.eventually_gt_atTop 0] with n _
  change ((rounds K n)^(1/a))^(1-a)=(rounds K n)^((1-a)/a)
  rw [←rpow_mul (by unfold rounds;positivity : 0 ≤ rounds K n),show 1/a*(1-a)=(1-a)/a by ring]

def limitSize (a : ℝ) (H : ℕ→ℝ) (n : ℕ) := ((n:ℝ)*H n)^(1/a)
theorem large_rates (H : ℕ→ℝ) (K d : ℕ→ℕ) (L : ℝ) (lp : 0<L) (hk : ∀ᶠ n in atTop,0<K n)
    (room : dimensionalRoom d (spectralSize a K)) (H1 : ∀ᶠ n in atTop,1 ≤ H n)
    (large : Tendsto (fun n=>(H n)/(K n:ℝ)) atTop (𝓝 0))
    (near : ∃ c>0,∃ U>0,∀ᶠ n in atTop,c*H n ≤ s.B (limitSize a H n) ∧ s.B (limitSize a H n) ≤ U*H n) :
    comparable (fun n=>s.axisOptimum L (d n) (K n) n) (fun n=>((n:ℝ)*H n)^((1-a)/a)) ∧
    comparable (fun n=>(s.crossing (d n) (K n) n:ℝ)/n) H :=by
  let M:=limitSize a H
  have ap:=zero_lt_one.trans s.ae
  have Ttop:Tendsto (fun n : ℕ=>(n:ℝ)*H n) atTop atTop:=by
    apply tendsto_atTop_mono' atTop _ (tendsto_natCast_atTop_atTop (R:=ℝ))
    exact H1.mono fun n h=>le_mul_of_one_le_right (Nat.cast_nonneg n) h
  have top:Tendsto M atTop atTop:=(tendsto_rpow_atTop (one_div_pos.mpr ap)).comp Ttop
  obtain ⟨b,bp,rm⟩:=room
  have cover:∀ᶠ n in atTop,H n ≤ (K n:ℝ):=by
    filter_upwards [hk,large.eventually_le_const zero_lt_one] with n h l;exact (div_le_one (by exact_mod_cast h)).mp l
  have r:∀ᶠ n in atTop,2*b*M n ≤ d n:=by
    filter_upwards [rm,H1,cover] with n D h cv
    apply le_trans _ D;apply mul_le_mul_of_nonneg_left _ (by positivity)
    apply rpow_le_rpow (mul_nonneg (Nat.cast_nonneg _) (zero_le_one.trans h)) _ (one_div_pos.mpr ap).le
    exact (mul_le_mul_of_nonneg_left cv (Nat.cast_nonneg n)).trans_eq (mul_comm ..)
  have eq:∀ᶠ n in atTop,M n^a=(n:ℝ)*H n:=by
    filter_upwards [Ttop.eventually_ge_atTop 0] with n h
    change (((n:ℝ)*H n)^(1/a))^a=_;rw [←rpow_mul h,one_div_mul_cancel ap.ne',rpow_one]
  obtain ⟨c,cp,U,up,B⟩:=near
  let u:=min c 1;have u0:0<u:=lt_min cp zero_lt_one
  have A:=s.laws K id d M u0 up top tendsto_id ⟨b,bp,r⟩ (by
    filter_upwards [eq,cover,B,H1] with n E cv V h
    simp only [id_eq,E]
    have T:=mul_le_mul_of_nonneg_right (show u ≤ 1 from min_le_right ..) (mul_nonneg (Nat.cast_nonneg n : 0 ≤ (n:ℝ)) (zero_le_one.trans h))
    have Z:=mul_le_mul_of_nonneg_left cv (Nat.cast_nonneg n)
    have W:=mul_le_mul_of_nonneg_right (show u ≤ c from min_le_left ..) (zero_le_one.trans h)
    exact ⟨by linarith only [T,Z],by nlinarith only [mul_le_mul_of_nonneg_left (W.trans V.1) (Nat.cast_nonneg n : 0 ≤ (n:ℝ))],
      Or.inr (by nlinarith only [mul_le_mul_of_nonneg_left V.2 (Nat.cast_nonneg n : 0 ≤ (n:ℝ))])⟩)
  have dp:∀ᶠ n in atTop,0<d n:=by
    filter_upwards [r,top.eventually_gt_atTop 0] with n R m;exact_mod_cast (mul_pos (by positivity : 0<2*b) m).trans_le R
  constructor
  · have V:=s.actual_rate L lp dp ((top.eventually_gt_atTop 0).mono fun _ m=>(rpow_pos_of_pos m (1-a)).le) A
    apply comparable_congr V (Eventually.of_forall fun _=>rfl)
    filter_upwards [Ttop.eventually_ge_atTop 0] with n h
    change (((n:ℝ)*H n)^(1/a))^(1-a)=_
    rw [←rpow_mul h,show 1/a*(1-a)=(1-a)/a by ring]
  · obtain ⟨l,ll,V,v,C⟩:=s.inverse_order K id d M top ⟨_,bp,r⟩ A
    refine ⟨l,ll,V,v,?_⟩;filter_upwards [eq,C,eventually_gt_atTop 0] with n E F nn
    have np:0<(n:ℝ):=by exact_mod_cast nn
    rw [E] at F;rw [le_div_iff₀ np,div_le_iff₀ np];dsimp only [id_eq] at F
    constructor <;> linarith only [F.1,F.2]
end SpectralShape
end
end Recurrent.MultiEpoch
