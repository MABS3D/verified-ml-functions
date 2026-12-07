import Papers.MultiEpochSGD.Lean.MultiEpochRelativeProduct
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology

def blockLen (T : ℝ) : ℕ := ⌈T^(3/4:ℝ)⌉₊

theorem block_geometry {T : ℝ} (tp : 1 ≤ T) :
    0<blockLen T ∧ T^(3/4:ℝ) ≤ blockLen T ∧ (blockLen T:ℝ) ≤ 2*T^(3/4:ℝ) := by
  have one:1 ≤ T^(3/4:ℝ):=one_le_rpow tp (by norm_num)
  have E:T^(3/4:ℝ) ≤ blockLen T:=Nat.le_ceil _
  have B:(blockLen T:ℝ)<T^(3/4:ℝ)+1:=Nat.ceil_lt_add_one (zero_le_one.trans one)
  exact ⟨by exact_mod_cast (show (0:ℝ)<blockLen T from zero_lt_one.trans_le (one.trans E)),E,by linarith⟩

theorem block_count_bound {T K : ℝ} (tp : 1 ≤ T) (J : ℕ)
    (hj : (J:ℝ)*blockLen T ≤ T+K*blockLen T) :
    (J:ℝ) ≤ K+T^(1/4:ℝ) := by
  obtain ⟨lp,lo,_⟩:=block_geometry tp
  have E:T^(1/4:ℝ)*T^(3/4:ℝ)=T:=by
    rw [←rpow_add (zero_lt_one.trans_le tp)];norm_num
  have V:=mul_le_mul_of_nonneg_left lo (rpow_nonneg (zero_le_one.trans tp) (1/4:ℝ))
  apply (le_of_mul_le_mul_right ?_ (show (0:ℝ)<blockLen T by exact_mod_cast lp))
  nlinarith only [hj,E,V]

theorem block_exponents {T K η D : ℝ} {d J : ℕ} (tp : 1 ≤ T) (kp : 1 ≤ K) (kt : K ≤ T) (he : 0 ≤ η)
    (hj : (J:ℝ)*blockLen T ≤ T+K*blockLen T) :
    2*(J:ℝ)*(2*d*(η*D^2*sqrt T)) ≤ 8*d*D^2*(η*K*T^(3/4:ℝ)) ∧
    (J:ℝ)*(d:ℝ)^2*2*exp (-T/(2*blockLen T)) ≤ 4*(d:ℝ)^2*T*exp (-(T^(1/4:ℝ))/4) := by
  obtain ⟨lp,_,L⟩:=block_geometry tp
  have pos:=zero_lt_one.trans_le tp
  have j:=block_count_bound tp J hj
  have eq:T^(1/4:ℝ)*sqrt T=T^(3/4:ℝ):=by
    rw [sqrt_eq_rpow,←rpow_add pos];norm_num
  have le:sqrt T ≤ T^(3/4:ℝ):=by rw [sqrt_eq_rpow];apply rpow_le_rpow_of_exponent_le tp;norm_num
  have E:=mul_le_mul_of_nonneg_right j (sqrt_nonneg T)
  have V:=mul_le_mul_of_nonneg_left le (zero_le_one.trans kp)
  have Z:=le_mul_of_one_le_left (rpow_nonneg pos.le (3/4:ℝ)) kp
  constructor
  · have F:(J:ℝ)*sqrt T ≤ 2*(K*T^(3/4:ℝ)):=by nlinarith only [E,eq,V,Z]
    nlinarith only [mul_le_mul_of_nonneg_left F (show 0 ≤ 4*(d:ℝ)*D^2*η by positivity)]
  · have id:T^(1/4:ℝ)*T^(3/4:ℝ)=T:=by rw [←rpow_add pos];norm_num
    have ep : -T/(2*blockLen T) ≤ -(T^(1/4:ℝ))/4:=by
      have Lp:(0:ℝ)<blockLen T:=by exact_mod_cast lp
      rw [div_le_div_iff₀ (by positivity) (by norm_num : (0:ℝ)<4)]
      nlinarith only [mul_le_mul_of_nonneg_left L (rpow_nonneg pos.le (1/4:ℝ)),id]
    have tt:T^(1/4:ℝ) ≤ T:=by simpa only [rpow_one] using rpow_le_rpow_of_exponent_le tp (by norm_num : (1/4:ℝ) ≤ 1)
    have jj:(J:ℝ) ≤ 2*T:=by linarith
    have c: (J:ℝ)*(d:ℝ)^2*2 ≤ 4*(d:ℝ)^2*T:=by nlinarith only [mul_le_mul_of_nonneg_right jj (sq_nonneg (d:ℝ))]
    exact mul_le_mul c (exp_le_exp.mpr ep) (exp_nonneg _) (by positivity)

theorem failure_limit : Tendsto (fun T : ℝ=>T^2*exp (-(T^(1/4:ℝ))/4)) atTop (𝓝 0) := by
  have h:= (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (8:ℝ) (1/4:ℝ) (by norm_num)).comp
    (tendsto_rpow_atTop (by norm_num : 0<(1/4:ℝ)))
  refine h.congr' ?_
  filter_upwards [eventually_ge_atTop (0:ℝ)] with T ht
  change (T^(1/4:ℝ))^(8:ℝ)*exp _=_
  rw [←rpow_mul ht,show (1/4:ℝ)*8=2 by norm_num,rpow_two]
  congr 1;apply congrArg exp;ring
end
end Recurrent.MultiEpoch
