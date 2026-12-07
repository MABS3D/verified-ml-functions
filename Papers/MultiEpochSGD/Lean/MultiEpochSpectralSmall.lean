import Papers.MultiEpochSGD.Lean.MultiEpochSpectralEnvelope
import Papers.MultiEpochSGD.Lean.MultiEpochCategoricalInverse
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology
namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)

theorem tail_change {M x θ : ℝ} (mp : 1 ≤ M) (xp : 1 ≤ x) (θp : 0<θ) (h : θ*M ≤ x) :
    s.B M ≤ max 1 (s.J*(1/θ)^(a-q))*s.B x :=by
  by_cases le:x ≤ M
  · have R:M/x ≤ 1/θ:=by rw [div_le_div_iff₀ (zero_lt_one.trans_le xp) θp];linarith
    have H:=rpow_le_rpow (div_nonneg (zero_le_one.trans mp) (zero_le_one.trans xp)) R (sub_nonneg.mpr s.order)
    exact (s.ratio xp le).trans (mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left H (zero_le_one.trans s.factor)).trans (le_max_right ..)) (s.b_pos xp).le)
  · exact (s.mono mp xp (le_of_not_ge le)).trans (le_mul_of_one_le_left (s.b_pos xp).le (le_max_left ..))

theorem block_values {M b c : ℝ} {d i k n : ℕ} (mp : 0<M) (bp : 0<b) (cp : 0<c)
    (cn : c ≤ s.norm d) (nc : s.norm d ≤ 1) (T : (k:ℝ)*n=M^a)
    (lo : b/2*M ≤ idx i) (hi : idx i ≤ 2*b*M) :
    (2*b)^(-a)*M^(-a) ≤ wt (a:=a) i ∧ c*(2*b)^(-a) ≤ (k:ℝ)*n*(s.prob d i*s.hit2 i) ∧
      (k:ℝ)*n*(s.prob d i*s.hit2 i) ≤ 2*(b/2)^(-a) :=by
  have ap:=zero_lt_one.trans s.ae
  have wl:=rpow_le_rpow_of_nonpos (idx_pos i) hi (neg_nonpos.mpr ap.le)
  rw [Real.mul_rpow (by positivity : 0 ≤ 2*b) mp.le] at wl
  have wu:=rpow_le_rpow_of_nonpos (mul_pos (half_pos bp) mp) lo (neg_nonpos.mpr ap.le)
  rw [Real.mul_rpow (half_pos bp).le mp.le] at wu
  obtain ⟨hl,hu⟩:=s.exposure d i (cp.le.trans cn)
  have W:(idx i)^(-a)=((idx i)^a)⁻¹:=rpow_neg (idx_pos _).le _
  rw [div_eq_mul_inv,←W] at hl hu
  have E:M^a*M^(-a)=1:=by rw [←rpow_add mp,add_neg_cancel,rpow_zero]
  constructor
  · exact wl
  rw [T]
  constructor
  · have A:=mul_le_mul_of_nonneg_left ((mul_le_mul cn wl (mul_nonneg (rpow_nonneg (by positivity) _) (rpow_nonneg mp.le _)) (cp.le.trans cn)).trans hl) (rpow_nonneg mp.le a)
    calc _ = M^a*(c*((2*b)^(-a)*M^(-a))) :=by linear_combination -(c*(2*b)^(-a))*E
         _ ≤ _ :=A
  · have A:=mul_le_mul_of_nonneg_left (hu.trans (mul_le_mul (by linarith : 2*s.norm d ≤ 2) wu
        (rpow_nonneg (idx_pos i).le _) (by norm_num))) (rpow_nonneg mp.le a)
    calc _ ≤ _ :=A
         _ = _ :=by linear_combination (2*(b/2)^(-a))*E

theorem small_inverse (K d : ℕ→ℕ) (M : ℕ→ℝ) {b : ℝ} (bp : 0<b)
    (mp : Tendsto M atTop atTop) (kp : ∀ᶠ n in atTop,0<K n)
    (room : ∀ᶠ n in atTop,2*b*M n ≤ d n) (eqT : ∀ᶠ n in atTop,(K n:ℝ)*n=(M n)^a)
    (small : Tendsto (fun n=>(K n:ℝ)/s.B (M n)) atTop (𝓝 0)) :
    Tendsto (fun n=>(s.crossing (d n) (K n) n:ℝ)/((K n:ℝ)*n)) atTop (𝓝 1) :=by
  obtain ⟨c,cp,norm⟩:=s.norm_bounds
  let g:=1*c/(2*s.J);let U:=1+2*((a/q)^(a/q)/g^(a/q))
  have Jp:=zero_lt_one.trans_le s.factor
  have qp:=zero_lt_one.trans s.exponent
  have ap:=zero_lt_one.trans s.ae
  have gp:0<g:=by dsimp only [g];positivity
  have Up:0<U:=by dsimp only [U];positivity
  let lower:=(2*b)^(-a);let upper:=(b/2)^(-a)
  have lp:0<lower:=rpow_pos_of_pos (by positivity) _
  have M1:=mp.eventually_ge_atTop 1
  have dims:∀ᶠ n in atTop,0<d n:=by
    filter_upwards [room,M1] with n H m
    exact_mod_cast (mul_pos (by positivity : 0<2*b) (zero_lt_one.trans_le m)).trans_le H
  apply categorical_inverse_limit K d (fun n=>s.prob (d n)) (fun _=>s.hit2) (fun _=>wt (a:=a))
    M (fun n=>(M n)^(-a)) b lower U (c*lower) (2*upper) bp lp Up (mul_pos cp lp) mp
    (M1.mono fun _ m=>rpow_pos_of_pos (zero_lt_one.trans_le m) _) kp room
  · exact Eventually.of_forall fun _ i hi=>⟨s.prob_unit hi,s.hit_unit i,rpow_nonneg (idx_pos i).le _⟩
  · filter_upwards [dims,M1,eqT,small.eventually_le_const zero_lt_one] with n dn m T H
    intro i hi
    have L: (K n:ℝ) ≤ s.B (M n):=(div_le_one (s.b_pos m)).mp H
    apply s.coordinate_upper hi m cp (u:=1) zero_lt_one (norm _ dn).1 (by rw [one_mul,T])
    rw [one_mul,←T,mul_comm];exact mul_le_mul_of_nonneg_left L (Nat.cast_nonneg n)
  · intro θ θp ε εp
    let C:=max 1 (s.J*(1/θ)^(a-q))
    have Cpos:0<C:=zero_lt_one.trans_le (le_max_left ..)
    filter_upwards [M1,small.eventually_le_const (div_pos εp (mul_pos (by norm_num : (0:ℝ)<2) Cpos))] with n m h
    intro i _ ix
    have L:=s.tail_change m (idx_one i) θp ix
    have Kp:=Nat.cast_nonneg (K n) (α:=ℝ)
    have H:(K n:ℝ) ≤ ε/(2*C)*s.B (M n):=(div_le_iff₀ (s.b_pos m)).mp h
    have A:=H.trans (mul_le_mul_of_nonneg_left L (div_nonneg εp.le (by positivity)))
    have V:=mul_le_mul_of_nonneg_left (s.hit_range i).2 Kp
    apply V.trans
    have Bp:=s.b_pos (idx_one i)
    change (K n:ℝ) ≤ ε/(2*C)*(C*s.B (idx i)) at A
    calc _ = ((K n:ℝ)*2)/s.B (idx i) :=by ring
         _ ≤ ε :=by rw [div_le_iff₀ Bp];field_simp [Cpos.ne'] at A;linarith
  · filter_upwards [dims,M1,eqT] with n dn m T
    intro i _ lo hi
    exact s.block_values (zero_lt_one.trans_le m) bp cp (norm _ dn).1 (norm _ dn).2 T lo hi
end SpectralShape
end
end Recurrent.MultiEpoch
