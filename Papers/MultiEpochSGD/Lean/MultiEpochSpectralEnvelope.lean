import Papers.MultiEpochSGD.Lean.MultiEpochSpectralShape
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem weighted_exp {a q g M x : ℝ} (ap : 0<a) (qp : 0<q) (gp : 0<g) (mp : 0<M) (xp : 0<x) :
    x^(-a)*exp (-(g*(M/x)^q)) ≤ M^(-a)*((a/q)^(a/q)/g^(a/q)) :=by
  let z:=g*(M/x)^q
  have zp:0<z:=mul_pos gp (rpow_pos_of_pos (div_pos mp xp) _)
  have E:=power_exp zp (div_pos ap qp)
  have Z:z^(a/q)=g^(a/q)*(M^a/x^a):=by
    dsimp only [z];rw [Real.mul_rpow gp.le (rpow_nonneg (div_nonneg mp.le xp.le) _),
      ←rpow_mul (div_nonneg mp.le xp.le),show q*(a/q)=a by field_simp,Real.div_rpow mp.le xp.le]
  rw [Z] at E
  have M1:=rpow_pos_of_pos mp a;have G1:=rpow_pos_of_pos gp (a/q);have X1:=rpow_pos_of_pos xp a
  change _*exp (-z) ≤ _;rw [rpow_neg xp.le,rpow_neg mp.le]
  field_simp [M1.ne',G1.ne',X1.ne'] at E ⊢
  nlinarith only [E]

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
theorem coordinate_upper {d i k n : ℕ} (id : i<d) {M c u : ℝ} (M1 : 1 ≤ M) (cp : 0<c) (uc : 0<u)
    (cn : c ≤ s.norm d) (capT : u*M^a ≤ (k:ℝ)*n) (capN : u*M^a ≤ (n:ℝ)*s.B M) :
    let g:=u*c/(2*s.J)
    wt (a:=a) i*survives (s.prob d i) (s.hit2 i) k n ≤ (1+2*((a/q)^(a/q)/g^(a/q)))*M^(-a) :=by
  let g:=u*c/(2*s.J);let x:=idx i
  have xp:0<x:=idx_pos i;have mp:0<M:=zero_lt_one.trans_le M1
  have Jp:0<s.J:=zero_lt_one.trans_le s.factor
  have gp:0<g:=by dsimp only [g];positivity
  have qp:0<q:=zero_lt_one.trans s.exponent
  have ap:0<a:=zero_lt_one.trans s.ae
  have W:0 ≤ wt (a:=a) i:=rpow_nonneg xp.le _
  have P:=s.prob_unit id;have Z:=s.hit_unit i
  have E0:0<(a/q)^(a/q)/g^(a/q):=div_pos (rpow_pos_of_pos (div_pos ap qp) _) (rpow_pos_of_pos gp _)
  have pos:0 ≤ M^(-a):=(rpow_pos_of_pos mp _).le
  by_cases le:x ≤ M
  · have R:1 ≤ M/x:=(one_le_div xp).mpr le
    have Xp:=rpow_pos_of_pos xp a
    have ratio:=s.ratio (idx_one i) le
    have xa:(M/x)^a=M^a/x^a:=Real.div_rpow mp.le xp.le a
    have qa:(M/x)^(a-q)*(M/x)^q=(M/x)^a:=by
      rw [←rpow_add (div_pos mp xp),sub_add_cancel]
    have cost:g*(M/x)^q ≤ n*s.prob d i/2:=by
      have L:=mul_le_mul_of_nonneg_left ratio (Nat.cast_nonneg n : 0 ≤ (n:ℝ))
      have H:=le_trans capN L;change u*M^a ≤ n*(s.J*(M/x)^(a-q)*s.B x) at H
      have D:0<(M/x)^(a-q):=rpow_pos_of_pos (div_pos mp xp) _
      have U : u*((M/x)^q) ≤ n*s.J*s.B x/x^a:=by
        apply le_of_mul_le_mul_left (a:=(M/x)^(a-q)) _ D
        rw [←mul_div_assoc,le_div_iff₀ Xp]
        calc _ = u*((M/x)^(a-q)*(M/x)^q*x^a) :=by ring
             _ = u*M^a :=by rw [qa,xa,div_mul_cancel₀ _ Xp.ne']
             _ ≤ _ :=H.trans_eq (by ring)
      have H2:=mul_le_mul_of_nonneg_right cn (div_nonneg (s.b_pos (idx_one i)).le Xp.le)
      change c*(s.B x/x^a) ≤ s.norm d*(s.B x/x^a) at H2
      change u*c/(2*s.J)*(M/x)^q ≤ n*(s.norm d*(s.B x/x^a))/2
      calc _ = c/(2*s.J)*(u*(M/x)^q) :=by ring
           _ ≤ c/(2*s.J)*(n*s.J*s.B x/x^a) :=mul_le_mul_of_nonneg_left U (by positivity)
           _ = n*(c*(s.B x/x^a))/2 :=by field_simp
           _ ≤ _ :=div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left H2 (Nat.cast_nonneg n)) (by norm_num)
    have time:g*(M/x)^q ≤ n*s.prob d i*k*s.hit2 i/2:=by
      have H: c/x^a ≤ s.prob d i*s.hit2 i:=(div_le_div_of_nonneg_right cn Xp.le).trans (s.exposure d i (cp.le.trans cn)).1
      have G:g ≤ u*c/2:=by
        change u*c/(2*s.J) ≤ _;rw [div_le_iff₀ (by positivity)]
        nlinarith only [mul_le_mul_of_nonneg_left s.factor (mul_pos uc cp).le]
      have Rq: (M/x)^q ≤ (M/x)^a:=rpow_le_rpow_of_exponent_le R s.order
      have A: g*(M/x)^q ≤ u*c/2*(M^a/x^a):=xa ▸ mul_le_mul G Rq (rpow_nonneg (div_nonneg mp.le xp.le) _) (div_nonneg (mul_pos uc cp).le (by norm_num))
      apply A.trans
      calc _ = (u*M^a)*(c/x^a)/2 :=by ring
           _ ≤ ((k:ℝ)*n)*(s.prob d i*s.hit2 i)/2 :=
             div_le_div_of_nonneg_right (mul_le_mul capT H (div_nonneg cp.le Xp.le) (by positivity)) (by norm_num)
           _ = _ :=by ring
    have ub:=survives_upper P.1 P.2 Z.1 Z.2 k n
    have V:=ub.trans (add_le_add (exp_le_exp.mpr (neg_le_neg cost)) (exp_le_exp.mpr (neg_le_neg time)))
    have e:=weighted_exp ap qp gp mp xp
    have Y:=mul_le_mul_of_nonneg_left V W
    change x^(-a)*survives (s.prob d i) (s.hit2 i) k n ≤ x^(-a)*_ at Y
    change x^(-a)*survives (s.prob d i) (s.hit2 i) k n ≤ (1+2*((a/q)^(a/q)/g^(a/q)))*M^(-a)
    nlinarith only [Y,e,pos]
  · have A:survives (s.prob d i) (s.hit2 i) k n ≤ 1:=by
      have U:=hit_in_unit Z k
      exact pow_le_one₀ (sub_nonneg.mpr (((mul_le_mul_of_nonneg_left U.2 P.1).trans_eq (mul_one _)).trans P.2))
        (sub_le_self 1 (mul_nonneg P.1 U.1))
    have L:wt (a:=a) i ≤ M^(-a):=rpow_le_rpow_of_nonpos mp (le_of_not_ge le) (neg_nonpos.mpr ap.le)
    exact ((mul_le_mul_of_nonneg_left A W).trans_eq (mul_one _)).trans (L.trans (by nlinarith only [mul_nonneg E0.le pos]))
end SpectralShape
end
end Recurrent.MultiEpoch
