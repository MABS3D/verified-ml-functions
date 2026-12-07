import Papers.MultiEpochSGD.Lean.MultiEpochPowerLaw
import Papers.MultiEpochSGD.Lean.MultiEpochRiskInverse
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem hit_compose (u : ℝ) (s k : ℕ) : hit (hit u s) k=hit u (s*k) :=by
  simp only [hit,sub_sub_cancel,pow_mul]
theorem hit_in_unit {u : ℝ} (h : u∈Set.Icc (0:ℝ) 1) (k : ℕ) : hit u k∈Set.Icc (0:ℝ) 1 := by
  constructor
  · exact sub_nonneg.mpr (pow_le_one₀ (sub_nonneg.mpr h.2) (sub_le_self 1 h.1))
  · exact sub_le_self _ (pow_nonneg (sub_nonneg.mpr h.2) _)

theorem better_fresh {p z : ℝ} (hp : p∈Set.Icc (0:ℝ) 1) (hz : z∈Set.Icc (0:ℝ) 1) (k n : ℕ) :
    (1-p*z)^(k*n) ≤ survives p z k n := by
  let r:=1-z
  have r0:0 ≤ r:=sub_nonneg.mpr hz.2
  have b0:0 ≤ 1-p*z:=sub_nonneg.mpr (((mul_le_mul_of_nonneg_left hz.2 hp.1).trans_eq (mul_one p)).trans hp.2)
  have J (j : ℕ) : (1-p*z)^j ≤ 1-p+p*r^j:=by
    induction j with
    | zero=>simp
    | succ j ih=>
      rw [pow_succ,pow_succ]
      have h:=mul_nonneg (mul_nonneg (mul_nonneg hp.1 (sub_nonneg.mpr hp.2)) hz.1)
        (sub_nonneg.mpr (pow_le_one₀ r0 (sub_le_self _ hz.1) (n:=j)))
      apply (mul_le_mul_of_nonneg_right ih b0).trans
      change _ ≤ 1-p+p*(r^j*(1-z))
      nlinarith only [h]
  rw [pow_mul]
  apply pow_le_pow_left₀ (pow_nonneg b0 k)
  exact (J k).trans_eq (by unfold hit;dsimp only [r];ring)

def catRisk (p z w : ℕ→ℝ) (d k n : ℕ) := ∑ i∈range d,w i*survives (p i) (z i) k n
theorem cat_one (p z w : ℕ→ℝ) (d n : ℕ) : catRisk p z w d 1 n=∑ i∈range d,w i*(1-p i*z i)^n :=by
  simp [catRisk,survives,hit]
theorem cat_fresh (p z w : ℕ→ℝ) (d k n : ℕ) (hp : ∀ i<d,p i∈Set.Icc (0:ℝ) 1)
    (hz : ∀ i<d,z i∈Set.Icc (0:ℝ) 1) (hw : ∀ i<d,0 ≤ w i) :
    catRisk p z w d 1 (k*n) ≤ catRisk p z w d k n :=by
  rw [cat_one];exact sum_le_sum fun i hi=>mul_le_mul_of_nonneg_left (better_fresh (hp i (mem_range.mp hi)) (hz i (mem_range.mp hi)) _ _) (hw i (mem_range.mp hi))
theorem cat_cross_le (p z w : ℕ→ℝ) (d k n : ℕ) (hp : ∀ i<d,p i∈Set.Icc (0:ℝ) 1)
    (hz : ∀ i<d,z i∈Set.Icc (0:ℝ) 1) (hw : ∀ i<d,0 ≤ w i) :
    firstMatch (catRisk p z w d 1) (catRisk p z w d k n) ≤ k*n :=by
  let f:=catRisk p z w d 1;let y:=catRisk p z w d k n
  have H:=cat_fresh p z w d k n hp hz hw
  have E:∃ m,f m ≤ y:=⟨_,H⟩
  classical
  change firstMatch f y ≤ k*n
  rw [firstMatch,dif_pos E];exact Nat.find_min' E H

theorem hit_quadratic {z : ℝ} (hz : z∈Set.Icc (0:ℝ) 1) (k : ℕ) :
    (k:ℝ)*z*(1-(k:ℝ)*z) ≤ hit z k :=by
  induction k with
  | zero=>simp [hit]
  | succ k ih=>
    have h:=mul_le_mul_of_nonneg_right (bernoulli_step hz.1 hz.2 k) hz.1
    unfold hit at ih ⊢
    rw [pow_succ,Nat.cast_succ];nlinarith only [ih,h,mul_nonneg (Nat.cast_nonneg k : 0 ≤ (k:ℝ)) (sq_nonneg z),sq_nonneg z]

theorem survival_single_lower {w : ℝ} (hw : w<1) (s : ℕ) : exp (-((s:ℝ)*w)/(1-w)) ≤ (1-w)^s :=by
  have pos:=sub_pos.mpr hw
  have L:=log_le_sub_one_of_pos (inv_pos.mpr pos)
  rw [log_inv,←one_div] at L
  have J:-(w/(1-w)) ≤ log (1-w):=by
    have H:1/(1-w)-1=w/(1-w):=by field_simp;ring
    linarith only [L,H]
  conv_rhs => rw [←exp_log pos,←exp_nat_mul]
  apply exp_le_exp.mpr
  simpa only [mul_neg,mul_div_assoc,neg_div] using mul_le_mul_of_nonneg_left J (Nat.cast_nonneg s)

/-- A finite quantitative separation between reuse and a shorter fresh run.
Only a small per-row exposure in one reused data set is needed. -/
theorem cat_separation {p z e : ℝ} (hp : p∈Set.Icc (0:ℝ) 1) (hz : z∈Set.Icc (0:ℝ) 1)
    (ep : 0<e) (e1 : e ≤ 1) (k n s : ℕ) (hk : 0<k) (low : (k:ℝ)*z ≤ e/4)
    (short : (s:ℝ) ≤ (1-e)*((k:ℝ)*n)) :
    let t:=(k:ℝ)*n*(p*z)
    exp (-t)*(e/4*t) ≤ (1-p*z)^s-survives p z k n :=by
  let t:=(k:ℝ)*n*(p*z)
  let w:=p*z
  have wp:0 ≤ w:=mul_nonneg hp.1 hz.1
  have wlow:w ≤ e/4:=((mul_le_mul_of_nonneg_right hp.2 hz.1).trans_eq (one_mul _)).trans
    ((le_mul_of_one_le_left hz.1 (by exact_mod_cast hk)).trans low)
  have w1:w<1:=by linarith
  have t0:0 ≤ t:=mul_nonneg (by positivity) wp
  have U:survives p z k n ≤ exp (-(1-e/4)*t):=by
    have hit1: p*hit z k ≤ 1:=((mul_le_mul_of_nonneg_left (hit_in_unit hz k).2 hp.1).trans_eq (mul_one p)).trans hp.2
    have L:=hit_quadratic hz k
    have H:((k:ℝ)*z)*(1-e/4) ≤ hit z k:=(mul_le_mul_of_nonneg_left (sub_le_sub_left low 1) (mul_nonneg (Nat.cast_nonneg k) hz.1)).trans L
    apply (step_exp hit1 n).trans (exp_le_exp.mpr ?_)
    dsimp only [t];nlinarith only [mul_le_mul_of_nonneg_left H (mul_nonneg (Nat.cast_nonneg n : 0 ≤ (n:ℝ)) hp.1)]
  have B:exp (-(1-e/2)*t) ≤ (1-p*z)^s:=by
    apply le_trans (exp_le_exp.mpr ?_) (survival_single_lower w1 s)
    rw [le_div_iff₀ (sub_pos.mpr w1)]
    have g:1-e ≤ (1-e/2)*(1-w):=by nlinarith only [wlow,ep.le,mul_nonneg ep.le wp]
    dsimp only [t];change - (1-e/2)*((k:ℝ)*n*w)*(1-w) ≤ -((s:ℝ)*w)
    nlinarith only [mul_le_mul_of_nonneg_right short wp,mul_le_mul_of_nonneg_left g (mul_nonneg (by positivity : 0 ≤ (k:ℝ)*n) wp)]
  have J:=mul_le_mul_of_nonneg_left (add_one_le_exp (e/4*t)) (exp_pos (-(1-e/4)*t)).le
  rw [←exp_add,show -(1-e/4)*t+e/4*t= -(1-e/2)*t by ring] at J
  have Q:=mul_le_mul_of_nonneg_right (exp_le_exp.mpr (show -t ≤ -(1-e/4)*t by nlinarith only [mul_nonneg ep.le t0]))
    (show 0 ≤ e/4*t by positivity)
  linarith only [U,B,J,Q]
end
end Recurrent.MultiEpoch
