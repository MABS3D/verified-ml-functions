import Papers.MultiEpochSGD.Lean.MultiEpochExact
import Papers.AnytimePretraining.Lean.AnytimePowerBounds
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset
open scoped BigOperators
def hit (u : ℝ) (k : ℕ) := 1-(1-u)^k
def survives (p u : ℝ) (k n : ℕ) := (1-p*hit u k)^n

theorem bernoulli_step {u : ℝ} (_hu : 0 ≤ u) (hh : u ≤ 1) (k : ℕ) :
    1-(k:ℝ)*u ≤ (1-u)^k := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [pow_succ,Nat.cast_succ];nlinarith only [mul_le_mul_of_nonneg_right ih (sub_nonneg.mpr hh),mul_nonneg (Nat.cast_nonneg k : (0:ℝ) ≤ k) (sq_nonneg u)]
theorem step_exp {u : ℝ} (hh : u ≤ 1) (k : ℕ) :
    (1-u)^k ≤ exp (-((k:ℝ)*u)) := by
  have H : 1-u ≤ exp (-u) := by linarith [Real.add_one_le_exp (-u)]
  simpa only [← exp_nat_mul,mul_neg] using pow_le_pow_left₀ (sub_nonneg.mpr hh) H k

theorem hit_bounds {u : ℝ} (hu : 0 ≤ u) (hh : u ≤ 1) (k : ℕ) :
    min 1 ((k:ℝ)*u)/2 ≤ hit u k ∧ hit u k ≤ min 1 ((k:ℝ)*u) := by
  let z:=(k:ℝ)*u
  have hz : 0 ≤ z := mul_nonneg (Nat.cast_nonneg _) hu
  have H : (1+z)*(1-u)^k ≤ 1 := by
    calc _ ≤ (1+z)*exp (-z) := mul_le_mul_of_nonneg_left (step_exp hh k) (by linarith)
         _ ≤ exp z*exp (-z) := mul_le_mul_of_nonneg_right (by linarith [add_one_le_exp z]) (exp_pos _).le
         _ = 1 := by rw [←exp_add,add_neg_cancel,exp_zero]
  have hdiv : (1-u)^k ≤ 1/(1+z) := (le_div_iff₀ (by linarith)).mpr (by linarith only [H])
  have lower : z/(1+z) ≤ hit u k := by unfold hit;field_simp [show 0<1+z by linarith] at hdiv ⊢;linarith
  refine ⟨le_trans ?_ lower,le_min ?_ ?_⟩
  · rcases le_total z 1 with h|h
    · change min 1 z/2 ≤ _;rw [min_eq_right h,div_le_div_iff₀ (by norm_num) (by linarith)];nlinarith [mul_nonneg hz (sub_nonneg.mpr h)]
    · change min 1 z/2 ≤ _;rw [min_eq_left h,div_le_div_iff₀ (by norm_num) (by linarith)];linarith
  · unfold hit;linarith [pow_nonneg (sub_nonneg.mpr hh) k]
  · unfold hit;linarith [bernoulli_step hu hh k]

theorem survives_upper {p u : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1) (hu : 0 ≤ u) (hu1 : u ≤ 1) (k n : ℕ) :
    survives p u k n ≤ exp (-((n:ℝ)*p/2)) + exp (-((n:ℝ)*p*(k:ℝ)*u/2)) := by
  obtain ⟨L,R⟩:=hit_bounds hu hu1 k
  have w : p*hit u k ≤ 1 := (mul_le_mul_of_nonneg_left (R.trans (min_le_left ..)) hp).trans_eq (mul_one _) |>.trans hp1
  refine (step_exp w n).trans ?_
  have X:=mul_le_mul_of_nonneg_left L (mul_nonneg (Nat.cast_nonneg n) hp)
  by_cases h : (k:ℝ)*u ≤ 1
  · rw [min_eq_right h] at X
    exact (exp_le_exp.mpr (by nlinarith only [X] : -((n:ℝ)*(p*hit u k)) ≤ -((n:ℝ)*p*(k:ℝ)*u/2))).trans (le_add_of_nonneg_left (exp_pos _).le)
  · rw [min_eq_left (le_of_not_ge h)] at X
    exact (exp_le_exp.mpr (by nlinarith only [X] : -((n:ℝ)*(p*hit u k)) ≤ -((n:ℝ)*p/2))).trans (le_add_of_nonneg_right (exp_pos _).le)
theorem survives_lower {p u : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1/2) (hu : 0 ≤ u) (hu1 : u ≤ 1) (k n : ℕ) :
    exp (-2*(n:ℝ)*p*min 1 ((k:ℝ)*u)) ≤ survives p u k n := by
  obtain ⟨L,R⟩:=hit_bounds hu hu1 k
  let w:=p*hit u k
  have h0 : 0 ≤ hit u k := (by positivity : 0 ≤ min 1 ((k:ℝ)*u)/2) |>.trans L
  have h1 : w ≤ 1/2 := by dsimp [w];nlinarith only [mul_le_mul_of_nonneg_left (R.trans (min_le_left ..)) hp,hp1]
  have hpos : 0<1-w := by linarith
  have lg:=log_le_sub_one_of_pos (inv_pos.mpr hpos)
  rw [log_inv] at lg
  have lower : -2*w ≤ log (1-w) := by
    have H : (1-w)⁻¹ ≤ 1+2*w := by
      rw [←one_div,div_le_iff₀ hpos];nlinarith [mul_nonneg (mul_nonneg hp h0) (by linarith : 0 ≤ 1/2-w)]
    linarith
  unfold survives;change _ ≤ (1-w)^n
  rw [←exp_log hpos,←exp_nat_mul]
  apply exp_le_exp.mpr
  have A:=mul_le_mul_of_nonneg_left R (mul_nonneg (Nat.cast_nonneg n) hp)
  dsimp [w] at lower
  nlinarith only [A,mul_le_mul_of_nonneg_left lower (Nat.cast_nonneg n : (0:ℝ) ≤ n)]
theorem optimal_categorical {p L : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1) (hL : 0 ≤ L)
    {η ζ : ℝ} (hle : η ≤ ζ) (hcap : ζ*L ≤ 1) (k n : ℕ) :
    survives p (ζ*L) k n ≤ survives p (η*L) k n := by
  have A:=pow_le_pow_left₀ (sub_nonneg.mpr hcap) (by linarith [mul_le_mul_of_nonneg_right hle hL] : 1-ζ*L ≤ 1-η*L) k
  unfold survives hit
  apply pow_le_pow_left₀
  · nlinarith [mul_nonneg hp (pow_nonneg (sub_nonneg.mpr hcap) k)]
  · nlinarith [mul_le_mul_of_nonneg_left A hp]

/-- Basic uniform envelope used by J.7. It holds for every positive scale. -/
theorem power_exp {z s : ℝ} (hz : 0<z) (hs : 0<s) : z^s*exp (-z) ≤ s^s := by
  have H : z/s ≤ exp (z/s) := by linarith [add_one_le_exp (z/s)]
  have B:=rpow_le_rpow (div_nonneg hz.le hs.le) H hs.le
  rw [div_rpow hz.le hs.le,←exp_mul,div_mul_cancel₀ _ hs.ne',div_le_iff₀ (rpow_pos_of_pos hs _)] at B
  have D:=mul_le_mul_of_nonneg_right B (exp_pos (-z)).le
  calc _ ≤ (exp z*s^s)*exp (-z) := D
       _ = s^s := by rw [mul_right_comm,←exp_add,add_neg_cancel,exp_zero,one_mul]

/-- J.7. Split at m, using a power envelope for the low indices and an actual
infinite p-series bound for the tail. Constants remain explicit. -/
theorem kernel_upper {a s X : ℝ} (ha : 0<a) (hs : 1<s) {m d : ℕ} (hm : 0<m)
    (hd : m ≤ d) (scale : (m:ℝ)^a ≤ X) :
    (∑ i∈range d,((i+1:ℕ):ℝ)^(-s)*exp (-X/((i+1:ℕ):ℝ)^a)) ≤
    ((s/a)^(s/a)+1/(s-1))*(m:ℝ)^(1-s) := by
  have mp : 0<(m:ℝ) := by exact_mod_cast hm
  have hR : 0<s/a := div_pos (by linarith) ha
  have bound (i : ℕ) : ((i+1:ℕ):ℝ)^(-s)*exp (-X/((i+1:ℕ):ℝ)^a) ≤ (s/a)^(s/a)/(m:ℝ)^s := by
    let x:ℝ:=(i+1:ℕ)
    have xp : 0<x := by dsimp [x];positivity
    let z:=(m:ℝ)^a/x^a
    have zp : 0<z := div_pos (rpow_pos_of_pos mp _) (rpow_pos_of_pos xp _)
    have H:=power_exp zp hR
    have eq : z^(s/a)=(m:ℝ)^s/x^s := by
      rw [show z=(m:ℝ)^a/x^a from rfl,Real.div_rpow (rpow_nonneg mp.le _) (rpow_nonneg xp.le _),
        ←rpow_mul mp.le,←rpow_mul xp.le, show a*(s/a)=s by field_simp]
    rw [eq] at H
    change x^(-s)*exp (-X/x^a) ≤ _
    have E:=exp_le_exp.mpr (show -X/x^a ≤ -z by dsimp [z];rw [neg_div];exact neg_le_neg (div_le_div_of_nonneg_right scale (rpow_nonneg xp.le _)))
    rw [rpow_neg xp.le,le_div_iff₀ (rpow_pos_of_pos mp _)]
    calc (x^s)⁻¹ * exp (-X/x^a) * (m:ℝ)^s ≤ (x^s)⁻¹*exp (-z)*(m:ℝ)^s :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left E (inv_nonneg.mpr (rpow_nonneg xp.le _))) (rpow_nonneg mp.le _)
         _ = ((m:ℝ)^s/x^s)*exp (-z) := by ring
         _ ≤ _ := H
  have low:=sum_le_sum (s:=range m) (fun i _=>bound i)
  have tail:=Recurrent.Anytime.power_tail_interval hs hm hd
  have X0 : 0 ≤ X := (rpow_nonneg mp.le _).trans scale
  have upper:=sum_le_sum (s:=Ico m d) (fun i _=>mul_le_mul_of_nonneg_left
    (exp_le_one_iff.mpr (show -X/((i+1:ℕ):ℝ)^a ≤ 0 by apply div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr X0);positivity))
    (rpow_nonneg (Nat.cast_nonneg (i+1) : (0:ℝ) ≤ _) (-s)))
  rw [←sum_range_add_sum_Ico (f:=fun i=>((i+1:ℕ):ℝ)^(-s)*exp (-X/((i+1:ℕ):ℝ)^a)) hd]
  simp only [sum_const,card_range,nsmul_eq_mul] at low
  simp only [mul_one] at upper
  have E : (m:ℝ)^(1-s)=(m:ℝ)/(m:ℝ)^s := by rw [rpow_sub mp,rpow_one]
  rw [E] at tail ⊢
  exact (add_le_add low (upper.trans tail)).trans_eq (by ring)
end
end Recurrent.MultiEpoch
