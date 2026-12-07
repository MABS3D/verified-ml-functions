import Papers.AnytimePretraining.Lean.AnytimePowerBounds
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators
open Finset Real
theorem powerConst_nonneg {q : ℝ} {n : ℕ} (hn : 0<n) : 0 ≤ powerConst q n := by
  unfold powerConst;split_ifs with h
  · positivity
  · linarith [Real.log_nonneg (by exact_mod_cast (show 1 ≤ n by omega) : (1:ℝ) ≤ n)]
private theorem inv_compare {x y c γ : ℝ} (hx : 0<x) (hy : 0<y) (hc : 1 ≤ c)
    (hg : 0 ≤ γ) (hh : γ ≤ 1) (h : y ≤ c*x) : x^(-γ) ≤ c*y^(-γ) := by
  rw [Real.rpow_neg hx.le,Real.rpow_neg hy.le,←one_div,←div_eq_mul_inv,div_le_div_iff₀ (rpow_pos_of_pos hx _) (rpow_pos_of_pos hy _),one_mul]
  calc y^γ ≤ (c*x)^γ := Real.rpow_le_rpow hy.le h hg
       _ = c^γ*x^γ := Real.mul_rpow (by linarith) hx.le
       _ ≤ c*x^γ := mul_le_mul_of_nonneg_right ((Real.rpow_le_rpow_of_exponent_le hc hh).trans_eq (Real.rpow_one _)) (Real.rpow_nonneg hx.le _)

theorem power_scale {x γ : ℝ} (hx : 0<x) : x^(1-2*γ)=x*(x^(-γ))^2 := by
  rw [show 1-2*γ=1+(-γ)*((2:ℕ):ℝ) by push_cast;ring,Real.rpow_add hx,Real.rpow_one,Real.rpow_mul_natCast hx.le]
theorem rate_square_double {τ γ : ℝ} (hτ : 0 ≤ τ) (hg : 0 ≤ γ) (N : ℕ) :
    (∑ p∈range (N+N),(powerRate τ γ p)^2) ≤ 2*∑ p∈range N,(powerRate τ γ p)^2 := by
  rw [sum_range_add]
  have h := sum_le_sum (s:=range N) (fun p _=>sq_le_sq' (by
    have H : 0 ≤ powerRate τ γ p := mul_nonneg hτ (rpow_nonneg (Nat.cast_nonneg _) _)
    have H' : 0 ≤ powerRate τ γ (N+p) := mul_nonneg hτ (rpow_nonneg (Nat.cast_nonneg _) _)
    linarith) (rate_anti hτ hg (show p ≤ N+p by omega)))
  linarith

theorem rate_stable {τ γ l : ℝ} (hτ : 0 ≤ τ) (hg : 0 ≤ γ) (hl : 0 ≤ l) (hmax : τ*l ≤ 1) (t : ℕ) :
    0 ≤ decay l (powerRate τ γ) t ∧ decay l (powerRate τ γ) t ≤ 1 := by
  have H := rate_anti hτ hg (Nat.zero_le t)
  have z : 0 ≤ powerRate τ γ t := mul_nonneg hτ (rpow_nonneg (Nat.cast_nonneg _) _)
  simp only [powerRate,Nat.zero_add,Nat.cast_one,one_rpow,mul_one] at H
  change powerRate τ γ t ≤ τ at H
  change 0 ≤ 1-l*powerRate τ γ t ∧ 1-l*powerRate τ γ t ≤ 1
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left H hl,mul_nonneg hl z]

theorem power_variance {τ γ l : ℝ} (hτ : 0<τ) (hg : 0 ≤ γ) (hh : γ ≤ 1/2) (hl : 0 ≤ l)
    (hmax : τ*l ≤ 1) {N : ℕ} (hn : 0<N) :
    noiseVar l (powerRate τ γ) N N ≤ (4*powerConst (2*γ) N+32)/(N:ℝ) ∧
    noiseVar l (powerRate τ γ) N N ≤ 2*l^2*τ^2*powerConst (2*γ) N*(N:ℝ)^(1-2*γ) := by
  let k:=N/2
  let n : ℝ:=N
  let C:=powerConst (2*γ) N
  let α:=τ*n^(-γ)
  let μ:=τ*(2*n)^(-γ)
  have np : 0<n := by dsimp [n];exact_mod_cast hn
  have ap : 0<α := mul_pos hτ (rpow_pos_of_pos np _)
  have cp : 0 ≤ C := powerConst_nonneg hn
  have ha:=rate_stable hτ.le hg hl hmax
  have hη (t) : 0 ≤ powerRate τ γ t := mul_nonneg hτ.le (rpow_nonneg (Nat.cast_nonneg _) _)
  have hk : k<N := by dsimp [k];omega
  have val:=variance_large l _ ha hl hη hk hn ap (by norm_num : (0:ℝ) ≤ 4)
    (μ:=μ) (fun t ht=>mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_nonpos (by positivity)
       (by change ((t+1:ℕ):ℝ) ≤ (N:ℝ);exact_mod_cast (show t+1 ≤ N from (mem_Ico.mp ht).2)) (neg_nonpos.mpr hg)) hτ.le)
    (fun t ht=>mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_nonpos (by positivity)
       (show ((t+1:ℕ):ℝ) ≤ 2*n by change _ ≤ 2*(N:ℝ); have H : t+1 ≤ N+N := (mem_Ico.mp ht).2;exact_mod_cast (by omega : t+1 ≤ 2*N)) (neg_nonpos.mpr hg)) hτ.le)
    (fun t ht=>by
       have h : 2*n ≤ 4*((t+1:ℕ):ℝ) := by
         have H := (mem_Ico.mp ht).1;dsimp [k] at H;change 2*(N:ℝ) ≤ _;exact_mod_cast (by omega : 2*N ≤ 4*(t+1))
       have H:=inv_compare (by positivity) (mul_pos (by norm_num) np) (by norm_num : (1:ℝ) ≤ 4) hg (by linarith) h
       change τ*_ ≤ 4*(τ*_);linarith [mul_le_mul_of_nonneg_left H hτ.le])
  have sqN:=rate_squares (τ:=τ) hg hh hn
  have sqk := sum_le_sum_of_subset_of_nonneg (f:=fun t=>(powerRate τ γ t)^2) (range_mono hk.le) (fun t _ _=>sq_nonneg _)
  have sqtot : (∑ i∈range k,(powerRate τ γ i)^2) ≤ α^2*C*n := by
    calc _ ≤ _ := sqk.trans sqN
         _ = _ := by change _= (τ*(N:ℝ)^(-γ))^2*C*(N:ℝ);rw [power_scale (by exact_mod_cast hn)];dsimp [C];ring
  have hk2 : n ≤ 2*((N-k:ℕ):ℝ) := by
    change (N:ℝ) ≤ _;dsimp [k];exact_mod_cast (by omega : N ≤ 2*(N-N/2))
  have gap : 0<((N-k:ℕ):ℝ) := by exact_mod_cast Nat.sub_pos_of_lt hk
  have L : (∑ i∈range k,(powerRate τ γ i)^2)/(α*((N-k:ℕ):ℝ))^2 ≤ 4*C/n := by
    apply (div_le_div_iff₀ (sq_pos_of_pos (mul_pos ap gap)) np).mpr
    have z:=sq_le_sq' (by linarith : -(2*((N-k:ℕ):ℝ)) ≤ n) hk2
    nlinarith only [mul_le_mul_of_nonneg_right sqtot np.le,mul_le_mul_of_nonneg_left z (mul_nonneg (sq_nonneg α) cp)]
  have rem : ((N+N-k:ℕ):ℝ) ≤ 2*n := by change _ ≤ 2*(N:ℝ);exact_mod_cast (by omega : N+N-k ≤ 2*N)
  have R : ((N+N-k:ℕ):ℝ)*(4:ℝ)^2/n^2 ≤ 32/n := by
    rw [div_le_div_iff₀ (sq_pos_of_pos np) np];nlinarith only [mul_le_mul_of_nonneg_right rem np.le]
  constructor
  · exact val.trans ((add_le_add L R).trans_eq (by ring))
  · have H := variance_small l _ ha N N hn
    have K:=mul_le_mul_of_nonneg_left (rate_square_double hτ.le hg N) (sq_nonneg l)
    nlinarith only [H,K,mul_le_mul_of_nonneg_left sqN (by positivity : 0 ≤ 2*l^2)]

theorem power_bias {τ γ l : ℝ} (hτ : 0<τ) (hg : 0 ≤ γ) (hl : 0 ≤ l) (hmax : τ*l ≤ 1)
    {N : ℕ} (hn : 0<N) (cut : log N ≤ τ*l*(N:ℝ)^(1-γ)) :
    (massMean (decay l (powerRate τ γ)) N N 0)^2 ≤ 1/(N:ℝ) := by
  have np : (0:ℝ)<N := by exact_mod_cast hn
  have ha := rate_stable hτ.le hg hl hmax
  have H := mean_block l (powerRate τ γ) ha (le_refl 0) (Nat.zero_le N) hn (u:=l*(τ*(N:ℝ)^(-γ)))
    (fun t ht=>mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_nonpos (by positivity)
       (by exact_mod_cast (show t+1 ≤ N from (mem_Ico.mp ht).2)) (neg_nonpos.mpr hg)) hτ.le) hl)
  rw [Nat.sub_zero] at H
  have K : (N:ℝ)^(1-γ)=(N:ℝ)*(N:ℝ)^(-γ) := by rw [sub_eq_add_neg,Real.rpow_add np,Real.rpow_one]
  rw [K] at cut
  have B:=Real.exp_le_exp.mpr (by nlinarith only [cut] : -(l*(τ*(N:ℝ)^(-γ)))*(N:ℝ) ≤ -log N)
  rw [exp_neg,exp_log np,←one_div] at B
  obtain ⟨hl',hh'⟩:=mean_bounds _ ha N N 0 hn
  exact (by nlinarith only [mul_le_mul_of_nonneg_left hh' hl',H.trans B])
end
end Recurrent.Anytime
