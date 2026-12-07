import Papers.AnytimePretraining.Lean.AnytimePredictionRisk
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology
def headVariance (γ : ℝ) (s n : ℕ) :=
  4*powerConst (2*γ) s/(s:ℝ)+((s+n:ℕ):ℝ)*(2*((s+n:ℕ):ℝ)/(s:ℝ))^2/(n:ℝ)^2
def tailVariance (τ γ : ℝ) (s n : ℕ) :=
  τ^2*powerConst (2*γ) (s+n)*((s+n:ℕ):ℝ)^(1-2*γ)
def burnHead (l τ γ : ℝ) (s n : ℕ) := log n ≤ τ*l*(s:ℝ)^(1-γ)
noncomputable instance (l τ γ : ℝ) (s n : ℕ) : Decidable (burnHead l τ γ s n) := Classical.propDecidable _
def burnBound (l m τ γ v : ℝ) (s n : ℕ) :=
  if burnHead l τ γ s n then (l*m/(n:ℝ)+v*headVariance γ s n)/2
  else (l*m+v*l^2*tailVariance τ γ s n)/2

theorem unequal_bias {τ γ l : ℝ} (hτ : 0<τ) (hg : 0 ≤ γ) (hl : 0 ≤ l) (hmax : τ*l ≤ 1)
    {s n : ℕ} (hs : 0<s) (hn : 0<n) (cut : burnHead l τ γ s n) :
    (massMean (decay l (powerRate τ γ)) s n 0)^2 ≤ 1/(n:ℝ) := by
  have sp : (0:ℝ)<s:=by exact_mod_cast hs
  have np : (0:ℝ)<n:=by exact_mod_cast hn
  have ha:=rate_stable hτ.le hg hl hmax
  have H := mean_block l (powerRate τ γ) ha (le_refl 0) (Nat.zero_le s) hn (u:=l*(τ*(s:ℝ)^(-γ)))
    (fun t ht=>mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos (by positivity)
       (by exact_mod_cast (show t+1 ≤ s from (mem_Ico.mp ht).2)) (neg_nonpos.mpr hg)) hτ.le) hl)
  rw [Nat.sub_zero] at H
  have eq : (s:ℝ)^(1-γ)=(s:ℝ)*(s:ℝ)^(-γ) := by rw [sub_eq_add_neg,Real.rpow_add sp,Real.rpow_one]
  unfold burnHead at cut;rw [eq] at cut
  have B:=exp_le_exp.mpr (by nlinarith only [cut] : -(l*(τ*(s:ℝ)^(-γ)))*(s:ℝ) ≤ -log n)
  rw [exp_neg,exp_log np,←one_div] at B
  obtain ⟨hl',hh'⟩:=mean_bounds _ ha s n 0 hn
  nlinarith only [mul_le_mul_of_nonneg_left hh' hl',H.trans B]

theorem unequal_variance {τ γ l : ℝ} (hτ : 0<τ) (hg : 0 ≤ γ) (hh : γ ≤ 1/2) (hl : 0 ≤ l)
    (hmax : τ*l ≤ 1) {s n : ℕ} (hs : 0<s) (hn : 0<n) :
    noiseVar l (powerRate τ γ) s n ≤ headVariance γ s n ∧
    noiseVar l (powerRate τ γ) s n ≤ l^2*tailVariance τ γ s n := by
  let k:=s/2
  let H : ℝ:=(s+n:ℕ)
  let S : ℝ:=s
  let C:=powerConst (2*γ) s
  let α:=τ*S^(-γ)
  let μ:=τ*H^(-γ)
  let d:=2*H/S
  have sp : 0<S:=by dsimp [S];exact_mod_cast hs
  have np : (0:ℝ)<n:=by exact_mod_cast hn
  have hp : 0<H:=by dsimp [H];positivity
  have dp : 1 ≤ d:=by dsimp [d];rw [le_div_iff₀ sp];dsimp [H,S];push_cast;linarith
  have ap : 0<α:=mul_pos hτ (rpow_pos_of_pos sp _)
  have cp : 0 ≤ C:=powerConst_nonneg hs
  have ha:=rate_stable hτ.le hg hl hmax
  have hη (t) : 0 ≤ powerRate τ γ t:=mul_nonneg hτ.le (rpow_nonneg (Nat.cast_nonneg _) _)
  have hk:k<s:=by dsimp [k];omega
  have late (t : ℕ) (ht : t∈Ico k (s+n)) : powerRate τ γ t ≤ d*μ := by
    let x:ℝ:=(t+1:ℕ)
    have xp:0<x:=by dsimp [x];positivity
    have d0:0<d:=by linarith
    have sx:S ≤ 2*x:=by dsimp [S,x];have h:=(mem_Ico.mp ht).1;dsimp [k] at h;exact_mod_cast (by omega : s ≤ 2*(t+1))
    have L:H ≤ d*x:=by dsimp [d];rw [div_mul_eq_mul_div,le_div_iff₀ sp];nlinarith only [mul_le_mul_of_nonneg_left sx hp.le]
    have V:=rpow_le_rpow hp.le L hg
    rw [mul_rpow d0.le xp.le] at V
    have W: d^γ ≤ d:= (rpow_le_rpow_of_exponent_le dp (show γ ≤ 1 by linarith)).trans_eq (rpow_one _)
    have G:=V.trans (mul_le_mul_of_nonneg_right W (rpow_nonneg xp.le _))
    have zz:x^(-γ) ≤ d*H^(-γ):=by
      rw [rpow_neg xp.le,rpow_neg hp.le,←one_div,←div_eq_mul_inv,div_le_div_iff₀ (rpow_pos_of_pos xp _) (rpow_pos_of_pos hp _)];linarith
    change τ*x^(-γ) ≤ d*(τ*H^(-γ));linarith [mul_le_mul_of_nonneg_left zz hτ.le]
  have V:=variance_large l _ ha hl hη hk hn ap (by linarith : 0 ≤ d)
    (μ:=μ) (fun t ht=>mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos (by positivity)
      (by change ((t+1:ℕ):ℝ) ≤ (s:ℝ);exact_mod_cast (show t+1 ≤ s from (mem_Ico.mp ht).2)) (neg_nonpos.mpr hg)) hτ.le)
    (fun t ht=>mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos (by positivity)
      (by change ((t+1:ℕ):ℝ) ≤ ((s+n:ℕ):ℝ);exact_mod_cast (show t+1 ≤ s+n from (mem_Ico.mp ht).2)) (neg_nonpos.mpr hg)) hτ.le) late
  have sqS:=rate_squares (τ:=τ) hg hh hs
  have sqk := sum_le_sum_of_subset_of_nonneg (f:=fun t=>(powerRate τ γ t)^2) (range_mono hk.le) (fun t _ _=>sq_nonneg _)
  have sqtot : (∑ i∈range k,(powerRate τ γ i)^2) ≤ α^2*C*S := by
    calc _ ≤ _ := sqk.trans sqS
         _ = _ := by change _=(τ*(s:ℝ)^(-γ))^2*C*(s:ℝ);rw [power_scale (by exact_mod_cast hs)];dsimp [C];ring
  have hk2 : S ≤ 2*((s-k:ℕ):ℝ) := by dsimp [S,k];exact_mod_cast (by omega : s ≤ 2*(s-s/2))
  have gap : 0<((s-k:ℕ):ℝ) := by exact_mod_cast Nat.sub_pos_of_lt hk
  have L : (∑ i∈range k,(powerRate τ γ i)^2)/(α*((s-k:ℕ):ℝ))^2 ≤ 4*C/S := by
    apply (div_le_div_iff₀ (sq_pos_of_pos (mul_pos ap gap)) sp).mpr
    have z:=sq_le_sq' (by linarith : -(2*((s-k:ℕ):ℝ)) ≤ S) hk2
    nlinarith only [mul_le_mul_of_nonneg_right sqtot sp.le,mul_le_mul_of_nonneg_left z (mul_nonneg (sq_nonneg α) cp)]
  have rem : ((s+n-k:ℕ):ℝ) ≤ H:=by dsimp [H];exact_mod_cast Nat.sub_le (s+n) k
  constructor
  · exact V.trans (add_le_add L (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right rem (sq_nonneg d)) (sq_nonneg _)))
  · have K:=rate_squares (τ:=τ) hg hh (show 0<s+n by omega)
    exact (variance_small l _ ha s n hn).trans ((mul_le_mul_of_nonneg_left K (sq_nonneg l)).trans_eq (by unfold tailVariance;ring))
end
end Recurrent.Anytime
