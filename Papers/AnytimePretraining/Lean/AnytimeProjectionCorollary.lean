import Papers.AnytimePretraining.Lean.AnytimeProjectionRisk
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset Asymptotics
open scoped InnerProductSpace BigOperators NNReal ENNReal Topology

/-- Both limits in the order used in the paper. At every n the limiting quantity is
the limit of the actual finite-dimensional Gaussian prediction risks. The same
explicit upper rate holds as n grows, without assuming sum_i beta_i^2 is finite. -/
theorem projection_source_corollary (l β : ℕ→ℝ) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
    {a b τ A L B c d : ℝ} (ha : 1<a) (hab : a<b) (hb2 : b ≤ 2*a) (ht : 0<τ) (hA : 0<A) (hB : 0 ≤ B)
    (hc : 0<c) (hd : 0<d) (lo : ∀ i,A*((i+1:ℕ):ℝ)^(-a) ≤ l i) (up : ∀ i,l i ≤ L*((i+1:ℕ):ℝ)^(-a))
    (src : ∀ i,l i*(β i)^2 ≤ B*((i+1:ℕ):ℝ)^(-b)) (cap : τ*(∑' i,l i) ≤ 1/2)
    (energy : energyInf l (fun i=>β i^2) ≤ noise.variance)
    (s : ℕ→ℕ) (low : ∀ᶠ n : ℕ in atTop,c*(n:ℝ) ≤ s n) (high : ∀ᶠ n : ℕ in atTop,(s n:ℝ) ≤ d*n) :
    let γ:=gammaOpt a b
    let η:=powerRate τ γ
    let v:=noise.variance
    let I:=fun i=>β i^2
    let F:=fun n=>spectralRisk l I η v (s n) n
    let C:=rateConstant τ γ c d v (energyInf l I) B L a b
    (∀ n,0<s n → 1<n → Tendsto (projectionRisk l β η N v (s n) n) atTop (𝓝 (F n))) ∧
       (∀ᶠ n in atTop,0 ≤ F n ∧ F n ≤ C*sourceRate a b n) ∧ F =O[atTop] sourceRate a b := by
  let γ:=gammaOpt a b
  let η:=powerRate τ γ
  let v:=noise.variance
  let I:=fun i=>β i^2
  let F:=fun n=>spectralRisk l I η v (s n) n
  let C:=rateConstant τ γ c d v (energyInf l I) B L a b
  have ga:=gamma_range a b ha hab hb2
  have powers {p : ℝ} (h : 1<p):Summable (fun i : ℕ=>((i+1:ℕ):ℝ)^(-p)) :=
    (summable_nat_add_iff 1).mpr (Real.summable_nat_rpow.mpr (by linarith))
  have hl (i) : 0 ≤ l i:=(mul_nonneg hA.le (rpow_nonneg (Nat.cast_nonneg _) _)).trans (lo i)
  have trace := Summable.of_nonneg_of_le hl up ((powers ha).mul_left L)
  have initS := Summable.of_nonneg_of_le (fun i=>mul_nonneg (hl i) (sq_nonneg (β i))) src ((powers (ha.trans hab)).mul_left B)
  have in0:0 ≤ energyInf l I:=tsum_nonneg fun i=>mul_nonneg (hl i) (sq_nonneg _)
  have k:=eventual_sourceK ha (by linarith : 0<b) ht hA hc s low
  refine ⟨fun n hs hn=>projected_gaussian_limit l β noise ht ga.1 ga.2 hl trace initS cap energy hs hn,?_⟩
  have result : ∀ᶠ n : ℕ in atTop,0 ≤ F n ∧ F n ≤ C*sourceRate a b n := by
    filter_upwards [k,low,high] with n K loS hiS
    obtain ⟨hn,lg,hk,kl,ku,cut⟩:=K
    have hs : 0<s n:=by
      have q:0<(s n:ℝ):=(mul_pos hc (by exact_mod_cast (show 0<n by omega))).trans_le loS
      exact_mod_cast q
    have U:=power_risk l I ht ga.1 ga.2 noise.nonneg hl (fun _=>sq_nonneg _) trace initS cap energy
       ha (ha.trans hab) hB lo up src hs hn hk cut
    have V:=source_rate_bound (τ:=τ) (L:=L) ha hab hb2 hc hd noise.nonneg in0 hB hn lg loS hiS kl ku
    have pos (i):=(coordinate_envelopes l I ht ga.1 ga.2 noise.nonneg hl (fun _=>sq_nonneg _) trace initS cap energy hs (show 0<n by omega) i).1
    exact ⟨tsum_nonneg pos,U.trans V⟩
  refine ⟨result,isBigO_iff.mpr ⟨C,?_⟩⟩
  filter_upwards [result,eventually_gt_atTop 1] with n H hn
  change ‖F n‖ ≤ C*‖sourceRate a b n‖
  have non : 0 ≤ sourceRate a b n := mul_nonneg (rpow_nonneg (Nat.cast_nonneg _) _) (rpow_nonneg (log_pos (by exact_mod_cast hn : (1:ℝ)<n)).le _)
  simpa only [Real.norm_eq_abs,abs_of_nonneg H.1,abs_of_nonneg non] using H.2
end
end Recurrent.Anytime.Gaussian
