import Papers.AnytimePretraining.Lean.AnytimeRateScaling
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset Asymptotics
open scoped InnerProductSpace BigOperators NNReal ENNReal Topology
namespace Spectrum
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)

def onlineExcess (P : Measure E) (N : Measure ℝ) (w : E) (rate : ℕ→ℝ) (v : ℝ) (s n : ℕ) :=
  (∫ p,predictionRisk P N (average s n p) ∂(pathLaw (P.prod N) rate w (s+n-1)))-v/2

include center
/-- Upper-rate assertion of Corollary 1, for an actual online Gaussian regression
with a Hilbert-space target. The two hidden constants in s=Theta(n) are hypotheses.
Two-sided capacity and just an upper source condition are sufficient. -/
theorem source_corollary (w : E) {a b τ A L B c d : ℝ} (ha : 1<a) (hab : a<b) (hb2 : b ≤ 2*a)
    (ht : 0<τ) (hA : 0<A) (hB : 0 ≤ B) (hc : 0<c) (hd : 0<d)
    (lo : ∀ i,A*((i+1:ℕ):ℝ)^(-a) ≤ D.lam i) (up : ∀ i,D.lam i ≤ L*((i+1:ℕ):ℝ)^(-a))
    (src : ∀ i,D.lam i*(proj (D.basis i) w)^2 ≤ B*((i+1:ℕ):ℝ)^(-b))
    (cap : τ*(∑' i,D.lam i) ≤ 1/2) (energy : cov P w w ≤ noise.variance)
    (burn : ℕ→ℕ) (low : ∀ᶠ n : ℕ in atTop,c*(n:ℝ) ≤ burn n) (high : ∀ᶠ n : ℕ in atTop,(burn n:ℝ) ≤ d*n) :
    let γ:=gammaOpt a b
    let F:=fun n=>onlineExcess P N w (powerRate τ γ) noise.variance (burn n) n
    let C:=rateConstant τ γ c d noise.variance (cov P w w) B L a b
    (∀ᶠ n in atTop,0 ≤ F n ∧ F n ≤ C*sourceRate a b n) ∧ F =O[atTop] sourceRate a b := by
  let γ:=gammaOpt a b
  let η:=powerRate τ γ
  let v:=noise.variance
  let init:=fun i=>proj (D.basis i) w^2
  let F:=fun n=>onlineExcess P N w η v (burn n) n
  let C:=rateConstant τ γ c d v (cov P w w) B L a b
  have ga:=gamma_range a b ha hab hb2
  have p:Summable (fun i : ℕ=>((i+1:ℕ):ℝ)^(-a)) :=
    (summable_nat_add_iff 1).mpr (Real.summable_nat_rpow.mpr (by linarith))
  have trace : Summable D.lam := Summable.of_nonneg_of_le D.nonneg up (p.mul_left L)
  have initS : Summable (fun i=>D.lam i*init i):=(D.spec_sum w).summable
  have initE : energyInf D.lam init=cov P w w:=(D.spec_sum w).tsum_eq
  have in0:0 ≤ cov P w w:=by rw [←initE];exact tsum_nonneg fun i=>mul_nonneg (D.nonneg i) (sq_nonneg _)
  have k:=eventual_sourceK ha (by linarith : 0<b) ht hA hc burn low
  have Bnd : ∀ᶠ n : ℕ in atTop,0 ≤ F n ∧ F n ≤ C*sourceRate a b n := by
    filter_upwards [k,low,high] with n K loS hiS
    obtain ⟨hn,lg,hk,kl,ku,cut⟩:=K
    have hg : 0<burn n:=by
      have z:0<(burn n:ℝ):=(mul_pos hc (by exact_mod_cast (show 0<n by omega))).trans_le loS
      exact_mod_cast z
    have idf:=(D.online_unequal_bound center noise w ht ga.1 ga.2 trace cap energy hg hn).1
    have small:=power_risk D.lam init ht ga.1 ga.2 noise.nonneg D.nonneg (fun _=>sq_nonneg _) trace initS cap (initE.le.trans energy)
         ha (ha.trans hab) hB lo up src hg hn hk cut
    have step:=source_rate_bound (τ:=τ) (L:=L) ha hab hb2 hc hd noise.nonneg in0 hB hn lg loS hiS kl ku
    rw [initE] at small
    have hn0:0<n:=by omega
    have nn (i):=(coordinate_envelopes D.lam init ht ga.1 ga.2 noise.nonneg D.nonneg (fun _=>sq_nonneg _) trace initS cap (initE.le.trans energy) hg hn0 i).1
    exact ⟨idf.ge.trans' (tsum_nonneg nn),idf.le.trans (small.trans step)⟩
  refine ⟨Bnd,isBigO_iff.mpr ⟨C,?_⟩⟩
  filter_upwards [Bnd,eventually_gt_atTop 1] with n h hn
  have sp : 0 ≤ sourceRate a b n := mul_nonneg (rpow_nonneg (Nat.cast_nonneg _) _) (rpow_nonneg (log_pos (by exact_mod_cast hn : (1:ℝ)<n)).le _)
  change ‖F n‖ ≤ C*‖sourceRate a b n‖
  simpa only [Real.norm_eq_abs,abs_of_nonneg h.1,abs_of_nonneg sp] using h.2
end Spectrum
end
end Recurrent.Anytime.Gaussian
