import Papers.AnytimePretraining.Lean.AnytimeRateTheorem
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators Topology
open Finset Real Filter
def headTest (l τ γ : ℝ) (N : ℕ) := log N ≤ τ*l*(N:ℝ)^(1-γ)
noncomputable instance (l τ γ : ℝ) (N : ℕ) : Decidable (headTest l τ γ N) := Classical.propDecidable _
def coordBound (l m τ γ v : ℝ) (N : ℕ) :=
  if headTest l τ γ N then (l*m/(N:ℝ)+v*((4*powerConst (2*γ) N+32)/(N:ℝ)))/2
  else (l*m+v*(2*l^2*τ^2*powerConst (2*γ) N*(N:ℝ)^(1-2*γ)))/2

theorem coordinate_risk (l init : ℕ→ℝ) {τ γ s : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hs : 0 ≤ s) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hL : Summable l) (hI : Summable (fun i=>l i*init i)) (hcap : τ*(∑' i,l i) ≤ 1/2)
    (hinit : energyInf l init ≤ s) {N : ℕ} (hn : 0<N) (i : ℕ) :
    let a:=decay (l i) (powerRate τ γ)
    let m:=fun t=>stepsInf l init (powerRate τ γ) s t i
    0 ≤ crossRisk a m (l i) N N ∧ crossRisk a m (l i) N N ≤ coordBound (l i) (init i) τ γ (7*s) N := by
  let η:=powerRate τ γ
  let m:=fun t=>stepsInf l init η s t i
  have B : l i ≤ ∑' j,l j := by simpa using hL.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
  have stab : τ*l i ≤ 1 := by linarith [mul_le_mul_of_nonneg_left B hτ.le]
  have ha:=rate_stable hτ.le hg.le (hl i) stab
  have rates (n) : 0 ≤ η n ∧ η n ≤ τ := by
    refine ⟨mul_nonneg hτ.le (rpow_nonneg (Nat.cast_nonneg _) _),?_⟩
    simpa [η,powerRate] using rate_anti hτ.le hg.le (Nat.zero_le n)
  have v0 : 0 ≤ 7*s := by positivity
  have A:=averaged_decomposition (l i) (7*s) η m N N hn (hl i) ha (fun t _=>by
    simpa [m,η,decay,mul_comm (l i)] using one_step_upper l init η τ s hl hi hs hτ.le hL hI hcap rates hinit t i)
  have V:=power_variance hτ hg.le hh (hl i) stab hn
  have m0 : m 0=init i := rfl
  rw [m0] at A
  constructor
  · apply mul_nonneg (div_nonneg (hl i) (by positivity))
    apply sum_nonneg;intro t _;apply sum_nonneg;intro j _
    exact mul_nonneg (stepsInf_nonneg l init η s hl hi hs _ i) (impulse_bounds _ ha _ _).1
  · refine A.trans ?_
    unfold coordBound;split_ifs with cut
    · have b:=power_bias hτ hg.le (hl i) stab hn cut
      have z:=mul_le_mul_of_nonneg_left b (mul_nonneg (hl i) (hi i))
      change _ ≤ (l i*init i / _ + _)/2
      dsimp only [η]
      rw [mul_one_div] at z
      exact div_le_div_of_nonneg_right (add_le_add z (mul_le_mul_of_nonneg_left V.1 v0)) (by norm_num)

    · obtain ⟨_,h1⟩:=mean_bounds _ ha N N 0 hn
      have h0:=(mean_bounds _ ha N N 0 hn).1
      have b : (massMean (decay (l i) η) N N 0)^2 ≤ 1 := (sq_le_one_iff₀ h0).mpr h1
      dsimp only [η] at b ⊢
      nlinarith only [mul_le_mul_of_nonneg_left b (mul_nonneg (hl i) (hi i)),mul_le_mul_of_nonneg_left V.2 v0]

theorem finite_head (l : ℕ→ℝ) (hL : Summable l) {τ γ : ℝ} {N : ℕ} (hn : 1<N) :
    Set.Finite {i | headTest (l i) τ γ N} := by
  have h : Tendsto (fun i=>τ*l i*(N:ℝ)^(1-γ)) atTop (𝓝 0) := by
    simpa using ((tendsto_const_nhds (x:=τ)).mul hL.tendsto_atTop_zero).mul_const ((N:ℝ)^(1-γ))
  have E := h.eventually_lt_const (Real.log_pos (by exact_mod_cast hn : (1:ℝ)<N))
  obtain ⟨k,hk⟩:=eventually_atTop.1 E
  exact (Finset.range k).finite_toSet.subset (fun i hi=>Finset.mem_range.mpr (by
    by_contra hb;exact (hk i (by omega)).not_ge hi))

/-- Theorem 1 for an equally long burn-in and averaging window. The countable head
is finite, the tail and the real cross-risk series converge; constants are explicit. -/
theorem countable_risk (l init : ℕ→ℝ) {τ γ s : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hs : 0 ≤ s) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hL : Summable l) (hI : Summable (fun i=>l i*init i)) (hcap : τ*(∑' i,l i) ≤ 1/2)
    (hinit : energyInf l init ≤ s) {N : ℕ} (hn : 1<N) :
    let R:=fun i=>crossRisk (decay (l i) (powerRate τ γ)) (fun t=>stepsInf l init (powerRate τ γ) s t i) (l i) N N
    let B:=fun i=>coordBound (l i) (init i) τ γ (7*s) N
    Summable R ∧ Summable B ∧ (∑' i,R i) ≤ ∑' i,B i := by
  dsimp only
  let f:=fun i=>coordBound (l i) (init i) τ γ (7*s) N
  let k:=(7*s)*2*τ^2*powerConst (2*γ) N*(N:ℝ)^(1-2*γ)
  let tail:=fun i=>(l i*init i+k*(l i)^2)/2
  have sq : Summable (fun i=>(l i)^2) := by
    apply Summable.of_nonneg_of_le (fun i=>sq_nonneg (l i)) _ (hL.mul_left (∑' j,l j))
    intro i
    have H : l i ≤ ∑' j,l j := by simpa using hL.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
    nlinarith only [mul_le_mul_of_nonneg_right H (hl i)]
  have ts : Summable tail := (hI.add (sq.mul_left k)).div_const 2
  have delta : Summable (fun i=>f i-tail i) := by
    apply summable_of_hasFiniteSupport
    apply (finite_head l hL (τ:=τ) (γ:=γ) hn).subset
    intro i hi
    by_contra hh'
    apply hi
    change ¬headTest (l i) τ γ N at hh'
    simp only [f,coordBound,if_neg hh',tail,k];ring
  have fs : Summable f := by simpa only [sub_add_cancel] using delta.add ts
  have C:=coordinate_risk l init hτ hg hh hs hl hi hL hI hcap hinit (show 0<N by omega)
  have rs:=Summable.of_nonneg_of_le (fun i=>(C i).1) (fun i=>(C i).2) fs
  exact ⟨rs,fs,rs.tsum_le_tsum (fun i=>(C i).2) fs⟩
end
end Recurrent.Anytime
