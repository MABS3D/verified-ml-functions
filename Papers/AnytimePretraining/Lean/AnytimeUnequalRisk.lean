import Papers.AnytimePretraining.Lean.AnytimeUnequalWindow
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology
theorem coordinate_envelopes (l init : ℕ→ℝ) {τ γ s : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hs : 0 ≤ s) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hL : Summable l) (hI : Summable (fun i=>l i*init i)) (hcap : τ*(∑' i,l i) ≤ 1/2)
    (hinit : energyInf l init ≤ s) {burn N : ℕ} (hburn : 0<burn) (hn : 0<N) (i : ℕ) :
    let a:=decay (l i) (powerRate τ γ)
    let m:=fun t=>stepsInf l init (powerRate τ γ) s t i
    let R:=crossRisk a m (l i) burn N
    0 ≤ R ∧
    (burnHead (l i) τ γ burn N → R ≤ (l i*init i/(N:ℝ)+(7*s)*headVariance γ burn N)/2) ∧
    R ≤ (l i*init i+(7*s)*(l i)^2*tailVariance τ γ burn N)/2 := by
  let η:=powerRate τ γ
  let m:=fun t=>stepsInf l init η s t i
  have B : l i ≤ ∑' j,l j := by simpa using hL.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
  have stab : τ*l i ≤ 1 := by linarith [mul_le_mul_of_nonneg_left B hτ.le]
  have ha:=rate_stable hτ.le hg.le (hl i) stab
  have rates (n) : 0 ≤ η n ∧ η n ≤ τ := by
    refine ⟨mul_nonneg hτ.le (rpow_nonneg (Nat.cast_nonneg _) _),?_⟩
    simpa [η,powerRate] using rate_anti hτ.le hg.le (Nat.zero_le n)
  have v0 : 0 ≤ 7*s := by positivity
  have A:=averaged_decomposition (l i) (7*s) η m burn N hn (hl i) ha (fun t _=>by
    simpa [m,η,decay,mul_comm (l i)] using one_step_upper l init η τ s hl hi hs hτ.le hL hI hcap rates hinit t i)
  have V:=unequal_variance hτ hg.le hh (hl i) stab hburn hn
  have m0 : m 0=init i := rfl
  rw [m0] at A
  constructor
  · apply mul_nonneg (div_nonneg (hl i) (by positivity))
    apply sum_nonneg;intro t _;apply sum_nonneg;intro j _
    exact mul_nonneg (stepsInf_nonneg l init η s hl hi hs _ i) (impulse_bounds _ ha _ _).1
  · constructor
    · intro cut;refine A.trans ?_
      have b:=unequal_bias hτ hg.le (hl i) stab hburn hn cut
      have z:=mul_le_mul_of_nonneg_left b (mul_nonneg (hl i) (hi i))
      change _ ≤ (l i*init i / _ + _)/2
      dsimp only [η]
      rw [mul_one_div] at z
      exact div_le_div_of_nonneg_right (add_le_add z (mul_le_mul_of_nonneg_left V.1 v0)) (by norm_num)

    · refine A.trans ?_
      obtain ⟨_,h1⟩:=mean_bounds _ ha burn N 0 hn
      have h0:=(mean_bounds _ ha burn N 0 hn).1
      have b : (massMean (decay (l i) η) burn N 0)^2 ≤ 1 := (sq_le_one_iff₀ h0).mpr h1
      dsimp only [η] at b ⊢
      nlinarith only [mul_le_mul_of_nonneg_left b (mul_nonneg (hl i) (hi i)),mul_le_mul_of_nonneg_left V.2 v0]

theorem unequal_coordinate (l init : ℕ→ℝ) {τ γ s : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hs : 0 ≤ s) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hL : Summable l) (hI : Summable (fun i=>l i*init i)) (hcap : τ*(∑' i,l i) ≤ 1/2)
    (hinit : energyInf l init ≤ s) {burn N : ℕ} (hburn : 0<burn) (hn : 0<N) (i : ℕ) :
    let a:=decay (l i) (powerRate τ γ)
    let m:=fun t=>stepsInf l init (powerRate τ γ) s t i
    0 ≤ crossRisk a m (l i) burn N ∧ crossRisk a m (l i) burn N ≤ burnBound (l i) (init i) τ γ (7*s) burn N := by
  have E:=coordinate_envelopes l init hτ hg hh hs hl hi hL hI hcap hinit hburn hn i
  refine ⟨E.1,?_⟩
  unfold burnBound
  split_ifs with h
  · exact E.2.1 h
  · exact E.2.2

theorem finite_burn_head (l : ℕ→ℝ) (hL : Summable l) {τ γ : ℝ} {burn N : ℕ} (hn : 1<N) :
    Set.Finite {i | burnHead (l i) τ γ burn N} := by
  have h : Tendsto (fun i=>τ*l i*(burn:ℝ)^(1-γ)) atTop (𝓝 0) := by
    simpa using ((tendsto_const_nhds (x:=τ)).mul hL.tendsto_atTop_zero).mul_const ((burn:ℝ)^(1-γ))
  have E := h.eventually_lt_const (Real.log_pos (by exact_mod_cast hn : (1:ℝ)<N))
  obtain ⟨k,hk⟩:=eventually_atTop.1 E
  exact (Finset.range k).finite_toSet.subset (fun i hi=>Finset.mem_range.mpr (by
    by_contra hb;exact (hk i (by omega)).not_ge hi))

theorem unequal_countable (l init : ℕ→ℝ) {τ γ s : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hs : 0 ≤ s) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hL : Summable l) (hI : Summable (fun i=>l i*init i)) (hcap : τ*(∑' i,l i) ≤ 1/2)
    (hinit : energyInf l init ≤ s) {burn N : ℕ} (hburn : 0<burn) (hn : 1<N) :
    let R:=fun i=>crossRisk (decay (l i) (powerRate τ γ)) (fun t=>stepsInf l init (powerRate τ γ) s t i) (l i) burn N
    let B:=fun i=>burnBound (l i) (init i) τ γ (7*s) burn N
    Summable R ∧ Summable B ∧ (∑' i,R i) ≤ ∑' i,B i := by
  dsimp only
  let f:=fun i=>burnBound (l i) (init i) τ γ (7*s) burn N
  let k:=(7*s)*tailVariance τ γ burn N
  let tail:=fun i=>(l i*init i+k*(l i)^2)/2
  have sq : Summable (fun i=>(l i)^2) := by
    apply Summable.of_nonneg_of_le (fun i=>sq_nonneg (l i)) _ (hL.mul_left (∑' j,l j))
    intro i
    have H : l i ≤ ∑' j,l j := by simpa using hL.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
    nlinarith only [mul_le_mul_of_nonneg_right H (hl i)]
  have ts : Summable tail := (hI.add (sq.mul_left k)).div_const 2
  have delta : Summable (fun i=>f i-tail i) := by
    apply summable_of_hasFiniteSupport
    apply (finite_burn_head l hL (τ:=τ) (γ:=γ) (burn:=burn) hn).subset
    intro i hi
    by_contra hh'
    apply hi
    change ¬burnHead (l i) τ γ burn N at hh'
    simp only [f,burnBound,if_neg hh',tail,k];ring
  have fs : Summable f := by simpa only [sub_add_cancel] using delta.add ts
  have C:=unequal_coordinate l init hτ hg hh hs hl hi hL hI hcap hinit hburn (show 0<N by omega)
  have rs:=Summable.of_nonneg_of_le (fun i=>(C i).1) (fun i=>(C i).2) fs
  exact ⟨rs,fs,rs.tsum_le_tsum (fun i=>(C i).2) fs⟩
end
end Recurrent.Anytime
