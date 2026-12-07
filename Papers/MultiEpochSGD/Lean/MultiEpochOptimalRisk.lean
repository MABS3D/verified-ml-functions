import Papers.MultiEpochSGD.Lean.MultiEpochShuffleRisk
import Mathlib.Analysis.SpecialFunctions.Exp
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology
/-- G.10. A uniform relative envelope need only hold at the two moving minimizers. -/
theorem transfer_min {a b c d ε : ℝ} (hε : ε<1) (best : b ≤ a) (model : c ≤ d)
    (lo : (1-ε)*d ≤ b) (hi : a ≤ (1+ε)*c) (en : 0 ≤ ε) (bp : 0<b) :
    1 ≤ a/b ∧ a/b ≤ (1+ε)/(1-ε) := by
  constructor
  · exact (one_le_div bp).mpr best
  · apply (div_le_div_iff₀ bp (by linarith)).mpr
    have H:=mul_le_mul_of_nonneg_left model (show 0 ≤ 1+ε by linarith)
    have A:=mul_le_mul_of_nonneg_right (hi.trans H) (show 0 ≤ 1-ε by linarith)
    have B:=mul_le_mul_of_nonneg_left lo (show 0 ≤ 1+ε by linarith)
    nlinarith only [A,B]

theorem G10 {R M : ℕ→ℝ→ℝ} {a b ε : ℕ→ℝ} {Γ : ℕ→Set ℝ}
    (hε : Tendsto ε atTop (𝓝 0)) (en : ∀ t,0 ≤ ε t)
    (feas : ∀ t,a t∈Γ t ∧ b t∈Γ t) (opt : ∀ t x,x∈Γ t→M t (a t) ≤ M t x ∧ R t (b t) ≤ R t x)
    (pos : ∀ t,0<R t (b t)) (unif : ∀ᶠ t in atTop,∀ x∈Γ t,(1-ε t)*M t x ≤ R t x ∧ R t x ≤ (1+ε t)*M t x) :
    Tendsto (fun t=>R t (a t)/R t (b t)) atTop (𝓝 1) := by
  have E := hε.eventually_lt_const (by norm_num : (0:ℝ)<1)
  have lim : Tendsto (fun t=>(1+ε t)/(1-ε t)) atTop (𝓝 1) := by
    have A : Tendsto (fun t=>1+ε t) atTop (𝓝 (1+0:ℝ)) := tendsto_const_nhds.add hε
    have B : Tendsto (fun t=>1-ε t) atTop (𝓝 (1-0:ℝ)) := tendsto_const_nhds.sub hε
    have W:=A.div B (by norm_num : (1:ℝ)-0≠0)
    simpa [Pi.div_def] using W
  have H : ∀ᶠ t in atTop, 1 ≤ R t (a t)/R t (b t) ∧ R t (a t)/R t (b t) ≤ (1+ε t)/(1-ε t) := by
    filter_upwards [E,unif] with t ht hu
    exact transfer_min ht (opt t _ (feas t).1).2 (opt t _ (feas t).2).1
      (hu _ (feas t).2).1 (hu _ (feas t).1).2 (en t) (pos t)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds lim (H.mono fun _ v=>v.1) (H.mono fun _ v=>v.2)

/-- The quadratic remainder controls the exponential approximation uniformly at every time. -/
theorem log_sandwich {u : ℝ} (_h0 : 0 ≤ u) (hh : u ≤ 1/2) :
    -2*u^2 ≤ log (1-u)+u ∧ log (1-u)+u ≤ 0 := by
  have D : 0<1-u:=by linarith
  have B:=log_le_sub_one_of_pos (inv_pos.mpr D)
  rw [log_inv] at B
  have H : (1-u)⁻¹ ≤ 1+u+2*u^2 := by
    rw [←one_div,div_le_iff₀ D];nlinarith only [mul_nonneg (sq_nonneg u) (show 0 ≤ 1-2*u by linarith)]
  constructor <;> linarith [log_le_sub_one_of_pos D]
def scaledPower (η : ℕ→ℝ) (l m : ℝ) (t : ℕ) := (1-η t*l)^(2*t)*exp (2*m*((t:ℝ)*η t))
theorem base_limit {η : ℕ→ℝ} {l : ℝ} (hl : 0 ≤ l) (he : ∀ t,0 ≤ η t) (zero : Tendsto η atTop (𝓝 0))
    (small : Tendsto (fun t : ℕ=>(t:ℝ)*(η t)^2) atTop (𝓝 0)) :
    Tendsto (scaledPower η l l) atTop (𝓝 1) := by
  have A : Tendsto (fun t=>η t*l) atTop (𝓝 0) := by simpa using zero.mul_const l
  have E:=A.eventually_lt_const (by norm_num : (0:ℝ)<1/2)
  let r:=fun t : ℕ=>2*(t:ℝ)*(log (1-η t*l)+η t*l)
  have lo : Tendsto (fun t : ℕ=>(-4*l^2)*((t:ℝ)*(η t)^2)) atTop (𝓝 0) := by simpa only [mul_zero] using small.const_mul (-4*l^2)
  have L : Tendsto r atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' lo tendsto_const_nhds
    · filter_upwards [E] with t ht
      have B:=mul_le_mul_of_nonneg_left (log_sandwich (mul_nonneg (he _) hl) ht.le).1 (show 0 ≤ 2*(t:ℝ) by positivity)
      dsimp [r];nlinarith only [B]
    · filter_upwards [E] with t ht
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (log_sandwich (mul_nonneg (he _) hl) ht.le).2
  have K : Tendsto (fun t=>exp (r t)) atTop (𝓝 1) := by simpa [Function.comp_def] using (Real.continuous_exp.tendsto 0).comp L
  apply K.congr'
  filter_upwards [E] with t ht
  have D:0<1-η t*l:=by linarith
  unfold scaledPower
  rw [←exp_log D,←exp_nat_mul,←exp_add]
  congr 1
  dsimp [r];push_cast;ring_nf

theorem mode_limit {η : ℕ→ℝ} {l m : ℝ} (hm : 0 ≤ m) (hl : m ≤ l) (he : ∀ t,0 ≤ η t)
    (zero : Tendsto η atTop (𝓝 0)) (grow : Tendsto (fun t : ℕ=>(t:ℝ)*η t) atTop atTop)
    (small : Tendsto (fun t : ℕ=>(t:ℝ)*(η t)^2) atTop (𝓝 0)) :
    Tendsto (scaledPower η l m) atTop (𝓝 (if l=m then 1 else 0)) := by
  have A:=base_limit (hm.trans hl) he zero small
  by_cases eq : l=m
  · subst l;simpa using A
  · rw [if_neg eq]
    have H:=tendsto_exp_neg_atTop_nhds_zero.comp (grow.const_mul_atTop (show 0<2*(l-m) by
      have := lt_of_le_of_ne hl (Ne.symm eq);linarith))
    have L:=A.mul H
    rw [mul_zero] at L
    apply L.congr
    intro t;dsimp [scaledPower];rw [mul_assoc,←exp_add];congr 2;ring

/-- Additive normalized version of G.4, valid even when the initial error has
zero projection on all minimum eigendirections. -/
theorem G4 {d : ℕ} (lam w : Fin d→ℝ) {m : ℝ} {η : ℕ→ℝ} (hm : 0 ≤ m) (hl : ∀ i,m ≤ lam i)
    (he : ∀ t,0 ≤ η t) (zero : Tendsto η atTop (𝓝 0)) (grow : Tendsto (fun t : ℕ=>(t:ℝ)*η t) atTop atTop)
    (small : Tendsto (fun t : ℕ=>(t:ℝ)*(η t)^2) atTop (𝓝 0)) :
    Tendsto (fun t=>∑ i,w i*scaledPower η (lam i) m t) atTop (𝓝 (∑ i,if lam i=m then w i else 0)) := by
  apply tendsto_finsetSum
  intro i _
  simpa only [mul_ite,mul_one,mul_zero] using (mode_limit hm (hl i) he zero grow small).const_mul (w i)

end
end Recurrent.MultiEpoch
