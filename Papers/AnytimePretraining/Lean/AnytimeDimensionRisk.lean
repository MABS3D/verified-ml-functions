import Papers.AnytimePretraining.Lean.AnytimeDimensionLimit
namespace Recurrent.Anytime
noncomputable section
open Real Filter Finset
open scoped BigOperators Topology

def spectralRisk (l init η : ℕ→ℝ) (v : ℝ) (s n : ℕ) :=
  ∑' i,crossRisk (decay (l i) η) (fun t=>stepsInf l init η v t i) (l i) s n

theorem crossRisk_cont (a : ℕ→ℝ) (l : ℝ) (s n : ℕ) (f : ℕ→ℕ→ℝ) (m : ℕ→ℝ)
    (conv : ∀ t,Tendsto (fun d=>f d t) atTop (𝓝 (m t))) :
    Tendsto (fun d=>crossRisk a (f d) l s n) atTop (𝓝 (crossRisk a m l s n)) := by
  apply Tendsto.const_mul
  apply tendsto_finsetSum;intro j _
  apply tendsto_finsetSum;intro k _
  exact (conv (min j k)).mul_const (impulse a (min j k) (max j k))

theorem crossRisk_mono (a : ℕ→ℝ) (ha : ∀ t,0 ≤ a t ∧ a t ≤ 1) {l : ℝ} (hl : 0 ≤ l) (s n : ℕ)
    (f m : ℕ→ℝ) (H : ∀ t,f t ≤ m t) : crossRisk a f l s n ≤ crossRisk a m l s n := by
  apply mul_le_mul_of_nonneg_left _ (div_nonneg hl (by positivity))
  apply sum_le_sum;intro j _;apply sum_le_sum;intro k _
  exact mul_le_mul_of_nonneg_right (H _) (impulse_bounds a ha _ _).1

/-- At every finite training horizon the excess risk of successively larger projections
converges. This only uses a finite *weighted* initial energy. The unweighted signal
is not required to be square summable. -/
theorem finite_dimensional_limit (l init : ℕ→ℝ) {τ γ v : ℝ} (ht : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hv : 0 ≤ v) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i) (tr : Summable l) (en : Summable (fun i=>l i*init i))
    (cap : τ*(∑' i,l i) ≤ 1/2) (ini : energyInf l init ≤ v) {s n : ℕ} (hs : 0<s) (hn : 1<n) :
    Tendsto (fun d=>spectralRisk (trunc d l) (trunc d init) (powerRate τ γ) v s n) atTop
      (𝓝 (spectralRisk l init (powerRate τ γ) v s n)) := by
  let η:=powerRate τ γ
  let R:=fun i=>crossRisk (decay (l i) η) (fun t=>stepsInf l init η v t i) (l i) s n
  let F:=fun d i=>crossRisk (decay (trunc d l i) η) (fun t=>truncStep l init η v d t i) (trunc d l i) s n
  have rates (j) : 0 ≤ η j ∧ η j ≤ τ:=by
    refine ⟨mul_nonneg ht.le (rpow_nonneg (Nat.cast_nonneg _) _),?_⟩
    simpa [η,powerRate] using rate_anti ht.le hg.le (Nat.zero_le j)
  have summ (t) := (uniform_moment_infinite l init η τ v hl hi hv ht.le tr en cap rates t).1
  have coord (t) := (dimension_limit l init η hl hi hv summ t).1
  have sr : Summable R := (unequal_countable l init ht hg hh hv hl hi tr en cap ini hs hn).1
  have rp (i) : 0 ≤ R i := (coordinate_envelopes l init ht hg hh hv hl hi tr en cap ini hs (by omega) i).1
  have stable (i) := rate_stable ht.le hg.le (hl i) (show τ*l i ≤ 1 by
    have H:l i ≤ ∑' j,l j:=by simpa using tr.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
    linarith [mul_le_mul_of_nonneg_left H ht.le])
  have conv (i) : Tendsto (fun d=>F d i) atTop (𝓝 (R i)) := by
    have H:=crossRisk_cont (decay (l i) η) (l i) s n (fun d t=>truncStep l init η v d t i)
      (fun t=>stepsInf l init η v t i) (fun t=>coord t i)
    refine H.congr' ((eventually_gt_atTop i).mono (fun d hi=>?_))
    dsimp only [F];rw [show trunc d l i=l i from if_pos hi]
  have dom (d i) : ‖F d i‖ ≤ R i := by
    by_cases h : i<d
    · have eq:trunc d l i=l i:=if_pos h
      dsimp only [F];rw [eq]
      have non : 0 ≤ crossRisk (decay (l i) η) (fun t=>truncStep l init η v d t i) (l i) s n := by
        apply mul_nonneg (div_nonneg (hl i) (by positivity));apply sum_nonneg;intro j _;apply sum_nonneg;intro k _
        exact mul_nonneg (stepsInf_nonneg _ _ _ _ (trunc_pos hl d) (trunc_pos hi d) hv _ _) (impulse_bounds _ (stable i) _ _).1
      rw [Real.norm_of_nonneg non]
      exact crossRisk_mono _ (stable i) (hl i) s n _ _ fun t=>(trunc_dom l init η hl hi hv summ d t).1 i
    · simpa [F,trunc,h,crossRisk] using rp i
  exact tendsto_tsum_of_dominated_convergence sr conv (Eventually.of_forall dom)
end
end Recurrent.Anytime
