import Papers.MIR.Lean.MIRValidation
namespace Recurrent.MIR
noncomputable section
open Real Filter
open scoped BigOperators Topology
def tCapacity (ρ m : ℝ) := ρ/(m+ρ)
def ridgeCoord (ρ t e μ : ℝ) := t*μ/(ρ+t*e)
def modesRisk {d : ℕ} (e μ b : Fin d→ℝ) := 1+∑ j,(e j*(b j)^2-2*μ j*b j)
theorem kernel_decreasing {κ x y : ℝ} (hk : 0<κ) (hx : 0 ≤ x) (hxy : x<y) :
    gainKernel y κ < gainKernel x κ := by
  have inv1 : 1/(1+y)<1/(1+x) := one_div_lt_one_div_of_lt (by linarith) (by linarith)
  have inv2 : 1/(1+y+κ)<1/(1+x+κ) := one_div_lt_one_div_of_lt (by linarith) (by linarith)
  have diff {z : ℝ} (hz : 0 ≤ z) : gainKernel z κ=κ*((1/(1+z))*(1/(1+z+κ)))*(1/(1+z)+1/(1+z+κ)) := by
    unfold gainKernel;field_simp;ring
  rw [diff (hx.trans hxy.le),diff hx]
  have hy : 0<y := hx.trans_lt hxy
  have A:=mul_lt_mul_of_pos_right inv1 (by positivity : 0<1/(1+y+κ))
  have B:=mul_lt_mul_of_pos_left inv2 (by positivity : 0<1/(1+x))
  exact (mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left (A.trans B) hk) (by positivity)).trans (mul_lt_mul_of_pos_left (add_lt_add inv1 inv2) (by positivity))

theorem one_mode_difference {ρ t β e μ : ℝ} (hr : 0<ρ) (ht : 0 ≤ t) (hb : 0<β) (he : 0 ≤ e)
    (null : e=0→μ=0) :
    (e*(ridgeCoord ρ t e μ)^2-2*μ*ridgeCoord ρ t e μ)-
      (e*(ridgeCoord ρ (t+β) e μ)^2-2*μ*ridgeCoord ρ (t+β) e μ)=keyGain e μ ρ β t := by
  rcases he.eq_or_lt with he|he
  · have hm:=null he.symm;simp [he.symm,hm,ridgeCoord,keyGain]
  · have h1 : 0<ρ+t*e := by positivity
    have h2 : 0<ρ+(t+β)*e := by positivity
    have h3 : 0<1+t*e/ρ := by positivity
    have h4 : 0<1+t*e/ρ+β*e/ρ := by positivity
    unfold ridgeCoord keyGain gainKernel;field_simp [hr.ne',he.ne',h1.ne',h2.ne',h3.ne',h4.ne'];ring
theorem risk_difference {d : ℕ} (e μ : Fin d→ℝ) {ρ β t : ℝ} (hr : 0<ρ) (ht : 0 ≤ t) (hb : 0<β)
    (he : ∀ i,0 ≤ e i) (null : ∀ i,e i=0→μ i=0) :
    modesRisk e μ (fun i=>ridgeCoord ρ t (e i) (μ i))-modesRisk e μ (fun i=>ridgeCoord ρ (t+β) (e i) (μ i))=
    ∑ i,keyGain (e i) (μ i) ρ β t := by
  unfold modesRisk;rw [add_sub_add_left_eq_sub,←Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _=>one_mode_difference hr ht hb (he i) (null i)

theorem capacity_increases_gain {d : ℕ} (e μ : Fin d→ℝ) {ρ β w : ℝ} (hr : 0<ρ) (hb : 0<β) (hw : 0<w)
    (he : ∀ j,0 ≤ e j) (null : ∀ i,e i=0→μ i=0) (signal : ∃ i,μ i≠0) :
    StrictMono (fun m : ℕ=>∑ j,keyGain (e j) (μ j) ρ β (tCapacity w m)) := by
  intro m n hmn
  have T : tCapacity w n < tCapacity w m := div_lt_div_of_pos_left hw (by positivity) (by
    have H : (m:ℝ)<(n:ℝ) := by exact_mod_cast hmn
    linarith)
  have good (j) (hp : 0<e j) : gainKernel (tCapacity w m*e j/ρ) (β*e j/ρ)<gainKernel (tCapacity w n*e j/ρ) (β*e j/ρ) :=
    kernel_decreasing (by positivity) (by unfold tCapacity;positivity) (div_lt_div_of_pos_right (mul_lt_mul_of_pos_right T hp) hr)
  obtain ⟨i,hi⟩:=signal
  have ei : 0<e i := (he i).lt_of_ne (fun h=>hi (null i h.symm))
  apply Finset.sum_lt_sum
  · intro j _;rcases (he j).eq_or_lt with hj|hj
    · simp [keyGain,hj.symm]
    · exact mul_le_mul_of_nonneg_left (good j hj).le (by positivity)
  · exact ⟨i,Finset.mem_univ _,mul_lt_mul_of_pos_left (good i ei) (div_pos (sq_pos_of_ne_zero hi) ei)⟩

theorem limit_gain {d : ℕ} (e μ : Fin d→ℝ) {ρ β w : ℝ} (hr : 0<ρ) (hb : 0<β)
    (he : ∀ j,0 ≤ e j) (null : ∀ i,e i=0→μ i=0) (signal : ∃ i,μ i≠0) :
    let L:=∑ i,let κ:=β*e i/ρ;(μ i)^2/e i*(κ*(κ+2)/(1+κ)^2)
    0<L ∧ Tendsto (fun m : ℕ=>∑ j,keyGain (e j) (μ j) ρ β (tCapacity w m)) atTop (𝓝 L) := by
  dsimp only
  obtain ⟨j,hj⟩:=signal
  have ej : 0<e j := (he j).lt_of_ne (fun h=>hj (null j h.symm))
  constructor
  · apply Finset.sum_pos'
    · intro i _;have := he i;positivity
    · exact ⟨j,Finset.mem_univ _,mul_pos (div_pos (sq_pos_of_ne_zero hj) ej) (by positivity)⟩
  · apply tendsto_finsetSum;intro i _
    have ht : Tendsto (fun m : ℕ=>tCapacity w m) atTop (𝓝 0) := by
      simpa only [tCapacity,div_eq_mul_inv,mul_zero,Pi.inv_apply] using ((tendsto_atTop_add_const_right _ w tendsto_natCast_atTop_atTop).inv_tendsto_atTop.const_mul w)
    rcases (he i).eq_or_lt with hz|pos
    · simp [keyGain,hz.symm]
    · let κ:=β*e i/ρ
      have hk : 0<κ := div_pos (mul_pos hb pos) hr
      have hcont : ContinuousAt (fun t=>keyGain (e i) (μ i) ρ β t) 0 := by
        unfold keyGain gainKernel;fun_prop (disch:=norm_num <;> positivity)
      have H := hcont.tendsto.comp ht
      simpa only [keyGain,zero_mul,zero_div,gain_limit _ hk,Function.comp_def,κ] using H
end
end Recurrent.MIR
