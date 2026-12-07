import Papers.MIR.Lean.MIRKeyGain
namespace Recurrent.MIR
noncomputable section
open Real MeasureTheory Filter
open scoped BigOperators Topology InnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n : ℕ}
theorem small_mask_alignment (W : Fin n→E) (μ z : E) {β ρ B : ℝ} (hb : 0<β) (hr : 0<ρ)
    (hn : 0<n) (hB : 0 ≤ B) (hW : ∀ i,‖W i‖ ≤ B) (hz : ∀ b,empLog W β ρ z ≤ empLog W β ρ b) :
    let τ:=β/ρ
    let a:=(∑ i,⟪W i,μ⟫_ℝ)/(n:ℝ)
    |⟪z,μ⟫_ℝ-τ*a/2| ≤ τ/4*B^2*‖z‖*‖μ‖ ∧
    (τ*(B^3*‖μ‖+B^4)<2*a → B^2/4*‖z‖^2<⟪z,μ⟫_ℝ) := by
  let τ:=β/ρ
  let a:=(∑ i,⟪W i,μ⟫_ℝ)/(n:ℝ)
  let C:=1/4*B^2*‖z‖*‖μ‖
  have hn' : 0<(n:ℝ) := by exact_mod_cast hn
  have ht : 0<τ := div_pos hb hr
  have st:=stationary W hz μ
  have abs1 (i) : |(gp ⟪W i,z⟫_ℝ+1/2)*⟪W i,μ⟫_ℝ| ≤ C := by
    have H:=gp_lipschitz.dist_le_mul ⟪W i,z⟫_ℝ 0
    simp only [Real.dist_eq,sub_zero,NNReal.coe_div,NNReal.coe_one,NNReal.coe_ofNat] at H
    rw [show gp 0= -1/2 by norm_num [gp],show ∀ x : ℝ,x- -1/2=x+1/2 by intro x;ring] at H
    have X:=(abs_real_inner_le_norm (W i) z).trans (mul_le_mul_of_nonneg_right (hW i) (norm_nonneg _))
    have Z:=(abs_real_inner_le_norm (W i) μ).trans (mul_le_mul_of_nonneg_right (hW i) (norm_nonneg _))
    rw [abs_mul]
    have K:=mul_le_mul (H.trans (mul_le_mul_of_nonneg_left X (by norm_num))) Z (abs_nonneg _) (by positivity)
    dsimp [C];nlinarith only [K]
  have K:=(Finset.abs_sum_le_sum_abs (fun i=>(gp ⟪W i,z⟫_ℝ+1/2)*⟪W i,μ⟫_ℝ) Finset.univ).trans (Finset.sum_le_sum (s:=Finset.univ) (fun i _=>abs1 i))
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at K
  have id' : ⟪z,μ⟫_ℝ-τ*a/2 = -((τ/(n:ℝ))*∑ i,(gp ⟪W i,z⟫_ℝ+1/2)*⟪W i,μ⟫_ℝ) := by
    simp only [add_mul,Finset.sum_add_distrib,←Finset.mul_sum]
    dsimp [τ,a];field_simp [hr.ne',hn'.ne'] at st ⊢;linarith
  have err : |⟪z,μ⟫_ℝ-τ*a/2| ≤ τ*C := by
    rw [id',abs_neg,abs_mul,abs_of_nonneg (div_nonneg ht.le hn'.le)]
    calc _ ≤ (τ/(n:ℝ))*((n:ℝ)*C) := mul_le_mul_of_nonneg_left K (div_nonneg ht.le hn'.le)
         _ = _ := by field_simp
  have before:=log_norm_bound W hb.le hr hn hW hz
  have bound : ‖z‖ ≤ τ*B := by simpa only [τ,div_mul_eq_mul_div] using before
  have e := (abs_le.mp err).1
  dsimp only [C] at e
  have G:=mul_le_mul_of_nonneg_right bound (show 0 ≤ τ*B^2*‖μ‖ by positivity)
  have S:=mul_le_mul_of_nonneg_left ((sq_le_sq₀ (norm_nonneg z) (mul_nonneg ht.le hB)).mpr bound) (sq_nonneg B)
  refine ⟨by change _ ≤ τ/4*B^2*‖z‖*‖μ‖;dsimp [C] at err;linarith only [err],?_⟩
  intro small
  change τ*(B^3*‖μ‖+B^4)<2*a at small
  nlinarith only [S,G,e,mul_lt_mul_of_pos_left small ht]
end
end Recurrent.MIR
