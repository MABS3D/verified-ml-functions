import Papers.MIR.Lean.MIRLogistic
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.Normed.Module.FiniteDimension
namespace Recurrent.MIR
noncomputable section
open Real Filter
open scoped BigOperators Topology InnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n : ℕ}

theorem log_exists_unique [FiniteDimensional ℝ E] (W : Fin n→E) {β ρ : ℝ} (hb : 0 ≤ β) (hr : 0<ρ) :
    ∃! z,∀ b,empLog W β ρ z ≤ empLog W β ρ b := by
  let F:=empLog W β ρ
  have hc : Continuous F := by
    exact (continuous_const.mul (continuous_finsetSum _ (fun i _=>
      (continuous_iff_continuousAt.mpr (fun x=>(g_deriv x).continuousAt)).comp (continuous_const.inner continuous_id)))).add (continuous_const.mul (continuous_norm.pow 2))
  have small (b) : (ρ/2)*‖b‖^2 ≤ F b := by
    change _ ≤ (β/(n:ℝ))*_+_;linarith [mul_nonneg (div_nonneg hb (Nat.cast_nonneg n)) (Finset.sum_nonneg (s:=Finset.univ) (fun i _=>g_nonneg ⟪W i,b⟫_ℝ))]
  have ev : ∀ᶠ b in cocompact E, F 0 ≤ F b := by
    have H := (tendsto_norm_cocompact_atTop (E:=E)).eventually_ge_atTop (max 1 (2*F 0/ρ))
    filter_upwards [H] with b h
    have h1:=(le_max_left 1 (2*F 0/ρ)).trans h
    have h2:=(div_le_iff₀ hr).mp ((le_max_right 1 (2*F 0/ρ)).trans h)
    nlinarith only [small b,h2,mul_nonneg hr.le (mul_nonneg (sub_nonneg.mpr h1) (norm_nonneg b))]
  obtain ⟨z,hz⟩:=hc.exists_forall_le' 0 ev
  refine ⟨z,hz,?_⟩
  intro b h
  have G:=log_gap W hb hz b
  have x:=h z
  by_contra hn
  have B:=mul_pos (by linarith : 0<ρ/4) (sq_pos_of_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hn)))
  linarith
theorem clean_log_limit (W : Fin n→E) {α ρ : ℝ} (ha : 0 ≤ α) (hr : 0<ρ)
    (pen : ℕ→(Fin n→ℝ)→ℝ) (hp : ∀ m u,0 ≤ pen m u)
    (hvan : ∀ u,Tendsto (fun m=>pen m u) atTop (𝓝 0)) (b : ℕ→E) (v : ℕ→Fin n→ℝ)
    (amin : ∀ m u x,jointLog W α 0 ρ (pen m) (v m) (b m) ≤ jointLog W α 0 ρ (pen m) u x) :
    Tendsto b atTop (𝓝 0) := by
  exact logistic_minimizers W ha le_rfl hr pen hp hvan b v 0 (fun x=>by simp [empLog];positivity) amin

theorem log_direction (W : Fin n→E) (β ρ : ℝ) (z h : E) :
    HasDerivAt (fun t : ℝ=>empLog W β ρ (z+t • h))
      (β/(n:ℝ)*(∑ i,gp ⟪W i,z⟫_ℝ*⟪W i,h⟫_ℝ)+ρ*⟪z,h⟫_ℝ) 0 := by
  let L:=fun i : Fin n=>⟪W i,z⟫_ℝ
  let H:=fun i : Fin n=>⟪W i,h⟫_ℝ
  have d (i : Fin n) : HasDerivAt (fun t : ℝ=>g (L i+t*H i)) (gp (L i)*H i) 0 := by
    have r := (g_deriv (L i+0*H i)).comp 0 (((hasDerivAt_id 0).mul_const (H i)).const_add (L i))
    simpa [Function.comp_def] using r
  let q:=fun t : ℝ=>‖z‖^2+2*t*⟪z,h⟫_ℝ+t^2*‖h‖^2
  have dq : HasDerivAt q (2*⟪z,h⟫_ℝ) 0 := by
    apply ((((hasDerivAt_const 0 (‖z‖^2)).add (((hasDerivAt_id 0).const_mul 2).mul_const ⟪z,h⟫_ℝ)).add (((hasDerivAt_id 0).pow 2).mul_const (‖h‖^2)))).congr_deriv
    norm_num
  have r:=((HasDerivAt.fun_sum (u:=Finset.univ) (fun i _=>d i)).const_mul (β/(n:ℝ))).add (dq.const_mul (ρ/2))
  have eq (t : ℝ) : empLog W β ρ (z+t • h) = (β/(n:ℝ))*(∑ i,g (L i+t*H i))+(ρ/2)*q t := by
    unfold empLog q L H
    simp only [inner_add_right,real_inner_smul_right,norm_add_sq_real,norm_smul,Real.norm_eq_abs,mul_pow,sq_abs]
    ring
  simp_rw [eq]
  apply r.congr_deriv;dsimp [L,H];ring

theorem stationary (W : Fin n→E) {β ρ : ℝ} {z : E} (hz : ∀ b,empLog W β ρ z ≤ empLog W β ρ b) (h : E) :
    β/(n:ℝ)*(∑ i,gp ⟪W i,z⟫_ℝ*⟪W i,h⟫_ℝ)+ρ*⟪z,h⟫_ℝ=0 := by
  have H : IsLocalMin (fun t : ℝ=>empLog W β ρ (z+t • h)) 0 := by
    exact Filter.Eventually.of_forall (fun t=>by simpa using hz (z+t • h))
  exact H.hasDerivAt_eq_zero (log_direction W β ρ z h)

/-- A nonzero unnormalized signed feature mean precludes the zero logistic solution. -/
theorem nonzero_log_min (W : Fin n→E) {β ρ : ℝ} (hn : 0<n) (hb : 0<β) {z : E}
    (hz : ∀ b,empLog W β ρ z ≤ empLog W β ρ b) (hW : (∑ i,W i)≠0) : z≠0 := by
  rintro rfl
  have H:=stationary W hz (∑ i,W i)
  simp only [inner_zero_right,inner_zero_left,gp,exp_zero,←Finset.mul_sum,mul_zero,add_zero] at H
  rw [←sum_inner] at H
  rw [real_inner_self_eq_norm_sq] at H
  have hN : 0<(n:ℝ) := by exact_mod_cast hn
  have pos:=mul_pos (div_pos hb hN) (sq_pos_of_pos (norm_pos_iff.mpr hW))
  nlinarith only [H,pos]

theorem log_norm_bound (W : Fin n→E) {β ρ B : ℝ} (hb : 0 ≤ β) (hr : 0<ρ) (hn : 0<n)
    (hW : ∀ i,‖W i‖ ≤ B) {z : E} (hz : ∀ b,empLog W β ρ z ≤ empLog W β ρ b) :
    ‖z‖ ≤ β*B/ρ := by
  have H := stationary W hz z
  rw [real_inner_self_eq_norm_sq] at H
  have bound (i) : -(B*‖z‖) ≤ gp ⟪W i,z⟫_ℝ*⟪W i,z⟫_ℝ := by
    have f:=gp_bounds ⟪W i,z⟫_ℝ
    have g : |gp ⟪W i,z⟫_ℝ| ≤ 1 := abs_le.mpr ⟨f.1,by linarith [f.2]⟩
    have a:=(abs_real_inner_le_norm (W i) z).trans (mul_le_mul_of_nonneg_right (hW i) (norm_nonneg _))
    exact (abs_le.mp (by simpa only [abs_mul,one_mul] using mul_le_mul g a (abs_nonneg _) zero_le_one : |gp ⟪W i,z⟫_ℝ*⟪W i,z⟫_ℝ| ≤ B*‖z‖)).1
  have K:=Finset.sum_le_sum (s:=Finset.univ) (fun i _=>bound i)
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at K
  have Q:=mul_le_mul_of_nonneg_left K (div_nonneg hb (Nat.cast_nonneg n))
  have hN : (n:ℝ)≠0 := by exact_mod_cast hn.ne'
  field_simp [hN] at Q H
  rw [le_div_iff₀ hr]
  by_contra h
  have nz : 0<‖z‖ := by
    by_contra h';have zn:=le_antisymm (le_of_not_gt h') (norm_nonneg z)
    rw [zn,zero_mul] at h;exact h (mul_nonneg hb ((norm_nonneg _).trans (hW ⟨0,hn⟩)))
  have P:=mul_pos nz (sub_pos.mpr (lt_of_not_ge h))
  nlinarith only [Q,H,mul_pos (by exact_mod_cast hn : (0:ℝ)<n) P]

/-- In a rotating Gram eigenbasis coefficients may depend on m. Parseval and
the smallest eigenvalue still imply the inverse quadratic penalty tends to zero. -/
theorem inverse_gram_penalty {d : ℕ} (a : ℕ→ℝ) (eig coeff : ℕ→Fin d→ℝ) (norm2 c : ℝ)
    (hc : 0 ≤ c) (ha : ∀ m,0<a m) (hg : ∀ m j,a m ≤ eig m j)
    (parseval : ∀ m,∑ j,(coeff m j)^2=norm2) (grow : Tendsto a atTop atTop) :
    Tendsto (fun m=>c*∑ j,(coeff m j)^2/eig m j) atTop (𝓝 0) := by
  have B (m) : (∑ j,(coeff m j)^2/eig m j) ≤ norm2/(a m) := by
    rw [←parseval m,Finset.sum_div];exact Finset.sum_le_sum fun j _=>div_le_div_of_nonneg_left (sq_nonneg _) (ha m) (hg m j)
  refine squeeze_zero (fun m=>mul_nonneg hc (Finset.sum_nonneg fun j _=>div_nonneg (sq_nonneg _) ((ha m).le.trans (hg m j))))
    (fun m=>mul_le_mul_of_nonneg_left (B m) hc) ?_
  simpa [div_eq_mul_inv] using (grow.inv_tendsto_atTop.const_mul norm2).const_mul c
end
end Recurrent.MIR
