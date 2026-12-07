import Papers.MIR.Lean.MIRArgmin
namespace Recurrent.MIR
noncomputable section
open Real Filter
open scoped BigOperators Topology InnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n : ℕ}
def sqProfile (W : Fin n→E) (β η ρ : ℝ) (b : E) :=
    (1/(2*(n:ℝ)))*∑ i,(η*⟪W i,b⟫_ℝ^2-2*β*⟪W i,b⟫_ℝ+β)+(ρ/2)*‖b‖^2
def sqJoint (W : Fin n→E) (α β ρ : ℝ) (pen : (Fin n→ℝ)→ℝ) (v : Fin n→ℝ) (b : E) :=
    (1/(2*(n:ℝ)))*∑ i,(α*(1-v i-⟪W i,b⟫_ℝ)^2+β*(1-v i)^2+β*(1-⟪W i,b⟫_ℝ)^2)+(ρ/2)*‖b‖^2+pen v
def normalOp (W : Fin n→E) (η ρ : ℝ) : E→ₗ[ℝ] E :=
    ρ • LinearMap.id + (η/(n:ℝ)) • ∑ i,(innerSL ℝ (W i)).toLinearMap.smulRight (W i)
def rhsMean (W : Fin n→E) (β : ℝ) := (β/(n:ℝ)) • ∑ i,W i
theorem normal_inner (W : Fin n→E) (η ρ : ℝ) (x h : E) :
    ⟪normalOp W η ρ x,h⟫_ℝ=ρ*⟪x,h⟫_ℝ+(η/(n:ℝ))*(∑ i,⟪W i,x⟫_ℝ*⟪W i,h⟫_ℝ) := by
  simp [normalOp,LinearMap.sum_apply,real_inner_smul_left,inner_add_left,sum_inner]

theorem normal_bijective [FiniteDimensional ℝ E] (W : Fin n→E) {η ρ : ℝ} (he : 0 ≤ η) (hr : 0<ρ) :
    Function.Bijective (normalOp W η ρ) := by
  suffices hi : Function.Injective (normalOp W η ρ) from ⟨hi,LinearMap.surjective_of_injective hi⟩
  apply (injective_iff_map_eq_zero _).mpr
  intro x hx;by_contra hn
  have H:=normal_inner W η ρ x x;rw [hx,inner_zero_left,real_inner_self_eq_norm_sq] at H
  have B:=Finset.sum_nonneg (s:=Finset.univ) (fun i _=>mul_self_nonneg ⟪W i,x⟫_ℝ)
  linarith [mul_nonneg (div_nonneg he (Nat.cast_nonneg n)) B,mul_pos hr (sq_pos_of_pos (norm_pos_iff.mpr hn))]
theorem normal_gap (W : Fin n→E) {β η ρ : ℝ} (he : 0 ≤ η) {z : E}
    (hz : normalOp W η ρ z=rhsMean W β) (b : E) :
    ρ/2*‖b-z‖^2 ≤ sqProfile W β η ρ b - sqProfile W β η ρ z := by
  let h:=b-z
  have H:=normal_inner W η ρ z h;rw [hz] at H
  simp only [rhsMean,real_inner_smul_left,sum_inner] at H
  have diff (i) :
      (η*⟪W i,b⟫_ℝ^2-2*β*⟪W i,b⟫_ℝ+β)-(η*⟪W i,z⟫_ℝ^2-2*β*⟪W i,z⟫_ℝ+β)=
      η*⟪W i,h⟫_ℝ^2+2*η*(⟪W i,z⟫_ℝ*⟪W i,h⟫_ℝ)-2*β*⟪W i,h⟫_ℝ := by dsimp [h];rw [inner_sub_right];ring
  have S:=Finset.sum_congr (s₁:=Finset.univ) rfl (fun i _=>diff i)
  simp only [Finset.sum_sub_distrib,Finset.sum_add_distrib,←Finset.mul_sum] at S
  have Q : ‖b‖^2-‖z‖^2=2*⟪z,h⟫_ℝ+‖h‖^2 := by
    dsimp [h];rw [inner_sub_right,norm_sub_sq_real,real_inner_self_eq_norm_sq,real_inner_comm z b];ring
  have nonneg:=mul_nonneg (div_nonneg he (Nat.cast_nonneg n)) (Finset.sum_nonneg (s:=Finset.univ) (fun i _=>sq_nonneg ⟪W i,h⟫_ℝ))
  unfold sqProfile
  change ρ/2*‖h‖^2 ≤ _
  rcases Nat.eq_zero_or_pos n with rfl|hn
  · simp at H ⊢;rcases H with H|H
    · simp [H]
    · rw [H] at Q;nlinarith only [congrArg (fun x : ℝ=>ρ*x) Q]
  · have hn' : 0<(n:ℝ) := by exact_mod_cast hn
    simp only [Finset.sum_add_distrib,Finset.sum_sub_distrib,←Finset.mul_sum]
    field_simp [hn'.ne'] at H nonneg ⊢
    nlinarith only [S,H,mul_nonneg he (Finset.sum_nonneg (s:=Finset.univ) (fun i _=>sq_nonneg ⟪W i,h⟫_ℝ)),congrArg (fun x : ℝ=>ρ*(n:ℝ)*x) Q]

theorem sq_split (W : Fin n→E) {α β ρ : ℝ} (hd : α+β≠0) (pen : (Fin n→ℝ)→ℝ) (v : Fin n→ℝ) (b : E) :
    sqJoint W α β ρ pen v b=sqProfile W β (ηMask α β) ρ b+
    (1/(2*(n:ℝ)))*(∑ i,(α+β)*(v i-(1-α*⟪W i,b⟫_ℝ/(α+β)))^2)+pen v := by
  have H (i) := square_profile α β (v i) ⟪W i,b⟫_ℝ 1 hd
  unfold sqJoint sqProfile
  simp only [mul_one,one_pow] at H
  simp_rw [H];rw [Finset.sum_add_distrib,Finset.sum_sub_distrib,Finset.sum_add_distrib]
  simp only [Finset.sum_add_distrib,Finset.sum_sub_distrib];ring
theorem squared_minimizers (W : Fin n→E) {α β ρ : ℝ} (ha : 0<α) (hb : 0 ≤ β) (hr : 0<ρ)
    (pen : ℕ→(Fin n→ℝ)→ℝ) (hp : ∀ m u,0 ≤ pen m u) (hv : ∀ u,Tendsto (fun m=>pen m u) atTop (𝓝 0))
    (b : ℕ→E) (v : ℕ→Fin n→ℝ) {z : E} (hz : normalOp W (ηMask α β) ρ z=rhsMean W β)
    (amin : ∀ m u x,sqJoint W α β ρ (pen m) (v m) (b m) ≤ sqJoint W α β ρ (pen m) u x) :
    Tendsto b atTop (𝓝 z) := by
  have hd : 0<α+β := by linarith
  have he : 0 ≤ ηMask α β := by rw [mask_schur α β hd.ne'];positivity
  apply minimizer_from_comparison _ _ b v z (by positivity : 0<ρ/2) (normal_gap W he hz) _ amin
  · intro ε hε
    let u : Fin n→ℝ:=fun i=>1-α*⟪W i,z⟫_ℝ/(α+β)
    refine ⟨u,?_⟩
    filter_upwards [(hv u).eventually_lt_const hε] with m hm
    rw [sq_split W hd.ne'];simp [u] at *;linarith
  · intro m u x;rw [sq_split W hd.ne'];linarith [hp m u,
      mul_nonneg (by positivity : 0 ≤ 1/(2*(n:ℝ))) (Finset.sum_nonneg (s:=Finset.univ) (fun i _=>mul_nonneg hd.le (sq_nonneg (u i-(1-α*⟪W i,x⟫_ℝ/(α+β))))))]
end
end Recurrent.MIR
