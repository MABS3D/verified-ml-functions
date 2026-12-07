import Papers.DataFiltering.Lean.Filtering
import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
/-! A Bitter Lesson for Data Filtering, Appendix C.
The low-rank problem is expressed in a right singular basis of the whitened target.
The output vectors of all competing rank-r predictions belong to a common r-dimensional subspace. -/
namespace Recurrent.Filtering
noncomputable section
open scoped BigOperators RealInnerProductSpace
open Module
def retained (p correct wrong : ℝ) := p*correct/(p*correct+(1-p)*wrong)
theorem filter_improvement (p c d : ℝ) (hp : 0<p) (h1 : p≤1) (hc : 0<c) (hd : 0≤d) :
 -Real.log p - (-Real.log (retained p c d)) = -Real.log (p+(1-p)*d/c) := by
 have hs : 0<p*c+(1-p)*d := add_pos_of_pos_of_nonneg (mul_pos hp hc) (mul_nonneg (sub_nonneg.mpr h1) hd)
 have hret : 0<retained p c d := div_pos (mul_pos hp hc) hs
 have he : p/retained p c d = p+(1-p)*d/c := by unfold retained;field_simp
 rw [← he,Real.log_div hp.ne' hret.ne'];ring
theorem filtering_improves_iff (p c d : ℝ) (hp : 0<p) (h1 : p<1) (hc : 0<c) (hd : 0≤d) :
 0 < -Real.log p - (-Real.log (retained p c d)) ↔ d<c := by
 rw [filter_improvement p c d hp h1.le hc hd,neg_pos,Real.log_neg_iff (add_pos_of_pos_of_nonneg hp (div_nonneg (mul_nonneg (sub_nonneg.mpr h1.le) hd) hc.le))]
 rw [show p+(1-p)*d/c<1 ↔ (1-p)*d<(1-p)*c by
       rw [← lt_sub_iff_add_lt',div_lt_iff₀ hc]]
 exact mul_lt_mul_iff_right₀ (sub_pos.mpr h1)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {n : ℕ}
private theorem captured_dimension (u : Fin n → E) (hu : Orthonormal ℝ u) (S : Submodule ℝ E) :
 ∑ i,‖S.orthogonalProjectionOnto (u i)‖^2 ≤ (finrank ℝ S:ℝ) := by
 let b:=stdOrthonormalBasis ℝ S
 calc
  _ = ∑ i,∑ j,‖inner ℝ (S.orthogonalProjectionOnto (u i)) (b j)‖^2 := by
      exact Finset.sum_congr rfl fun i _=>(b.sum_sq_norm_inner_left _).symm
  _ = ∑ j,∑ i,‖inner ℝ (u i) (b j:E)‖^2 := by simp only [Submodule.inner_orthogonalProjectionOnto_eq_of_mem_right];rw [Finset.sum_comm]
  _ ≤ ∑ j : Fin (finrank ℝ S), (1:ℝ) := by
    apply Finset.sum_le_sum
    intro j _
    have hn : ‖(b j:E)‖ = 1 := b.orthonormal.norm_eq_one j
    simpa only [hn,one_pow] using hu.sum_inner_products_le (s:=Finset.univ) (b j:E)
  _ = _ := by simp

private theorem captured_weight (s c : Vec n) (head : Finset (Fin n)) (cut : ℝ)
 (hcut : 0≤cut) (hl : ∀ i∈head,cut≤s i) (hr : ∀ i∉head,s i≤cut)
 (h0 : ∀ i,0≤c i) (h1 : ∀ i,c i≤1) (ht : ∑ i,c i ≤ (head.card:ℝ)) :
 ∑ i,s i*c i ≤ ∑ i ∈ head,s i := by
 classical
 let v : Vec n := fun i=>if i∈head then 1 else 0
 have tv : ∑ i,v i = (head.card:ℝ) := by simp [v]
 have sv : ∑ i,s i*v i=∑ i∈head,s i := by simp [v,Finset.sum_ite_mem]
 have he i : cut*(v i-c i) ≤ s i*(v i-c i) := by
  by_cases h : i∈head
  · simp only [v,if_pos h];exact mul_le_mul_of_nonneg_right (hl i h) (sub_nonneg.mpr (h1 i))
  · simp only [v,if_neg h,zero_sub];exact mul_le_mul_of_nonpos_right (hr i h) (neg_nonpos.mpr (h0 i))
 have he' := Finset.sum_le_sum (s:=Finset.univ) (fun i _=>he i)
 simp only [← Finset.mul_sum,Finset.sum_sub_distrib,tv] at he'
 simp only [mul_sub,Finset.sum_sub_distrib,sv] at he'
 linarith [mul_nonneg hcut (sub_nonneg.mpr ht)]

/-- Eckart–Young lower bound in singular coordinates. `head` retains values above the cut,
with either choice allowed on a tie. The result also allows zero singular values. -/
theorem rank_risk_lower (u : Fin n → E) (hu : Orthonormal ℝ u) (s : Vec n)
 (head : Finset (Fin n)) (cut : ℝ) (hcut : 0≤cut)
 (hl : ∀ i∈head,cut≤(s i)^2) (hr : ∀ i∉head,(s i)^2≤cut)
 (S : Submodule ℝ E) (hS : finrank ℝ S≤head.card) (v : Fin n→E) (hv : ∀ i,v i∈S) :
 (∑ i,(s i)^2)-(∑ i∈head,(s i)^2) ≤ ∑ i,‖s i • u i-v i‖^2 := by
 let c : Vec n:=fun i=>‖S.orthogonalProjectionOnto (u i)‖^2
 have h0 i : 0≤c i := sq_nonneg _
 have h1 i : c i≤1 := by
  have hh:=S.norm_orthogonalProjectionOnto_apply_le (u i)
  rw [hu.norm_eq_one] at hh
  exact (sq_le_one_iff₀ (norm_nonneg _)).mpr hh
 have tw:=(captured_weight (fun i=>(s i)^2) c head cut hcut hl hr h0 h1
   ((captured_dimension u hu S).trans (by exact_mod_cast hS)))
 have term i : (s i)^2 - (s i)^2*c i ≤ ‖s i • u i-v i‖^2 := by

  have hc:=Sᗮ.norm_orthogonalProjectionOnto_apply_le (s i • u i-v i)
  have hv0 : Sᗮ.starProjection (v i)=0 := by
    rw [Submodule.starProjection_orthogonal'];simp [Submodule.starProjection_eq_self_iff.mpr (hv i)]
  change ‖Sᗮ.starProjection (s i • u i-v i)‖ ≤ _ at hc
  rw [map_sub,map_smul,hv0,sub_zero,norm_smul] at hc
  have sqh:=sq_le_sq' (by linarith [norm_nonneg (s i • u i-v i),mul_nonneg (norm_nonneg (s i)) (norm_nonneg (Sᗮ.starProjection (u i)))]) hc
  have he:=Submodule.norm_sq_eq_add_norm_sq_starProjection (u i) S
  rw [hu.norm_eq_one,one_pow] at he
  change 1= c i + _ at he
  rw [mul_pow,Real.norm_eq_abs,sq_abs] at sqh
  nlinarith only [sqh,congrArg (fun z : ℝ=>(s i)^2*z) he]
 have h:=Finset.sum_le_sum (s:=Finset.univ) (fun i _=>term i)
 rw [Finset.sum_sub_distrib] at h
 linarith

omit [FiniteDimensional ℝ E]
/-- Truncating the singular directions attains the lower bound in a subspace of
dimension at most the number retained. The empty and full heads are included. -/
theorem truncated_attains (u : Fin n→E) (hu : Orthonormal ℝ u) (s : Vec n) (head : Finset (Fin n)) :
 ∃ (S : Submodule ℝ E) (v : Fin n→E),finrank ℝ S≤head.card ∧ (∀ i,v i∈S) ∧
 (∑ i,‖s i • u i-v i‖^2) = (∑ i,(s i)^2)-(∑ i∈head,(s i)^2) := by
 classical
 let S:=Submodule.span ℝ ((head.image u : Finset E):Set E)
 let v : Fin n→E:=fun i=>if i∈head then s i • u i else 0
 refine ⟨S,v,(finrank_span_finset_le_card (R:=ℝ) _).trans Finset.card_image_le,?_,?_⟩
 · intro i
   by_cases h : i∈head
   · simp only [v,if_pos h]
     exact S.smul_mem _ (Submodule.subset_span (Finset.mem_image_of_mem u h))
   · simpa only [v,if_neg h] using S.zero_mem
 · have he i : ‖s i • u i-v i‖^2=(s i)^2-(if i∈head then (s i)^2 else 0) := by
    by_cases h : i∈head <;> simp [v,h,norm_smul,hu.norm_eq_one,Real.norm_eq_abs]
   simp only [he,Finset.sum_sub_distrib]
   simp [Finset.sum_ite_mem]

def headProjection (u : Fin n→E) (head : Finset (Fin n)) : E →ₗ[ℝ] E :=
 ∑ j∈head,(innerSL ℝ (u j)).toLinearMap.smulRight (u j)

theorem headProjection_apply (u : Fin n→E) (hu : Orthonormal ℝ u)
 (head : Finset (Fin n)) (i : Fin n) (s : ℝ) :
 headProjection u head (s • u i)=if i∈head then s • u i else 0 := by
 classical
 simp [headProjection,orthonormal_iff_ite.mp hu,ite_smul]

/-- At the input of singular direction i take xᵢ = Σ^(1/2) vᵢ.
Left projection yields a single low-rank map on all the original (unwhitened)
inputs, even if the covariance is singular. Directions in the nullspace
of the full predictor are unchanged at zero by linearity. -/
theorem whitened_witness {F : Type*} [AddCommGroup F] [Module ℝ F]
 (m : F →ₗ[ℝ] E) (x : Fin n→F) (u : Fin n→E) (hu : Orthonormal ℝ u)
 (s : Vec n) (hx : ∀ i,m (x i)=s i • u i) (head : Finset (Fin n)) :
 ∃ m' : F →ₗ[ℝ] E,finrank ℝ (LinearMap.range m')≤head.card ∧
 (∀ i,m' (x i)=if i∈head then s i • u i else 0) ∧ (∀ z,m z=0→m' z=0) := by
 classical
 let P:=headProjection u head
 let S:=Submodule.span ℝ ((head.image u : Finset E):Set E)
 have hS : finrank ℝ S≤head.card := (finrank_span_finset_le_card (R:=ℝ) _).trans Finset.card_image_le
 refine ⟨P.comp m,?_,fun i=>by simp [P,hx,headProjection_apply u hu],fun z hz=>by simp [hz]⟩
 apply le_trans _ hS
 apply Submodule.finrank_mono
 rintro y ⟨z,rfl⟩
 change headProjection u head (m z)∈S
 simp only [headProjection,LinearMap.sum_apply,LinearMap.smulRight_apply]
 exact S.sum_mem (fun j hj=>S.smul_mem _ (Submodule.subset_span (Finset.mem_image_of_mem u hj)))

end
end Recurrent.Filtering
