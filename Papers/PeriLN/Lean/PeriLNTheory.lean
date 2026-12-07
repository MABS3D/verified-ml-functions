import Papers.PeriLN.Lean.PeriLN
namespace Recurrent.PeriLN
noncomputable section
open scoped BigOperators
def removeRadial {d} (a v : Vec d) (den : ℝ) : Vec d :=
 fun j => v j-a j*(dot a v/den)
theorem radial_norm {d} (a v : Vec d) (u : ℝ) :
 dot (fun j => v j-a j*u) (fun j => v j-a j*u) = dot v v-2*u*dot a v+u^2*dot a a := by
 unfold dot
 simp only [Finset.mul_sum,←Finset.sum_sub_distrib,←Finset.sum_add_distrib]
 apply Finset.sum_congr rfl
 intro _ _
 ring
theorem radial_contraction {d} (a v : Vec d) (den : ℝ) (hd : 0<den) (ha : dot a a≤den) :
 dot (removeRadial a v den) (removeRadial a v den) ≤ dot v v := by
 unfold removeRadial
 rw [radial_norm]
 have h : dot a v/den*den=dot a v := div_mul_cancel₀ _ hd.ne'
 have hb : (dot a v/den)^2*dot a a ≤ (dot a v/den)^2*den := mul_le_mul_of_nonneg_left ha (sq_nonneg _)
 nlinarith [mul_nonneg (sq_nonneg (dot a v/den)) hd.le,congrArg (fun z : ℝ => (dot a v/den)*z) h]
def jvp {d} (a v : Vec d) (ε γ : ℝ) := fun j =>
 (γ/Real.sqrt (α a+ε))*removeRadial a v (dot a a+d*ε) j
theorem exact_norm_factor {d} (a v : Vec d) (ε γ : ℝ) :
 dot (jvp a v ε γ) (jvp a v ε γ) =
 (γ/Real.sqrt (α a+ε))^2*dot (removeRadial a v (dot a a+d*ε)) (removeRadial a v (dot a a+d*ε)) := by
 simp only [jvp,dot]
 rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro _ _; ring
theorem jvp_bound {d} (a v : Vec d) (ε γ : ℝ) (hε : 0≤ε) (hd : 0<dot a a+d*ε) :
 dot (jvp a v ε γ) (jvp a v ε γ) ≤ (γ/Real.sqrt (α a+ε))^2*dot v v := by
 rw [exact_norm_factor]
 apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
 apply radial_contraction _ _ _ hd
 linarith [mul_nonneg (Nat.cast_nonneg d (α:=ℝ)) hε]
theorem softmax_total {d} (x : Vec d) (label : Fin d) : ∑ i, softmax x i=1 := by
 have hp : 0<∑ i, Real.exp (x i) := lt_of_lt_of_le (Real.exp_pos (x label))
  (Finset.single_le_sum (f:=fun i => Real.exp (x i)) (fun j _ => (Real.exp_pos _).le) (Finset.mem_univ _))
 simp [softmax,←Finset.sum_div,hp.ne']
theorem prob_delta_bound {d} (p : Vec d) (label : Fin d) (h : ∀ i, 0≤p i) (hs : ∑ i, p i=1) :
 (∑ i, (p i-(if i=label then 1 else 0))^2) ≤ 2 := by
 have hp : ∀ i, p i≤1 := fun i => hs ▸ Finset.single_le_sum (f:=p) (fun j _ => h j) (Finset.mem_univ i)
 have hh : ∑ i, (p i)^2 ≤ ∑ i, p i :=
  Finset.sum_le_sum (fun i _ => by nlinarith [mul_nonneg (h i) (sub_nonneg.mpr (hp i))])
 have he : (∑ i, (p i-(if i=label then 1 else 0))^2) = (∑ i, (p i)^2)+(1-2*p label) := by
  calc
   _ = ∑ i, ((p i)^2+if i=label then 1-2*p i else 0) := by
    apply Finset.sum_congr rfl; intro i _
    by_cases e : i=label
    · simp [e]; ring
    · simp [e]
   _ = _ := by simp [Finset.sum_add_distrib]
 rw [he]; linarith [h label]
end
end Recurrent.PeriLN
