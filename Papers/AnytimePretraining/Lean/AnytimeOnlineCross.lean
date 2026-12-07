import Papers.AnytimePretraining.Lean.AnytimeOnlineLaw
import Papers.AnytimePretraining.Lean.AnytimeWindowRisk
namespace Recurrent.Anytime.Gaussian.Spectrum
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
include center noise
theorem coupled_next (w : E) (η : ℕ→ℝ) (i t j : ℕ) (hj : j ≤ t)
    (hi : Integrable (fun a=>coord (D.basis i) j a*coord (D.basis i) (t+1) a) (pathLaw (P.prod N) η w (t+1))) :
    (∫ a,coord (D.basis i) j a*coord (D.basis i) (t+1) a ∂(pathLaw (P.prod N) η w (t+1)))=
    (1-η t*D.lam i)*(∫ a,coord (D.basis i) j a*coord (D.basis i) t a ∂(pathLaw (P.prod N) η w t)) := by
  let data:=P.prod N
  let R:=pathLaw data η w t
  let u:=D.basis i
  let F:=fun a=>coord u j a*coord u (t+1) a
  have fm : Measurable F := (coord_meas _ _).mul (coord_meas _ _)
  have pres:=advance_meas (E:=E) η t
  have H:Integrable (F ∘ advance η t) (R.prod data):=(integrable_map_measure fm.aestronglyMeasurable pres.aemeasurable).mp hi
  change (∫ a,F a ∂(R.prod data).map (advance η t))=_
  rw [integral_map pres.aemeasurable fm.aestronglyMeasurable]
  change (∫ z,(F ∘ advance η t) z ∂(R.prod data))=_
  rw [integral_prod _ H]
  have proj1 (a : Path E) (z : E×ℝ) : (F ∘ advance η t) (a,z)=coord u j a*proj u (step (η t) (a t) z) := by
    simp [F,coord,advance,hj]
  have mean (a : Path E) : (∫ z,proj u (step (η t) (a t) z) ∂data)=(1-η t*D.lam i)*coord u t a:=
    (D.conditional_step center noise _ _ i).2.1
  simp_rw [proj1,integral_const_mul,mean]
  rw [←integral_const_mul];apply integral_congr_ae;filter_upwards with a;ring

theorem path_cross (w : E) (η : ℕ→ℝ)
    (hs : ∀ t,Summable (fun i=>D.lam i*stepsInf D.lam (fun j=>proj (D.basis j) w^2) η noise.variance t i))
    (i n : ℕ) : ∀ j ≤ n,∀ k ≤ n,
    (∫ a,coord (D.basis i) j a*coord (D.basis i) k a ∂(pathLaw (P.prod N) η w n))=
    cross (decay (D.lam i) η) (fun t=>stepsInf D.lam (fun c=>proj (D.basis c) w^2) η noise.variance t i) j k := by
  let u:=D.basis i
  let R:=pathLaw (P.prod N) η w
  let M:=fun t=>stepsInf D.lam (fun c=>proj (D.basis c) w^2) η noise.variance t i
  let a:=decay (D.lam i) η
  have diag (n j) (hj : j ≤ n) : (∫ p,coord u j p*coord u j p ∂(R n))=M j := by
    simp_rw [←sq];exact (D.path_moments center noise w η hs n j hj i).2
  have upper (n) : ∀ j k,j ≤ k→k ≤ n→(∫ p,coord u j p*coord u k p ∂(R n))=M j*impulse a j k := by
    induction n with
    | zero=>
      intro j k hj hk
      have j0 : j=0:=by omega
      have k0 : k=0:=by omega
      subst j;subst k;rw [impulse_self,mul_one];exact diag 0 0 le_rfl
    | succ n ih=>
      intro j k hj hk
      by_cases eq:j=k
      · subst k;simp [impulse_self,diag (n+1) j hk]
      by_cases h : k ≤ n
      · have kept (p z):coord u j (advance η n (p,z))*coord u k (advance η n (p,z))=coord u j p*coord u k p := by simp [coord,advance,h,hj.trans h]
        exact (old_expect (P.prod N) η w n _ ((coord_meas u j).mul (coord_meas u k)) kept).trans (ih j k hj h)
      · have K:k=n+1:=by omega
        subst k
        have J:j ≤ n:=by omega
        have I:Integrable (fun p=>coord u j p*coord u (n+1) p) (R (n+1)):=
          (D.path_moments center noise w η hs (n+1) j hj i).1.integrable_mul (D.path_moments center noise w η hs (n+1) (n+1) le_rfl i).1
        rw [show (∫ p,coord u j p*coord u (n+1) p ∂(R (n+1)))=_ from D.coupled_next center noise w η i n j J I,
          show (∫ p,coord u j p*coord u n p ∂(R n))=M j*impulse a j n from ih j n J le_rfl,
          impulse_step,if_neg eq,add_zero]
        dsimp [a,decay];ring
  intro j hj k hk
  rcases le_total j k with H|H
  · simpa only [cross,min_eq_left H,max_eq_right H] using upper n j k H hk
  · calc
      _ = ∫ p,coord u k p*coord u j p ∂(R n) := by apply integral_congr_ae;filter_upwards with p;exact mul_comm ..
      _ = _ := by simpa only [cross,min_eq_right H,max_eq_left H] using upper n k j H hj
end
end Recurrent.Anytime.Gaussian.Spectrum
