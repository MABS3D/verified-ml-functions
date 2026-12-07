import Papers.MultiEpochSGD.Lean.MultiEpochBiasDecay
import Mathlib.Probability.Moments.SubGaussian
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory ProbabilityTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

def probe (u : Vec d) (A : Sq d) (v : Vec d) := u ⬝ᵥ (A *ᵥ v)
theorem BMat.probe {A : Ω→Sq d} (a : BMat A) (u v : Vec d) : BVar (fun w=>Recurrent.MultiEpoch.probe u (A w) v) :=
  BVar.sum fun i=>(BVar.constant (u i)).mul (BVar.sum fun j=>(a i j).mul (BVar.constant (v j)))
theorem BVar.exp_obs {f : Ω→ℝ} (h : BVar f) : BVar (fun w=>exp (f w)) := by
  obtain ⟨c,hc⟩:=h.cap
  exact ⟨continuous_exp.measurable.comp h.meas,exp c,fun w=>by rw [abs_of_pos (exp_pos _)];exact exp_le_exp.mpr ((le_abs_self _).trans (hc w))⟩
theorem probe_sub (u v : Vec d) (A B : Sq d) : probe u (A-B) v=probe u A v-probe u B v := by
  rw [probe,sub_mulVec,dotProduct_sub];rfl
theorem probe_mul (u v : Vec d) (A B : Sq d) :
    probe u (A*B) v=probe u A (B *ᵥ v) := by rw [probe,←mulVec_mulVec];rfl
theorem probe_pass_left (u v : Vec d) (A B : Sq d) :
    probe u (A*B) v=probe (A.transpose *ᵥ u) B v := by
  rw [probe_mul,probe,probe,dotProduct_mulVec,mulVec_transpose]

theorem probe_split (u v : Vec d) (Q A M R : Sq d) :
    probe u (Q*A-M*R) v=probe u (Q-M) (A *ᵥ v)+probe (M.transpose *ᵥ u) (A-R) v := by
  rw [←probe_mul,←probe_pass_left]
  rw [show Q*A-M*R=(Q-M)*A+M*(A-R) by noncomm_ring,probe,add_mulVec,dotProduct_add];rfl

theorem unit_action (u : Vec d) (h : venergy u ≤ 1) {A : Sq d} (c : Contractive A) : venergy (A *ᵥ u) ≤ 1:=(c u).trans h

/-- Decompose the product with the first sample held fixed, apply the induction
hypothesis to the remaining IID data, then integrate the centered one-step increment. -/
theorem product_mgf (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A)
    (con : ∀ w,Contractive (A w)) (cR : Contractive (intMat P A).transpose) (b : ℝ)
    (one : ∀ u v,venergy u ≤ 1→venergy v ≤ 1→∀ s : ℝ,
      (∫ w,exp (s*probe u (A w-intMat P A) v) ∂P) ≤ exp (b^2*s^2/2))
    (n : ℕ) (u v : Vec d) (hu : venergy u ≤ 1) (hv : venergy v ≤ 1) (s : ℝ) :
    (∫ t,exp (s*probe u (epochProd A n t-(intMat P A)^n) v) ∂(batchLaw P n)) ≤ exp (n*b^2*s^2/2) := by
  let R:=intMat P A
  induction n generalizing u v with
  | zero=>simp [epochProd,probe]
  | succ n ih=>
    let M:=R^n
    let l:=M.transpose *ᵥ u
    let inc:=fun w=>probe l (A w-R) v
    let f:=fun t=>exp (s*probe u (epochProd A (n+1) t-R^(n+1)) v)
    have observable : BVar f := ((BVar.constant s).mul (((a.epoch (n+1)).sub (BMat.constant (R^(n+1)))).probe u v)).exp_obs
    obtain ⟨ii,eq⟩:=splitFirst_integral P n observable
    have H (w : Ω) (z : Fin n→Ω) : f (Fin.cons w z)=exp (s*probe u (epochProd A n z-M) (A w *ᵥ v))*exp (s*inc w) := by
      simp only [f,epochProd,Fin.cons_zero,Fin.cons_succ,pow_succ,probe_split,mul_add,exp_add];rfl
    let L:=exp ((n:ℝ)*b^2*s^2/2)
    have each (w : Ω) : (∫ z,f (Fin.cons w z) ∂(batchLaw P n)) ≤ L*exp (s*inc w) := by
      simp_rw [H];rw [integral_mul_const]
      exact mul_le_mul_of_nonneg_right (ih u (A w *ᵥ v) hu (unit_action v hv (con w))) (exp_nonneg _)
    have rv : BVar (fun w=>exp (s*inc w)):=((BVar.constant s).mul ((a.sub (BMat.constant R)).probe l v)).exp_obs
    have C:=integral_mono ii.integral_prod_left ((rv.int P).const_mul L) each
    rw [integral_const_mul] at C
    have hL:venergy l ≤ 1:=by
      apply unit_action u hu;dsimp only [M];rw [transpose_pow];exact pow_contractive cR n
    change (∫ t,f t ∂(batchLaw P (n+1))) ≤ _
    rw [eq,integral_prod _ ii]
    refine C.trans ((mul_le_mul_of_nonneg_left (one l v hL hv s) (exp_nonneg _)).trans_eq ?_)
    rw [←exp_add];congr 1;push_cast;ring
end
end Recurrent.MultiEpoch
