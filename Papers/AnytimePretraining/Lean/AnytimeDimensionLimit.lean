import Papers.AnytimePretraining.Lean.AnytimeUnequalRisk
import Mathlib.Analysis.Normed.Group.Tannery
namespace Recurrent.Anytime
noncomputable section
open Real Filter Finset
open scoped BigOperators Topology

def trunc (d : ℕ) (f : ℕ→ℝ) (i : ℕ) := if i<d then f i else 0
theorem trunc_pos {f : ℕ→ℝ} (pos : ∀ i,0 ≤ f i) (d i : ℕ) : 0 ≤ trunc d f i := by
  unfold trunc;split_ifs <;> simp [pos]
theorem trunc_le {f : ℕ→ℝ} (pos : ∀ i,0 ≤ f i) (d i : ℕ) : trunc d f i ≤ f i := by
  unfold trunc;split_ifs <;> simp [pos]
theorem trunc_limit (f : ℕ→ℝ) (i : ℕ) : Tendsto (fun d=>trunc d f i) atTop (𝓝 (f i)) :=
  tendsto_const_nhds.congr' ((eventually_gt_atTop i).mono (fun d hd=>by simp [trunc,hd]))

def truncStep (l init η : ℕ→ℝ) (v : ℝ) (d t : ℕ) := stepsInf (trunc d l) (trunc d init) η v t
theorem trunc_out (l init η : ℕ→ℝ) (v : ℝ) {d i : ℕ} (h : d ≤ i) (t : ℕ) :
    truncStep l init η v d t i=0 := by
  induction t with
  | zero=>simp [truncStep,stepsInf,trunc,h.not_gt]
  | succ t ih=>simp [truncStep,stepsInf,trunc,h.not_gt,diagD] at ih ⊢;exact ih

theorem trunc_dom (l init η : ℕ→ℝ) {v : ℝ} (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i) (hv : 0 ≤ v)
    (hs : ∀ t,Summable (fun i=>l i*stepsInf l init η v t i)) (d t : ℕ) :
    (∀ i,truncStep l init η v d t i ≤ stepsInf l init η v t i) ∧
    energyInf (trunc d l) (truncStep l init η v d t) ≤ energyInf l (stepsInf l init η v t) := by
  let m:=stepsInf l init η v
  let f:=truncStep l init η v d
  have pos (j i) : 0 ≤ f j i:=stepsInf_nonneg _ _ _ _ (trunc_pos hl d) (trunc_pos hi d) hv j i
  have p (j i):0 ≤ m j i:=stepsInf_nonneg l init η v hl hi hv j i
  have get (t) (bound : ∀ i,f t i ≤ m t i) : energyInf (trunc d l) (f t) ≤ energyInf l (m t):=by
    have Z (i) := mul_le_mul (trunc_le hl d i) (bound i) (pos t i) (hl i)
    have S:=Summable.of_nonneg_of_le (fun i=>mul_nonneg (trunc_pos hl d i) (pos t i)) Z (hs t)
    exact S.tsum_le_tsum Z (hs t)
  induction t with
  | zero=>
    have H:=trunc_le hi d
    exact ⟨H,get 0 H⟩
  | succ t ih=>
    have B (i) : f (t+1) i ≤ m (t+1) i:=by
      by_cases h:i<d
      · change diagD (η t*trunc d l i)*f t i+(η t)^2*trunc d l i*(energyInf (trunc d l) (f t)+v) ≤
          diagD (η t*l i)*m t i+(η t)^2*l i*(energyInf l (m t)+v)
        rw [show trunc d l i=l i from if_pos h]
        have dp:0 ≤ diagD (η t*l i):=by unfold diagD;nlinarith only [sq_nonneg (1-η t*l i),sq_nonneg (η t*l i)]
        exact add_le_add (mul_le_mul_of_nonneg_left (ih.1 i) dp)
          (mul_le_mul_of_nonneg_left (add_le_add ih.2 le_rfl) (mul_nonneg (sq_nonneg _) (hl i)))
      · change truncStep l init η v d (t+1) i ≤ _
        rw [trunc_out _ _ _ _ (by omega)];exact p _ _
    exact ⟨B,get _ B⟩

theorem dimension_limit (l init η : ℕ→ℝ) {v : ℝ} (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i) (hv : 0 ≤ v)
    (hs : ∀ t,Summable (fun i=>l i*stepsInf l init η v t i)) (t : ℕ) :
    (∀ i,Tendsto (fun d=>truncStep l init η v d t i) atTop (𝓝 (stepsInf l init η v t i))) ∧
    Tendsto (fun d=>energyInf (trunc d l) (truncStep l init η v d t)) atTop (𝓝 (energyInf l (stepsInf l init η v t))) := by
  let m:=stepsInf l init η v
  let f:=truncStep l init η v
  have pos (d j i) : 0 ≤ f d j i:=stepsInf_nonneg _ _ _ _ (trunc_pos hl d) (trunc_pos hi d) hv j i
  have get (t) (coord : ∀ i,Tendsto (fun d=>f d t i) atTop (𝓝 (m t i))) :
      Tendsto (fun d=>energyInf (trunc d l) (f d t)) atTop (𝓝 (energyInf l (m t))) := by
    refine tendsto_tsum_of_dominated_convergence (hs t) (fun i=>(trunc_limit l i).mul (coord i)) (Eventually.of_forall fun d i=>?_ )
    rw [Real.norm_of_nonneg (mul_nonneg (trunc_pos hl d i) (pos d t i))]
    exact mul_le_mul (trunc_le hl d i) ((trunc_dom l init η hl hi hv hs d t).1 i) (pos d t i) (hl i)
  induction t with
  | zero=>exact ⟨trunc_limit init,get 0 (trunc_limit init)⟩
  | succ t ih=>
    have B (i) : Tendsto (fun d=>f d (t+1) i) atTop (𝓝 (m (t+1) i)):=by
      have A: Tendsto (fun d=>diagD (η t*l i)*f d t i + (η t)^2*l i*(energyInf (trunc d l) (f d t)+v))
          atTop (𝓝 (m (t+1) i)) :=
        ((ih.1 i).const_mul _).add ((ih.2.add_const v).const_mul _)
      refine A.congr' ((eventually_gt_atTop i).mono (fun d h=>?_))
      change _ = diagD (η t*trunc d l i)*f d t i + (η t)^2*trunc d l i*(energyInf (trunc d l) (f d t)+v)
      rw [show trunc d l i=l i from if_pos h]
    exact ⟨B,get _ B⟩
end
end Recurrent.Anytime
