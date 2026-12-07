import Papers.CompleteP.Lean.CompletePEmpirical
/-! Width limit at each fixed layer. A row is the vector of independent Gaussian
innovations of one neuron, including its initial value. All neurons use the same
random coefficient vector. No exchange of width and depth limits is used. -/
namespace Recurrent.CompleteP.Width
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal Topology

def axis (q k : ℕ) : E q := if h : k<q then EuclideanSpace.single ⟨k,h⟩ 1 else 0
def coord {q} (k : ℕ) (z : E q) : ℝ := if h : k<q then z ⟨k,h⟩ else 0

def ideal {q} (φ : ℝ→ℝ) (s c : ℝ) : ℕ→E q
  | 0 => s • axis q 0
  | k+1 => let a:=ideal φ s c k
           a+(c*√(moment φ a)) • axis q (k+1)
def coefficient {q} (φ : ℝ→ℝ) (s c : ℝ) (z : ℕ→E q) (n : ℕ) : ℕ→E q
  | 0 => s • axis q 0
  | k+1 => let a:=coefficient φ s c z n k
           a+(c*√(emp φ z n a)) • axis q (k+1)
def hidden {q} (φ : ℝ→ℝ) (s c : ℝ) (z : ℕ→E q) (n k : ℕ) (i : Fin n) :=
  ⟪coefficient φ s c z n k,z i⟫_ℝ

theorem axis_inner {q} (k : ℕ) (z : E q) : ⟪axis q k,z⟫_ℝ=coord k z := by
  by_cases h : k<q
  · simp [axis,coord,h,EuclideanSpace.inner_single_left]
  · simp [axis,coord,h]
theorem hidden_zero {q} (φ : ℝ→ℝ) (s c : ℝ) (z : ℕ→E q) (n : ℕ) (i : Fin n) :
    hidden φ s c z n 0 i=s*coord 0 (z i) := by simp [hidden,coefficient,real_inner_smul_left,axis_inner]
theorem hidden_succ {q} (φ : ℝ→ℝ) (s c : ℝ) (z : ℕ→E q) (n k : ℕ) :
    hidden φ s c z n (k+1)=noiseStep φ c (hidden φ s c z n k) (fun i=>coord (k+1) (z i)) := by
  funext i
  simp only [hidden,coefficient,inner_add_left,real_inner_smul_left,axis_inner,noiseStep,scalarRms,emp,avg,←Fin.sum_univ_eq_sum_range]

theorem coeff_limit {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (s c : ℝ) (k : ℕ) :
    ∀ᵐ z ∂streams q,Tendsto (fun n=>coefficient φ s c z n k) atTop (𝓝 (ideal (q:=q) φ s c k)) := by
  induction k with
  | zero=>exact .of_forall fun _=>tendsto_const_nhds
  | succ k ih=>
    filter_upwards [ih,empirical_consistent lp (ideal (q:=q) φ s c k)] with z hz hφ
    exact hz.add (((hφ _ hz).sqrt.const_mul c).smul_const _)

/-- Eq. (9) is about an empirical squared norm, not the variance of a
single coordinate at finite width. The convergence here is almost sure
on the displayed Gaussian coupling. -/
theorem hidden_norm_limit {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (s c : ℝ) (k : ℕ) :
    ∀ᵐ z ∂streams q,Tendsto (fun n=>(∑ i : Fin n,(hidden φ s c z n k i)^2)/n)
      atTop (𝓝 (‖ideal (q:=q) φ s c k‖^2)) := by
  filter_upwards [coeff_limit (q:=q) lp s c k,empirical_consistent LipschitzWith.id (ideal (q:=q) φ s c k)] with z h m
  have H:=m _ h
  simpa only [emp,avg,hidden,←Fin.sum_univ_eq_sum_range,id_eq,moment_id] using H

theorem axis_apply_zero {q k} (i : Fin q) (hi : k < i.val) : axis q k i=0 := by
  have hk : k<q:=hi.trans i.isLt
  have ne : (⟨k,hk⟩ : Fin q)≠i:=fun he=>hi.ne (congrArg Fin.val he)
  simp [axis,hk,EuclideanSpace.single,Ne.symm ne]
theorem ideal_support {q} (φ : ℝ→ℝ) (s c : ℝ) (k : ℕ) (i : Fin q) (hi : k < i.val) :
    ideal φ s c k i=0 := by
  induction k with
  | zero=>simp [ideal,axis_apply_zero i hi]
  | succ k ih=>simp [ideal,axis_apply_zero i hi,ih (by omega)]
theorem axis_norm {q k} (hk : k<q) : ‖axis q k‖=1:=by simp [axis,hk,EuclideanSpace.single,PiLp.norm_single]
theorem moment_step {q} (φ : ℝ→ℝ) (s c : ℝ) {k : ℕ} (hk : k+1<q) :
    ‖ideal (q:=q) φ s c (k+1)‖^2=‖ideal (q:=q) φ s c k‖^2+c^2*moment φ (ideal (q:=q) φ s c k) := by
  let a:=ideal (q:=q) φ s c k
  have perp : ⟪a,axis q (k+1)⟫_ℝ=0:=by
    rw [real_inner_comm,axis_inner,coord,dif_pos hk]
    exact ideal_support φ s c k _ (by simp)
  have nn : 0≤moment φ a := integral_nonneg (fun _=>sq_nonneg _)
  change ‖a+(c*√(moment φ a)) • axis q (k+1)‖^2=_
  rw [norm_add_sq_real,real_inner_smul_right,perp,norm_smul,axis_norm hk,Real.norm_eq_abs]
  simp only [mul_zero,add_zero,mul_one,sq_abs,mul_pow,Real.sq_sqrt nn]
  rfl
theorem initial_norm {q} (hq : 0<q) (φ : ℝ→ℝ) (s c : ℝ) :
    ‖ideal (q:=q) φ s c 0‖^2=s^2 := by simp [ideal,norm_smul,axis_norm hq,Real.norm_eq_abs]

theorem relu_closed {q} {k : ℕ} (hk : k<q) (s c : ℝ) :
    ‖ideal (q:=q) (fun x=>max x 0) s c k‖^2=s^2*(1+c^2/2)^k := by
  induction k with
  | zero=>simpa using initial_norm hk (fun x=>max x 0) s c
  | succ k ih=>rw [moment_step _ _ _ hk,moment_relu,ih (by omega),pow_succ];ring

theorem relu_width_limit (l k : ℕ) (hk : k≤l) (s σ α : ℝ) :
    ∀ᵐ z ∂streams (l+1),Tendsto
      (fun n=>(∑ i : Fin n,(hidden (fun x=>max x 0) s ((l:ℝ)^(-α)*σ) z n k i)^2)/n)
      atTop (𝓝 (reluVariance (s^2) σ l α k)) := by
  have H:=hidden_norm_limit (q:=l+1) (LipschitzWith.id.max_const (0:ℝ)) s ((l:ℝ)^(-α)*σ) k
  have hs : ((l:ℝ)^(-α)*σ)^2=σ^2*(l:ℝ)^(-2*α):=by
    rw [mul_pow,mul_comm,←Real.rpow_mul_natCast (Nat.cast_nonneg l)]
    congr 2
    push_cast
    ring
  simpa only [id_eq,relu_closed (show k<l+1 by omega),hs,reluVariance] using H

end
end Recurrent.CompleteP.Width
