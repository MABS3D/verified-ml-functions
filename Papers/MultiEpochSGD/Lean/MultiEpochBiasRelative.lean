import Papers.MultiEpochSGD.Lean.MultiEpochBiasOnePass
import Papers.MultiEpochSGD.Lean.MultiEpochOptimalRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem beta_envelope {η D μ E L : ℝ} (_he : 0 ≤ η) (hm : 0 ≤ μ) (cap : η ≤ E)
    (β0 : 0 ≤ 1-η*μ*(2-η*D^2)) (t : ℕ) (sqtime : (t+1:ℝ)*η^2 ≤ L) :
    (1-η*μ*(2-η*D^2))^t ≤ exp (2*μ*E+μ*D^2*L)*exp (-2*μ*η*(t+1:ℝ)) := by
  let z:= -2*μ*η+μ*D^2*η^2
  have B : 1-η*μ*(2-η*D^2) ≤ exp z := by dsimp only [z];nlinarith only [add_one_le_exp (-2*μ*η+μ*D^2*η^2)]
  have H:=pow_le_pow_left₀ β0 B t
  rw [←exp_nat_mul] at H;rw [←exp_add]
  apply H.trans;apply exp_le_exp.mpr
  have S:=mul_le_mul_of_nonneg_left sqtime (mul_nonneg hm (sq_nonneg D))
  have C:=mul_le_mul_of_nonneg_left cap hm
  have pos:=mul_nonneg (mul_nonneg hm (sq_nonneg D)) (sq_nonneg η)
  dsimp only [z];nlinarith only [S,C,pos]

theorem power_floor {μ η L : ℝ} (h : 0 ≤ η*μ) (hh : η*μ ≤ 1/2) (t : ℕ) (sqtime : (t:ℝ)*η^2 ≤ L) :
    exp (-4*μ^2*L)*exp (-2*μ*η*t) ≤ (1-η*μ)^(2*t) := by
  have p:0<1-η*μ:=by linarith
  have A:=mul_le_mul_of_nonneg_left (log_sandwich h hh).1 (show 0 ≤ 2*(t:ℝ) by positivity)
  have S:=mul_le_mul_of_nonneg_left sqtime (sq_nonneg μ)
  rw [←exp_add,←exp_log p,←exp_nat_mul];apply exp_le_exp.mpr;push_cast
  nlinarith only [A,S]

def meanBias (lam u : Vec d) (η : ℝ) (t : ℕ) := ∑ i,biasEach (lam i) (u i) η 1 t
theorem mean_bias_diag (lam u : Vec d) (η : ℝ) (t : ℕ) :
    testBias lam (((diagonal (fun l=>1-η*lam l))^t) *ᵥ u)=meanBias lam u η t := by
  unfold testBias meanBias biasEach;rw [mul_sum]
  apply sum_congr rfl;intro i _
  rw [diagonal_pow,mulVec_diagonal];simp only [Pi.pow_apply,mul_pow,←pow_mul]
  rw [show 2*1*t=t*2 by omega];ring

theorem mean_bias_minimum {lam u : Vec d} (hs : ∀ i,0 ≤ lam i) (j : Fin d) (η : ℝ) (t : ℕ) :
    lam j*(u j)^2/2*(1-η*lam j)^(2*t) ≤ meanBias lam u η t := by
  have nonneg (i) : 0 ≤ biasEach (lam i) (u i) η 1 t:=by
    unfold biasEach;rw [show 2*1*t=2*t by omega,pow_mul];exact div_nonneg
      (mul_nonneg (mul_nonneg (hs i) (sq_nonneg _)) (pow_nonneg (sq_nonneg _) _)) (by norm_num)
  have H:=single_le_sum (s:=univ) (f:=fun i=>biasEach (lam i) (u i) η 1 t) (fun i _=>nonneg i) (mem_univ j)
  exact le_trans (le_of_eq (by unfold biasEach;rw [show 2*1*t=2*t by omega];ring)) H

def sampleBias (P : Measure Ω) (x : Ω→Vec d) (lam u : Vec d) (η : ℝ) (t : ℕ) :=
  ∫ z,testBias lam (biasRun x η t z u) ∂(batchLaw P t)

/-- Precise small-step version of the K=1 clause of G.3, uniform in sample size and
learning rate on the stated domain. The constants stay outside the time exponent. -/
theorem onepass_exp_error (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ E L : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ) (hc : η*D^2 ≤ 1) (μD : μ ≤ D^2)
    (lb : ∀ i,μ ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (u : Vec d) (t : ℕ) (ecap : η ≤ E) (sqtime : (t+1:ℝ)*η^2 ≤ L) :
    let b:=sampleBias P x lam u η (t+1)-meanBias lam u η (t+1)
    let c:=(D^2/2*venergy u)*(D^4*d)*exp (2*μ*E+μ*D^2*L)
    0 ≤ b ∧ b ≤ c*((t+1:ℝ)*η^2)*exp (-2*μ*η*(t+1:ℝ)) := by
  have H:=onepass_bias_gap P x lam hx cov η D μ he hm hc μD lb ub bound u t
  dsimp only at H
  rw [mean_step_diagonal P x hx lam cov η,mean_bias_diag] at H
  have β0:0 ≤ 1-η*μ*(2-η*D^2):=by
    have parts:=mul_nonneg (mul_nonneg (sq_nonneg η) hm) (sub_nonneg.mpr μD)
    nlinarith only [parts,sq_nonneg (1-η*μ)]
  have B:=beta_envelope he hm ecap β0 t sqtime
  refine ⟨H.1,H.2.trans ?_⟩
  have x0:=vpos u
  have X:=mul_le_mul_of_nonneg_left B (show 0 ≤ D^2/2*venergy u*((t+1:ℝ)*(η^2*D^4)*d) by positivity)
  nlinarith only [X]

theorem onepass_relative_bound (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ E L : ℝ) (he : 0 ≤ η) (hm : 0<μ) (hc : η*D^2 ≤ 1) (μD : μ ≤ D^2)
    (lb : ∀ i,μ ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (u : Vec d) (j : Fin d) (minEv : lam j=μ) (signal : u j≠0)
    (t : ℕ) (ecap : η ≤ E) (small : η*μ ≤ 1/2) (sqtime : (t+1:ℝ)*η^2 ≤ L) :
    let c:=(D^2/2*venergy u)*(D^4*d)*exp (2*μ*E+μ*D^2*L)
    let m:=μ*(u j)^2/2*exp (-4*μ^2*L)
    let b:=sampleBias P x lam u η (t+1)-meanBias lam u η (t+1)
    0 ≤ b ∧ b ≤ (c/m)*((t+1:ℝ)*η^2)*meanBias lam u η (t+1) := by
  let c:=(D^2/2*venergy u)*(D^4*d)*exp (2*μ*E+μ*D^2*L)
  let m:=μ*(u j)^2/2*exp (-4*μ^2*L)
  have mp:0<m:=by dsimp only [m];positivity
  have hp:=power_floor (mul_nonneg he hm.le) small (t+1) (by exact_mod_cast sqtime)
  have lower:=mean_bias_minimum (u:=u) (fun i=>hm.le.trans (lb i)) j η (t+1)
  rw [minEv] at lower
  have low : m*exp (-2*μ*η*(t+1:ℝ)) ≤ meanBias lam u η (t+1):=by
    have W:=mul_le_mul_of_nonneg_left hp (show 0 ≤ μ*(u j)^2/2 by positivity)
    push_cast at W;exact le_trans (le_of_eq (by dsimp only [m];ring)) (W.trans lower)
  have H:=onepass_exp_error P x lam hx cov η D μ E L he hm.le hc μD lb ub bound u t ecap sqtime
  have vp:=vpos u
  have C:0 ≤ c:=by dsimp only [c];positivity
  refine ⟨H.1,H.2.trans ?_⟩
  change c*((t+1:ℝ)*η^2)*exp (-2*μ*η*(t+1:ℝ)) ≤ _
  have B:=mul_le_mul_of_nonneg_left low (show 0 ≤ c/m*((t+1:ℝ)*η^2) by positivity)
  refine le_trans (le_of_eq ?_) B
  field_simp
end
end Recurrent.MultiEpoch
