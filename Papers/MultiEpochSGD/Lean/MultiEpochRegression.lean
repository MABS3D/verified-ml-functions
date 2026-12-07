import Papers.MultiEpochSGD.Lean.MultiEpochFeasible
import Papers.MultiEpochSGD.Lean.MultiEpochProxyMin
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics

/-- Fixed data-generating model for Theorems 4.1 and 4.2, in the population eigenbasis. -/
structure NoisyRegression (Ω : Type*) [MeasurableSpace Ω] (d : ℕ) where
  law : Measure Ω
  probability : IsProbabilityMeasure law
  feature : Ω→Vec d
  eigen : Vec d
  initial : Vec d
  mu : ℝ
  radius : ℝ
  noise : ℝ
  slow : Fin d
  strong : 0<mu
  positive_noise : 0<noise
  measurable_feature : ∀ i,Measurable (fun o=>feature o i)
  bounded_feature : ∀ w,venergy (feature w) ≤ radius^2
  covariance : intMat law (fun w=>rowH (feature w))=diagonal eigen
  lower : ∀ i,mu ≤ eigen i
  min_eigen : eigen slow=mu
  signal : initial slow≠0

attribute [instance] NoisyRegression.probability
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

theorem observable (i : Fin d) : BVar (fun o=>p.feature o i) := MultiEpoch.bounded_feature p.measurable_feature p.bounded_feature i
theorem upper (i : Fin d) : p.eigen i ≤ p.radius^2 := by
  have H:=congrFun (congrFun p.covariance i) i
  have E:(∫ w,(p.feature w i)^2 ∂p.law)=p.eigen i:=by simpa only [intMat,rowH,Matrix.vecMulVec,Matrix.of_apply,diagonal_apply_eq,sq] using H
  rw [←E];have L:=integral_mono ((p.observable i).square.int p.law) (integrable_const (p.radius^2))
    (fun w=>(single_le_sum (s:=univ) (f:=fun i=>(p.feature w i)^2) (fun _ _=>sq_nonneg _) (mem_univ i)).trans (p.bounded_feature w))
  simpa only [integral_const,probReal_univ,one_smul] using L
theorem md : p.mu ≤ p.radius^2:=p.min_eigen ▸ p.upper p.slow
theorem radius_pos : 0<p.radius^2:=p.strong.trans_le p.md
theorem eigen_pos (i) : 0<p.eigen i:=p.strong.trans_le (p.lower i)
theorem trace_pos : 0<(∑ i,p.eigen i):=(p.eigen_pos p.slow).trans_le (single_le_sum (s:=univ) (fun i _=>(p.eigen_pos i).le) (mem_univ p.slow))
theorem signal_energy : 0<venergy p.initial:=(sq_pos_of_ne_zero p.signal).trans_le (single_le_sum (s:=univ) (fun i _=>sq_nonneg (p.initial i)) (mem_univ p.slow))

def risk (k n : ℕ) (η : ℝ) := actualBias p.law p.feature p.eigen p.initial η k n+actualVariance p.law p.feature p.eigen η p.noise k n
def proxy (k n : ℕ) (η : ℝ) := meanBias p.eigen p.initial η (k*n)+paperVariance p.eigen η p.noise k n
def steps := Set.Ioc (0:ℝ) (1/p.radius^2)
def optimum (k n : ℕ) := sInf (p.risk k n '' p.steps)
def logCoefficient := p.noise*(∑ i,p.eigen i)/(8*p.mu)
def saturation := p.noise*d/2
def slowBias := p.mu*(p.initial p.slow)^2/2*exp (-4*p.mu^2)
def initialBias := testBias p.eigen p.initial
theorem logc_pos : 0<p.logCoefficient:=div_pos (mul_pos p.positive_noise p.trace_pos) (mul_pos (by norm_num) p.strong)
theorem sat_pos : 0<p.saturation:=by
  have z:(0:ℝ)<d:=by exact_mod_cast (Nat.zero_lt_of_lt p.slow.isLt)
  exact div_pos (mul_pos p.positive_noise z) (by norm_num)
theorem slow_pos : 0<p.slowBias:=mul_pos (div_pos (mul_pos p.strong (sq_pos_of_ne_zero p.signal)) (by norm_num)) (exp_pos _)
theorem risk_pos (k n : ℕ) (η : ℝ) : 0 ≤ p.risk k n η:=add_nonneg
  (bias_nonneg _ _ _ _ _ (fun i=>(p.eigen_pos i).le) k n) (var_nonneg _ _ _ _ _ p.positive_noise.le k n)
theorem risk_labels {Γ : Type*} [MeasurableSpace Γ] (Q : Measure Γ) [IsProbabilityMeasure Q]
    (k n : ℕ) (η : ℝ) (Z : Fin n→Γ→ℝ) (lp : ∀ i,MemLp (Z i) 2 Q) (mean : ∀ i,(∫ o,Z i o ∂Q)=0)
    (corr : ∀ i j,(∫ o,Z i o*Z j o ∂Q)=if i=j then p.noise else 0) :
    p.risk k n η=averagedRisk p.law Q p.feature Z p.eigen p.initial η k :=
  (actual_split _ _ _ _ _ _ _ _ _ p.observable (fun i=>(p.eigen_pos i).le) lp mean corr).symm
theorem step_iff (η : ℝ) : η∈p.steps ↔ 0<η ∧ η*p.radius^2 ≤ 1:=
  and_congr_right (fun _=>(le_div_iff₀ p.radius_pos))
theorem nonempty_steps : p.steps.Nonempty:=⟨1/p.radius^2,one_div_pos.mpr p.radius_pos,le_rfl⟩
theorem nonempty_risks (k n : ℕ) : (p.risk k n '' p.steps).Nonempty:=p.nonempty_steps.image _
theorem bounded_risks (k n : ℕ) : BddBelow (p.risk k n '' p.steps):=⟨0,fun _ h=>by rcases h with ⟨η,_,rfl⟩;exact p.risk_pos _ _ _⟩
theorem opt_nonneg (k n : ℕ) : 0 ≤ p.optimum k n:=le_csInf (p.nonempty_risks k n) (fun _ h=>by rcases h with ⟨η,_,rfl⟩;exact p.risk_pos _ _ _)
theorem opt_le {η : ℝ} (k n : ℕ) (h : η∈p.steps) : p.optimum k n ≤ p.risk k n η:=csInf_le (p.bounded_risks k n) ⟨η,h,rfl⟩
theorem approx_opt {δ : ℝ} (k n : ℕ) (h : 0<δ) : ∃ η∈p.steps,p.risk k n η<p.optimum k n+δ:=by
  have H:p.optimum k n<p.optimum k n+δ:=lt_add_of_pos_right _ h
  obtain ⟨y,⟨η,e,rfl⟩,le⟩:=exists_lt_of_csInf_lt (p.nonempty_risks k n) H
  exact ⟨η,e,le⟩

theorem relative (K : ℕ→ℕ) (η : ℕ→ℝ) (a : ℝ) (ha : 0<a)
    (hk : ∀ᶠ n in atTop,0<K n) (ad : ∀ᶠ n in atTop,η n∈p.steps ∧ a ≤ rounds K n*η n)
    (s : Tendsto (fun n=>η n*(K n)*(rounds K n)^(3/4:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n=>p.risk (K n) n (η n)/p.proxy (K n) n (η n)) atTop (𝓝 1) := by
  apply replay_G1 p.law p.feature p.eigen p.initial p.observable p.covariance p.mu p.radius p.noise a
    p.strong p.md p.positive_noise ha p.lower p.upper p.bounded_feature p.slow p.min_eigen p.signal K id η _ (rounds_grow K hk) s
  filter_upwards [hk,ad,eventually_gt_atTop 0] with n k h np
  exact ⟨k,np,((p.step_iff _).mp h.1).1,((p.step_iff _).mp h.1).2,h.2⟩
end NoisyRegression
end
end Recurrent.MultiEpoch
