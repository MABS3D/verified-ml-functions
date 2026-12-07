import Papers.MultiEpochSGD.Lean.MultiEpochRegression
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

def ref (K : ℕ→ℕ) (n : ℕ) := refRate p.mu (rounds K n)
def correction (K : ℕ→ℕ) (n : ℕ) := 2/(2-p.ref K n*p.radius^2)
def envelope (K : ℕ→ℕ) (n : ℕ) := p.initialBias/rounds K n+p.saturation/n+
  p.logCoefficient*(log (rounds K n)/rounds K n)*p.correction K n

theorem proxy_nonneg {k n : ℕ} {η : ℝ} (hk : 0<k) (ad : η∈p.steps) :
    0 ≤ p.proxy k n η := by
  obtain ⟨he,hc⟩:=(p.step_iff _).mp ad
  have B:0 ≤ meanBias p.eigen p.initial η (k*n):=by
    apply sum_nonneg;intro i _
    unfold biasEach;rw [show 2*1*(k*n)=(k*n)*2 by ring,pow_mul];positivity [p.eigen_pos i]
  have V:0 ≤ paperVariance p.eigen η p.noise k n:=by
    apply sum_nonneg;intro i _
    have li:=p.eigen_pos i;have hv:=p.positive_noise
    have cap:η*p.eigen i ≤ 1:=(mul_le_mul_of_nonneg_left (p.upper i) he.le).trans hc
    apply add_nonneg (cross_pos li.le he.le hv.le cap k n hk)
    let q:=1-η*p.eigen i
    have q0:0 ≤ q:=sub_nonneg.mpr cap;have q1:q ≤ 1:=sub_le_self _ (mul_nonneg he.le li.le)
    have E:=sub_nonneg.mpr (pow_le_one₀ q0 q1 (n:=2*k*n))
    unfold withinEach;change 0 ≤ η*p.noise/2*p.eigen i*(1-q^(2*k*n))/(2-η*p.eigen i)
    positivity [show 0<2-η*p.eigen i by linarith]
  exact add_nonneg B V

theorem ref_adm (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    ∀ᶠ n in atTop,p.ref K n∈p.steps ∧ 1 ≤ rounds K n*p.ref K n := by
  filter_upwards [refRate_adm (D:=p.radius) p.strong K hk] with n h
  exact ⟨(p.step_iff _).mpr ⟨h.2.2.1,h.2.2.2.1⟩,h.2.2.2.2⟩

theorem ref_proxy_pos (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    ∀ᶠ n in atTop,0<p.proxy (K n) n (p.ref K n) := by
  filter_upwards [p.ref_adm K hk,hk] with n h k
  obtain ⟨he,cap⟩:=(p.step_iff _).mp h.1
  let η:=p.ref K n
  have H:=variance_lower p.eigen_pos he p.positive_noise.le (fun i=>(mul_le_mul_of_nonneg_left (p.upper i) he.le).trans cap)
    (K n) n k h.2 p.slow
  have li:=p.eigen_pos p.slow
  have pos:0<1-exp (-2*1*p.eigen p.slow):=sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))
  have V:0<paperVariance p.eigen η p.noise (K n) n:=(mul_pos he (div_pos (mul_pos (mul_pos p.positive_noise li) pos) (by norm_num))).trans_le H
  have B:0 ≤ meanBias p.eigen p.initial η (K n*n):=by
    apply sum_nonneg;intro i _;unfold biasEach;rw [show 2*1*(K n*n)=(K n*n)*2 by ring,pow_mul];positivity [p.eigen_pos i]
  exact add_pos_of_nonneg_of_pos B V

theorem ref_equiv (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    Tendsto (fun n=>p.risk (K n) n (p.ref K n)/p.proxy (K n) n (p.ref K n)) atTop (𝓝 1) :=
  p.relative K (p.ref K) 1 zero_lt_one hk (p.ref_adm K hk) (refRate_scale p.strong ap.le K hk growth)

theorem ref_upper (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    ∀ᶠ n in atTop,p.proxy (K n) n (p.ref K n) ≤ p.envelope K n := by
  filter_upwards [p.ref_adm K hk,hk,eventually_gt_atTop 0,(rounds_grow K hk).eventually_gt_atTop 1] with n h k np tp
  let T:=rounds K n;let η:=p.ref K n
  have pos:0<T:=zero_lt_one.trans tp
  obtain ⟨ep,stable⟩:=(p.step_iff _).mp h.1
  have cap:=proxy_upper p.eigen p.initial p.mu (p.radius^2) η p.noise p.strong.le p.lower p.upper ep.le p.positive_noise.le stable k np
  have mu:=p.strong
  have E:exp (-2*p.mu*η*T)=1/T:=by
    rw [show -2*p.mu*η*T= -log T by dsimp only [η,ref,refRate,T];field_simp]
    rw [exp_neg,exp_log pos,one_div]
  change p.proxy (K n) n η ≤ p.initialBias*exp (-2*p.mu*η*T)+p.noise*d/(2*n)+η*p.noise/(2*(2-η*p.radius^2))*(∑ i,p.eigen i) at cap
  rw [E] at cap;refine cap.trans_eq ?_
  have den:2-η*p.radius^2≠0:=by change p.ref K n*p.radius^2 ≤ 1 at stable;dsimp only [η];linarith
  change _=p.initialBias/T+p.saturation/n+p.logCoefficient*(log T/T)*(2/(2-η*p.radius^2))
  have Eη:η*(2*p.mu*T)=log T:=by change log T/(2*p.mu*T)*(2*p.mu*T)=log T;apply div_mul_cancel₀;positivity
  rw [←Eη];dsimp only [saturation,logCoefficient]
  field_simp [den,pos.ne',mu.ne',show (n:ℝ)≠0 by exact_mod_cast np.ne'];ring

theorem correction_one (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    Tendsto (p.correction K) atTop (𝓝 1) := by
  have low:Tendsto (p.ref K) atTop (𝓝 0):=(refRate_zero p.strong).comp (rounds_grow K hk)
  have hc:Tendsto (fun n=>p.ref K n*p.radius^2) atTop (𝓝 0):=by simpa only [zero_mul] using low.mul_const (p.radius^2)
  have B:=((tendsto_const_nhds (x:=(2:ℝ))).sub hc)
  have H:=(tendsto_const_nhds (x:=(2:ℝ))).div B (by norm_num : (2:ℝ)-0≠0)
  change Tendsto (fun n=>2/(2-p.ref K n*p.radius^2)) atTop (𝓝 1)
  simpa only [Pi.div_def,Pi.sub_apply,sub_zero,div_self (by norm_num : (2:ℝ)≠0)] using H
end NoisyRegression
end
end Recurrent.MultiEpoch
