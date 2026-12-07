import Papers.MultiEpochSGD.Lean.MultiEpochOLSPathRisk
import Mathlib.MeasureTheory.Integral.DominatedConvergence
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter WithLp
open scoped BigOperators Topology Matrix InnerProductSpace
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {n d : ℕ}

def extend {k n : ℕ} (p : Fin k→Equiv.Perm (Fin n)) (t : ℕ) := if h:t<k then p ⟨t,h⟩ else 1
def permMean {I : Type*} [Fintype I] (f : I→ℝ) := (∑ i,f i)/(Fintype.card I:ℝ)
theorem mean_close {I : Type*} [Fintype I] [Nonempty I] (f : I→ℝ) (v b : ℝ) (h : ∀ i,|f i-v| ≤ b) :
    |permMean f-v| ≤ b:=by
  have P:0<(Fintype.card I:ℝ):=by exact_mod_cast Fintype.card_pos
  have E:permMean f-v=(∑ i,(f i-v))/(Fintype.card I):=by
    simp only [permMean,sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul];field_simp
  rw [E,abs_div,abs_of_pos P,div_le_iff₀ P];apply (abs_sum_le_sum_abs _ _).trans ((sum_le_sum (fun i _=>h i)).trans_eq ?_)
  simp [mul_comm]
def shuffledRisk (D : ℝ) (lam w : Vec d) (X : Rows n d) (z : Vec n) (k : ℕ) :=
  permMean (fun p : Fin k→Equiv.Perm (Fin n)=>pathRisk D lam w X z (extend p) k)

theorem shuffled_pointwise {D S l : ℝ} (np : 0<n) (dp : 0<D) (sp : 0 ≤ S) (lp : 0<l)
    (lam w : Vec d) (X : Rows n d) (z : Vec n) (low : coercive X l) (xb : ∀ i,vsize (X i) ≤ D) (zb : ∀ i,|z i| ≤ S) :
    (∀ k,|shuffledRisk D lam w X z k| ≤ envelope D S n lam w*(1+l^(-2:ℝ))) ∧
    Tendsto (shuffledRisk D lam w X z) atTop (𝓝 (fitRisk lam w X z)):=by
  have H:=path_risk_control D S l np dp sp lp lam w X z low xb zb
  constructor
  · intro k;simpa only [sub_zero,shuffledRisk] using mean_close (fun p : Fin k→Equiv.Perm (Fin n)=>pathRisk D lam w X z (extend p) k)
      0 _ (fun p=>by simpa only [sub_zero] using (H (extend p) k).2)
  · let a:=pathPower D l n;let B:=pathCap D S l n w;let Z:=labelCap S l
    have top:Tendsto (fun k : ℕ=>(k:ℝ)+1) atTop atTop:=tendsto_atTop_mono' atTop (Eventually.of_forall (fun (k : ℕ)=>show (k:ℝ) ≤ k+1 by linarith)) tendsto_natCast_atTop_atTop
    have lim:=((tendsto_rpow_neg_atTop (path_power_pos dp lp np)).comp top).const_mul ((popCap lam/2)*B*(B+2*Z))
    have L:Tendsto (fun k : ℕ=>popCap lam/2*(B/((k:ℝ)+1)^a)*(B+2*Z)) atTop (𝓝 0):=by
      simp only [mul_zero] at lim;apply lim.congr;intro k
      simp only [Function.comp_apply,rpow_neg (by positivity : 0 ≤ (k:ℝ)+1),a];ring
    apply tendsto_iff_norm_sub_tendsto_zero.mpr
    exact squeeze_zero (fun k=>norm_nonneg _) (fun k=>mean_close (fun p : Fin k→Equiv.Perm (Fin n)=>pathRisk D lam w X z (extend p) k)
      _ _ (fun p=>(H (extend p) k).1)) L

theorem raw_meas {X : Ω→Rows n d} {y : Ω→Vec n} (xm : ∀ i j,Measurable (fun o=>X o i j)) (ym : ∀ i,Measurable (fun o=>y o i))
    (D : ℝ) (s : ℕ→Equiv.Perm (Fin n)) (k : ℕ) : Measurable (fun o=>endPoint D (X o) (y o) s k):=by
  have XX i:Measurable (fun o=>toLp 2 (X o i)) := (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_lambda _ (xm i))
  induction k with
  | zero=>exact measurable_const
  | succ k ih=>
    let row:=fun o=>Incremental.readRow (fun i=>toLp 2 (X o i)) (s k)
    let label:=fun o=>Incremental.readRow (y o) (s k)
    let h:=fun i=>Incremental.rate k n i/D^2
    have rm i:Measurable (fun o=>row o i):=by dsimp only [row,Incremental.readRow];split_ifs ;exact XX _;exact measurable_const
    have lm i:Measurable (fun o=>label o i):=by dsimp only [label,Incremental.readRow];split_ifs ;exact ym _;exact measurable_const
    let u:=fun o=>endPoint D (X o) (y o) s k
    have M (i) : Measurable (fun o=>Incremental.rawWalk (row o) (label o) h (u o) i):=by
      induction i with
      | zero=>exact ih
      | succ i ind=>
        let v:=fun o=>Incremental.rawWalk (row o) (label o) h (u o) i
        have vm:Measurable v:=ind
        have ip:Measurable (fun o=>⟪v o,row o i⟫_ℝ):=continuous_inner.measurable.comp (vm.prodMk (rm i))
        exact vm.sub ((measurable_const.mul (ip.sub (lm i))).smul (rm i))
    exact M n

theorem path_meas {X : Ω→Rows n d} {z : Ω→Vec n} (xm : ∀ i j,Measurable (fun o=>X o i j)) (zm : ∀ i,Measurable (fun o=>z o i))
    (D : ℝ) (lam w : Vec d) (s : ℕ→Equiv.Perm (Fin n)) (k : ℕ) :
    Measurable (fun o=>pathRisk D lam w (X o) (z o) s k):=by
  have ym i:Measurable (fun o=>((X o) *ᵥ w+z o) i):=
    (Finset.measurable_fun_sum Finset.univ (fun j _=>(xm i j).mul measurable_const)).add (zm i)
  have V:=raw_meas xm ym D s k
  apply measurable_const.mul
  apply Finset.measurable_fun_sum;intro i _
  exact measurable_const.mul ((((PiLp.continuous_apply 2 _ i).measurable.comp V).sub measurable_const).pow_const 2)
theorem shuffled_meas {X : Ω→Rows n d} {z : Ω→Vec n} (xm : ∀ i j,Measurable (fun o=>X o i j)) (zm : ∀ i,Measurable (fun o=>z o i))
    (D : ℝ) (lam w : Vec d) (k : ℕ) : Measurable (fun o=>shuffledRisk D lam w (X o) (z o) k):=
  (Finset.measurable_fun_sum Finset.univ (fun p _=>path_meas xm zm D lam w (extend p) k)).div_const _

def harmonicRisk (P : Measure Ω) (x : Ω→Vec d) (Q : Measure Γ) (z : Γ→ℝ) (lam w : Vec d) (D : ℝ) (k n : ℕ) :=
  ∫ o,∫ noise,shuffledRisk D lam w (design x o) (fun i=>z (noise i)) k ∂batchLaw Q n ∂batchLaw P n

theorem nested_dominated (P : Measure Ω) [IsProbabilityMeasure P] (Q : Measure Γ) [IsProbabilityMeasure Q]
    (F : ℕ→Ω→Γ→ℝ) (G : Ω→Γ→ℝ) (b : Ω→ℝ) (fm : ∀ k,Measurable (Function.uncurry (F k))) (bi : Integrable b P)
    (control : ∀ᵐ o ∂P,∀ v,(∀ k,|F k o v| ≤ b o) ∧ Tendsto (fun k=>F k o v) atTop (𝓝 (G o v))) :
    Tendsto (fun k=>∫ o,∫ v,F k o v ∂Q ∂P) atTop (𝓝 (∫ o,∫ v,G o v ∂Q ∂P)):=by
  have slice (k : ℕ) (o : Ω) : Measurable (F k o):=(fm k).comp (measurable_prodMk_left (x:=o))
  have avg (k : ℕ) : AEStronglyMeasurable (fun o=>∫ v,F k o v ∂Q) P:=
    ((fm k).stronglyMeasurable.integral_prod_right (ν:=Q)).aestronglyMeasurable
  apply tendsto_integral_of_dominated_convergence b avg bi
  · intro k;filter_upwards [control] with o h
    simpa only [probReal_univ,mul_one] using norm_integral_le_of_norm_le_const (μ:=Q) (f:=F k o) (Eventually.of_forall (fun v=>(h v).1 k))
  · filter_upwards [control] with o h
    exact tendsto_integral_of_dominated_convergence (fun _=>b o) (fun k=>(slice k o).aestronglyMeasurable) (integrable_const _)
      (fun k=>Eventually.of_forall (fun v=>(h v).1 k)) (Eventually.of_forall (fun v=>(h v).2))

theorem data_noise_meas (x : Ω→Vec d) (hx : ∀ i,BVar (fun o=>x o i)) (z : Γ→ℝ) (hz : BVar z)
    (D : ℝ) (lam w : Vec d) (k n : ℕ) :
    Measurable (fun p : (Fin n→Ω)×(Fin n→Γ)=>shuffledRisk D lam w (design x p.1) (fun i=>z (p.2 i)) k):=by
  exact shuffled_meas (X:=fun p : (Fin n→Ω)×(Fin n→Γ)=>design x p.1) (z:=fun p i=>z (p.2 i))
    (fun i j=>(hx j).meas.comp ((measurable_pi_apply i).comp measurable_fst))
    (fun i=>hz.meas.comp ((measurable_pi_apply i).comp measurable_snd)) D lam w k

theorem infinite_epochs (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam w : Vec d) (hx : ∀ i,BVar (fun o=>x o i))
    (Q : Measure Γ) [IsProbabilityMeasure Q] (z : Γ→ℝ) (hz : BVar z) {D S : ℝ} (dp : 0<D) (sp : 0 ≤ S)
    (xb : ∀ o,vsize (x o) ≤ D) (zb : ∀ o,|z o| ≤ S) (np : 0<n) (L : CoerciveFloor P x 2 n) :
    Tendsto (fun k=>harmonicRisk P x Q z lam w D k n) atTop (𝓝 (olsRisk P x Q z lam w n)):=by
  let law:=batchLaw P n;let noise:=batchLaw Q n
  let F:=fun k (o : Fin n→Ω) (v : Fin n→Γ)=>shuffledRisk D lam w (design x o) (fun i=>z (v i)) k
  let G:=fun (o : Fin n→Ω) (v : Fin n→Γ)=>fitRisk lam w (design x o) (fun i=>z (v i))
  let C:=envelope D S n lam w
  let bound:=fun o : Fin n→Ω=>C*(1+(L.value o)^(-2:ℝ))
  have bi:Integrable bound law:=((integrable_const 1).add L.inverse).const_mul C
  change Tendsto (fun k=>∫ o,∫ v,F k o v ∂noise ∂law) atTop (𝓝 (∫ o,∫ v,G o v ∂noise ∂law))
  apply nested_dominated law noise F G bound (fun k=>data_noise_meas x hx z hz D lam w k n) bi
  filter_upwards [L.positive] with o ok
  intro v
  exact shuffled_pointwise np dp sp ok lam w (design x o) (fun i=>z (v i)) (L.lower o) (fun i=>xb _) (fun i=>zb _)
end
end Recurrent.MultiEpoch.OLS
