import Papers.GRAM.Lean.Gaussian
import Mathlib.InformationTheory.KullbackLeibler.ChainRule
import Mathlib.Probability.Kernel.CompProdEqIff
import Mathlib.Probability.Kernel.RadonNikodym

/-! Equations (10)–(13). Histories are iterated products of *innovations*.
The low-level state is deterministic given the history, so a density on the
entire ambient space of high and low states is unnecessary. -/

open MeasureTheory ProbabilityTheory InformationTheory
open scoped BigOperators ENNReal

namespace Gram

/-- At fixed input, integrate the terminal decoder likelihood against the prior. -/
noncomputable def evidence {Ω : Type*} [MeasurableSpace Ω]
    (prior : Measure Ω) (emit : Ω → ℝ) : ℝ := ∫ τ, emit τ ∂prior

noncomputable def elbo {Ω : Type*} [MeasurableSpace Ω]
    (prior posterior : Measure Ω) (emit : Ω → ℝ) : ℝ :=
  (∫ τ, Real.log (emit τ) ∂posterior) - (klDiv posterior prior).toReal

/-- Jensen's inequality for log, proved by integrating its tangent at the mean. -/
theorem log_expectation_bound {Ω : Type*} [MeasurableSpace Ω]
    (q : Measure Ω) [IsProbabilityMeasure q] (w : Ω → ℝ)
    (hw : ∀ᵐ x ∂q, 0 < w x) (hi : Integrable w q)
    (hl : Integrable (fun x => Real.log (w x)) q) (hm : 0 < ∫ x, w x ∂q) :
    (∫ x, Real.log (w x) ∂q) ≤ Real.log (∫ x, w x ∂q) := by
  let m := ∫ x, w x ∂q
  have hlhs : Integrable (fun x => Real.log (w x) - Real.log m) q :=
    hl.sub (integrable_const _)
  have hrhs : Integrable (fun x => w x / m - 1) q :=
    (hi.div_const m).sub (integrable_const _)
  have h := integral_mono_ae hlhs hrhs (show ∀ᵐ x ∂q,
      Real.log (w x) - Real.log m ≤ w x / m - 1 from by
    filter_upwards [hw] with x hx
    rw [← Real.log_div hx.ne' hm.ne']
    exact Real.log_le_sub_one_of_pos (div_pos hx hm))
  rw [integral_sub hl (integrable_const _),
    integral_sub (hi.div_const m) (integrable_const _), integral_div] at h
  simp only [integral_const, probReal_univ, one_smul] at h
  change (∫ x, Real.log (w x) ∂q) - Real.log m ≤ m / m - 1 at h
  rw [div_self hm.ne', sub_self, sub_nonpos] at h
  exact h

/-- Equation (11) in the finite real-valued regime, with equivalent path laws.
The hypotheses spell out the regularity needed for a real-valued ELBO. -/
theorem elbo_le_log_evidence {Ω : Type*} [MeasurableSpace Ω]
    (prior posterior : Measure Ω) [IsProbabilityMeasure prior] [IsProbabilityMeasure posterior]
    (emit : Ω → ℝ) (hp : prior ≪ posterior) (hq : posterior ≪ prior)
    (hpos : ∀ᵐ x ∂posterior, 0 < emit x)
    (he : Integrable emit prior) (hlog : Integrable (fun x => Real.log (emit x)) posterior)
    (hkl : Integrable (llr posterior prior) posterior) (hm : 0 < evidence prior emit) :
    elbo prior posterior emit ≤ Real.log (evidence prior emit) := by
  let w := fun x => emit x * Real.exp (-llr posterior prior x)
  have hae : w =ᵐ[posterior]
      fun x => (prior.rnDeriv posterior x).toReal • emit x := by
    filter_upwards [exp_neg_llr hq] with x hx
    simp [w, hx, smul_eq_mul, mul_comm]
  have hi : Integrable w posterior :=
    ((integrable_rnDeriv_smul_iff hp).2 he).congr hae.symm
  have hmean : (∫ x, w x ∂posterior) = evidence prior emit :=
    (integral_congr_ae hae).trans (integral_rnDeriv_smul hp)
  have hwp : ∀ᵐ x ∂posterior, 0 < w x := hpos.mono fun x hx =>
    mul_pos hx (Real.exp_pos _)
  have hsplit : (fun x => Real.log (w x)) =ᵐ[posterior]
      fun x => Real.log (emit x) - llr posterior prior x := by
    filter_upwards [hpos] with x hx
    change Real.log (emit x * Real.exp (-llr posterior prior x)) =
      Real.log (emit x) - llr posterior prior x
    rw [Real.log_mul hx.ne' (Real.exp_pos _).ne', Real.log_exp, sub_eq_add_neg]
  have hb := log_expectation_bound posterior w hwp hi ((hlog.sub hkl).congr hsplit.symm)
    (hmean.symm ▸ hm)
  rw [hmean, integral_congr_ae hsplit, integral_sub hlog hkl] at hb
  simpa only [elbo, toReal_klDiv_of_measure_eq hq
    (show posterior Set.univ = prior Set.univ by simp)] using hb

abbrev History (W : Type u) : ℕ → Type u
  | 0 => PUnit
  | n + 1 => History W n × W

instance historyMeasurableSpace {W : Type*} [MeasurableSpace W] :
    (n : ℕ) → MeasurableSpace (History W n)
  | 0 => ⊤
  | n + 1 =>
    letI : MeasurableSpace (History W n) := historyMeasurableSpace n
    inferInstanceAs (MeasurableSpace (History W n × W))

/-- A prior or a target-conditioned posterior, with the input already fixed. -/
structure NoiseChain (W : Type*) [MeasurableSpace W] where
  next : (n : ℕ) → Kernel (History W n) W
  markov : ∀ n, IsMarkovKernel (next n)

instance {W : Type*} [MeasurableSpace W] (ch : NoiseChain W) (n : ℕ) :
    IsMarkovKernel (ch.next n) := ch.markov n

/-- Equation (12) in noise coordinates. The initial measure is a point mass. -/
noncomputable def pathLaw {W : Type*} [MeasurableSpace W] (ch : NoiseChain W) :
    (n : ℕ) → Measure (History W n)
  | 0 => Measure.dirac PUnit.unit
  | n + 1 => pathLaw ch n ⊗ₘ ch.next n

instance {W : Type*} [MeasurableSpace W] (ch : NoiseChain W) (n : ℕ) :
    IsProbabilityMeasure (pathLaw ch n) := by
  induction n with
  | zero =>
    change IsProbabilityMeasure (Measure.dirac PUnit.unit)
    infer_instance
  | succ n ih =>
    letI := ih
    change IsProbabilityMeasure (pathLaw ch n ⊗ₘ ch.next n)
    infer_instance

/-- The Markov state at time n is recovered by applying the recurrence to its noise prefix. -/
def terminal {S W : Type*} (update : S → W → S) (initial : S) :
    (n : ℕ) → History W n → S
  | 0, _ => initial
  | n + 1, w => update (terminal update initial n w.1) w.2

theorem measurable_terminal {S W : Type*} [MeasurableSpace S] [MeasurableSpace W]
    (update : S → W → S) (initial : S) (hu : Measurable (Function.uncurry update)) :
    ∀ n, Measurable (terminal update initial n) := by
  intro n
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    change Measurable (fun w : History W n × W =>
      Function.uncurry update (terminal update initial n w.1, w.2))
    exact hu.comp ((ih.comp measurable_fst).prodMk measurable_snd)

noncomputable def markovNoise {S W : Type*} [MeasurableSpace S] [MeasurableSpace W]
    (update : S → W → S) (initial : S) (hu : Measurable (Function.uncurry update))
    (kernel : Kernel S W) [IsMarkovKernel kernel] : NoiseChain W where
  next n := kernel.comap (terminal update initial n) (measurable_terminal update initial hu n)
  markov _ := inferInstance

/-- Only `terminal` is read by the likelihood in Equations (10) and (13). -/
def terminalEmit {S W : Type*} (update : S → W → S) (initial : S)
    (n : ℕ) (decodeLikelihood : S → ℝ) : History W n → ℝ :=
  decodeLikelihood ∘ terminal update initial n

/-- Equation (2) in state coordinates: combine the current state and sampled
innovation and apply the deterministic update. -/
noncomputable def stateTransition {S W : Type*} [MeasurableSpace S] [MeasurableSpace W]
    (update : S → W → S) (hu : Measurable (Function.uncurry update))
    (kernel : Kernel S W) : Kernel S S :=
  Kernel.deterministic (Function.uncurry update) hu ∘ₖ (Kernel.id ×ₖ kernel)

theorem stateTransition_apply {S W : Type*} [MeasurableSpace S] [MeasurableSpace W]
    (update : S → W → S) (hu : Measurable (Function.uncurry update))
    (kernel : Kernel S W) [IsMarkovKernel kernel] (s : S) :
    stateTransition update hu kernel s = (kernel s).map (update s) := by
  rw [stateTransition, Kernel.deterministic_comp_eq_map hu, Kernel.map_apply _ hu,
    Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod, Measure.map_map hu measurable_prodMk_left]
  rfl

def stateHistory {S W : Type*} (update : S → W → S) (initial : S) :
    (n : ℕ) → History W n → History S n
  | 0, _ => PUnit.unit
  | n + 1, w => (stateHistory update initial n w.1, terminal update initial (n + 1) w)

def lastState {S : Type*} (initial : S) :
    (n : ℕ) → History S n → S
  | 0, _ => initial
  | _ + 1, z => z.2

def recoverHistory {S W : Type*} (recover : S → S → W) (initial : S) :
    (n : ℕ) → History S n → History W n
  | 0, _ => PUnit.unit
  | n + 1, z =>
    (recoverHistory recover initial n z.1, recover (lastState initial n z.1) z.2)

theorem stateHistory_leftInverse {S W : Type*} (update : S → W → S) (recover : S → S → W)
    (initial : S) (h : ∀ s w, recover s (update s w) = w) :
    ∀ n, Function.LeftInverse (recoverHistory recover initial n) (stateHistory update initial n) := by
  have last : ∀ n w, lastState initial n (stateHistory update initial n w) =
      terminal update initial n w := by
    intro n w
    cases n <;> rfl
  intro n
  induction n with
  | zero => intro w; cases w; rfl
  | succ n ih =>
    intro w
    change (recoverHistory recover initial n (stateHistory update initial n w.1),
      recover (lastState initial n (stateHistory update initial n w.1))
        (update (terminal update initial n w.1) w.2)) = w
    rw [ih w.1, last, h]

theorem recover_residual {X E H L Logits : Type*} [AddCommGroup H]
    (a : Architecture X E H L Logits) (k : ℕ) (e : E) (z : Latents H L) (ε : H) :
    (transition a k e (fun _ => ε) z).high - (proposal a k e z).1 = ε := by
  change (proposal a k e z).1 + ε - (proposal a k e z).1 = ε
  exact add_sub_cancel_left (proposal a k e z).1 ε

/-- Changing from innovations to an injective measurable trajectory chart
preserves KL. For residual dynamics the inverse reads each residual from its
previous and current state. -/
theorem klDiv_map_embedding {A B : Type*} [MeasurableSpace A] [MeasurableSpace B]
    (q p : Measure A) [IsFiniteMeasure q] [IsFiniteMeasure p] (h : q ≪ p)
    {f : A → B} (hf : MeasurableEmbedding f) :
    klDiv (q.map f) (p.map f) = klDiv q p := by
  have hmap : q.map f ≪ p.map f := by
    rw [← Measure.withDensity_rnDeriv_eq _ _ h, hf.map_withDensity_rnDeriv]
    exact withDensity_absolutelyContinuous _ _
  have hg : Measurable (fun x : B =>
      ENNReal.ofReal (klFun (((q.map f).rnDeriv (p.map f) x).toReal))) :=
    (measurable_klFun.comp (Measure.measurable_rnDeriv _ _).ennreal_toReal).ennreal_ofReal
  rw [klDiv_eq_lintegral_klFun_of_ac hmap, klDiv_eq_lintegral_klFun_of_ac h,
    lintegral_map hg hf.measurable]
  apply lintegral_congr_ae
  filter_upwards [hf.rnDeriv_map q p] with x hx
  simp [hx]

/-- The outer product is the independent width axis in Algorithm 2. -/
noncomputable def independentPaths {W : Type*} [MeasurableSpace W]
    (prior : NoiseChain W) (depth width : ℕ) : Measure (Fin width → History W depth) :=
  Measure.pi fun _ => pathLaw prior depth

instance {W : Type*} [MeasurableSpace W] (prior : NoiseChain W) (depth width : ℕ) :
    IsProbabilityMeasure (independentPaths prior depth width) := by
  unfold independentPaths
  infer_instance

/-- Conditional cost expressed on the joint law with the same posterior prefix
on both sides. A lemma below identifies it with the expectation of the one-step KL. -/
noncomputable def stepKL {W : Type*} [MeasurableSpace W]
    (q p : NoiseChain W) (n : ℕ) : ℝ≥0∞ :=
  klDiv (pathLaw q n ⊗ₘ q.next n) (pathLaw q n ⊗ₘ p.next n)

theorem pathKL_eq_sum {W : Type*} [MeasurableSpace W] (q p : NoiseChain W) (n : ℕ) :
    klDiv (pathLaw q n) (pathLaw p n) = ∑ t ∈ Finset.range n, stepKL q p t := by
  induction n with
  | zero =>
    simp [pathLaw, klDiv_self]
  | succ n ih =>
    change klDiv (pathLaw q n ⊗ₘ q.next n) (pathLaw p n ⊗ₘ p.next n) = _
    rw [klDiv_compProd_eq_add, ih, Finset.sum_range_succ, stepKL]

/-- Convert a conditional joint KL into the posterior expectation of the one-step
KL. The absolute continuity and integrability concern this one transition. -/
theorem conditionalKL_as_expected {A W : Type*} [MeasurableSpace A] [MeasurableSpace W]
    [MeasurableSpace.CountablyGenerated W] (μ : Measure A) [IsProbabilityMeasure μ]
    (κ η : Kernel A W) [IsMarkovKernel κ] [IsMarkovKernel η]
    (h : μ ⊗ₘ κ ≪ μ ⊗ₘ η)
    (hi : Integrable (llr (μ ⊗ₘ κ) (μ ⊗ₘ η)) (μ ⊗ₘ κ)) :
    (klDiv (μ ⊗ₘ κ) (μ ⊗ₘ η)).toReal =
      ∫ a, (klDiv (κ a) (η a)).toReal ∂μ := by
  have hac := Measure.absolutelyContinuous_compProd_right_iff.mp h
  let f := fun z : A × W => κ.rnDeriv η z.1 z.2
  have hf : Measurable f := κ.measurable_rnDeriv η
  have heq : μ ⊗ₘ κ = (μ ⊗ₘ η).withDensity f := by
    calc
      _ = μ ⊗ₘ η.withDensity (κ.rnDeriv η) :=
        Measure.compProd_congr (hac.mono fun _ ha => (Kernel.withDensity_rnDeriv_eq ha).symm)
      _ = _ := Measure.compProd_withDensity hf
  have hr : (μ ⊗ₘ κ).rnDeriv (μ ⊗ₘ η) =ᵐ[μ ⊗ₘ η] f := by
    rw [heq]
    exact Measure.rnDeriv_withDensity _ hf
  have hlog : llr (μ ⊗ₘ κ) (μ ⊗ₘ η) =ᵐ[μ ⊗ₘ κ]
      fun z => Real.log (f z).toReal := by
    filter_upwards [h.ae_le hr] with z hz
    simp [llr, hz]
  rw [toReal_klDiv_of_measure_eq h (by simp), integral_congr_ae hlog,
    Measure.integral_compProd (hi.congr hlog)]
  apply integral_congr_ae
  filter_upwards [hac] with a ha
  rw [toReal_klDiv_of_measure_eq ha (by simp)]
  apply integral_congr_ae
  filter_upwards [ha.ae_le (κ.rnDeriv_eq_rnDeriv_measure (η := η) (a := a))] with w hw
  simp [f, llr, hw]

/-- Equation (13): reconstruction on the terminal law minus all transition costs.
The ENNReal sum preserves the meaning of infinite KL before conversion to real. -/
noncomputable def fullElbo {W : Type*} [MeasurableSpace W] (q p : NoiseChain W)
    (n : ℕ) (emit : History W n → ℝ) : ℝ :=
  (∫ w, Real.log (emit w) ∂pathLaw q n) - (∑ t ∈ Finset.range n, stepKL q p t).toReal

theorem fullElbo_eq_elbo {W : Type*} [MeasurableSpace W] (q p : NoiseChain W)
    (n : ℕ) (emit : History W n → ℝ) :
    fullElbo q p n emit = elbo (pathLaw p n) (pathLaw q n) emit := by
  unfold fullElbo elbo
  rw [pathKL_eq_sum]

theorem fullElbo_eq_transition_expectations {W : Type*} [MeasurableSpace W]
    [MeasurableSpace.CountablyGenerated W] (q p : NoiseChain W) (n : ℕ)
    (emit : History W n → ℝ)
    (h : ∀ t ∈ Finset.range n, pathLaw q t ⊗ₘ q.next t ≪ pathLaw q t ⊗ₘ p.next t)
    (hi : ∀ t ∈ Finset.range n,
      Integrable (llr (pathLaw q t ⊗ₘ q.next t) (pathLaw q t ⊗ₘ p.next t))
        (pathLaw q t ⊗ₘ q.next t))
    (hf : ∀ t ∈ Finset.range n, stepKL q p t ≠ ∞) :
    fullElbo q p n emit = (∫ w, Real.log (emit w) ∂pathLaw q n) -
      ∑ t ∈ Finset.range n, ∫ w, (klDiv (q.next t w) (p.next t w)).toReal ∂pathLaw q t := by
  rw [fullElbo, ENNReal.toReal_sum hf]
  congr 1
  exact Finset.sum_congr rfl fun t ht =>
    conditionalKL_as_expected (pathLaw q t) (q.next t) (p.next t) (h t ht) (hi t ht)

end Gram
