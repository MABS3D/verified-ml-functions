import Papers.ICALM.Lean.Metrics
import Papers.HRMerge.Lean.Theory
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! Appendix E.7, including the fixed-grid and multistart error guarantees. -/

namespace ICALM
open SelectiveQA MeasureTheory
open scoped BigOperators ENNReal NNReal
noncomputable section

def uncertainty (confidence : ℝ) : ℝ := 1 - confidence

theorem uncertainty_acceptance (confidence cutoff : ℝ) :
    uncertainty confidence ≤ cutoff ↔ 1 - cutoff ≤ confidence := by
  unfold uncertainty
  constructor <;> intro h <;> linarith

def acceptedAt {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ) (cutoff : ℝ) : Finset I :=
  items.filter (fun i => uncertaintyScore i ≤ cutoff)

def acceptedSampleCount {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ) (cutoff : ℝ) : ℕ :=
  (acceptedAt items uncertaintyScore cutoff).card

theorem acceptedAt_mono {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ)
    {low high : ℝ} (h : low ≤ high) :
    acceptedAt items uncertaintyScore low ⊆ acceptedAt items uncertaintyScore high := by
  intro i hi
  obtain ⟨hm, hu⟩ := Finset.mem_filter.mp hi
  exact Finset.mem_filter.mpr ⟨hm, hu.trans h⟩

def acceptedErrorCount {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ)
    (error : I → Bool) (cutoff : ℝ) : ℕ :=
  count (acceptedAt items uncertaintyScore cutoff) error

theorem accepted_counts_eq_sums {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ)
    (error : I → Bool) (cutoff : ℝ) :
    (acceptedSampleCount items uncertaintyScore cutoff : ℝ) =
      (∑ i ∈ items, indicator (decide (uncertaintyScore i ≤ cutoff))) ∧
    (acceptedErrorCount items uncertaintyScore error cutoff : ℝ) =
      (∑ i ∈ items, indicator (decide (uncertaintyScore i ≤ cutoff)) * indicator (error i)) := by
  constructor
  · have h : acceptedAt items uncertaintyScore cutoff =
          items.filter (fun i => decide (uncertaintyScore i ≤ cutoff) = true) := by
        ext i
        simp [acceptedAt]
    rw [acceptedSampleCount, h]
    exact count_eq_sum _ _
  · rw [acceptedErrorCount, count_eq_sum, acceptedAt, Finset.sum_filter]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : uncertaintyScore i ≤ cutoff <;> simp [indicator, h]

theorem accepted_errors_le {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ)
    (error : I → Bool) (cutoff : ℝ) :
    acceptedErrorCount items uncertaintyScore error cutoff ≤
      acceptedSampleCount items uncertaintyScore cutoff :=
  count_le_card _ _

def cfar (n k : ℕ) : ℝ := if n = 0 then 0 else fraction k n

def empiricalCFAR {I : Type*} (items : Finset I) (uncertaintyScore : I → ℝ)
    (error : I → Bool) (cutoff : ℝ) : ℝ :=
  cfar (acceptedSampleCount items uncertaintyScore cutoff)
    (acceptedErrorCount items uncertaintyScore error cutoff)

theorem empiricalCFAR_at_one {I : Type*} (items : Finset I) (scores : I → ℝ) (error : I → Bool)
    (h : ∀ i ∈ items, scores i ≤ 1) : empiricalCFAR items scores error 1 = share items error := by
  have hall : acceptedAt items scores 1 = items := Finset.filter_eq_self.mpr h
  simp only [empiricalCFAR, acceptedSampleCount, acceptedErrorCount, hall, cfar, share]
  split
  · rename_i hempty
    simp [fraction, hempty]
  · rfl

def populationFAR {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (u : Ω → ℝ) (error : Ω → Bool) (cutoff : ℝ) : ℝ :=
  μ.real {ω | u ω ≤ cutoff ∧ error ω = true} / μ.real {ω | u ω ≤ cutoff}

def betaKernel (a b : ℕ) (x : ℝ) : ℝ := x ^ (a - 1) * (1 - x) ^ (b - 1)

/-- The beta CDF on [0,1] for the positive integer shapes used by Clopper–Pearson. -/
def betaCDF (a b : ℕ) (x : ℝ) : ℝ :=
  (∫ t in (0 : ℝ)..x, betaKernel a b t) / (∫ t in (0 : ℝ)..1, betaKernel a b t)

def betaQuantile (level : ℝ) (a b : ℕ) : ℝ :=
  sInf {x : ℝ | x ∈ Set.Icc (0 : ℝ) 1 ∧ level ≤ betaCDF a b x}

def cpUpper (n k : ℕ) (α : ℝ) : ℝ :=
  if k < n then betaQuantile (1 - α) (k + 1) (n - k) else 1

def bonferroniLevel (δ : ℝ) (points : ℕ) : ℝ := δ / points

def bonferroniUCB (n k points : ℕ) (δ : ℝ) : ℝ :=
  cpUpper n k (bonferroniLevel δ points)

def binomialAtom (n j : ℕ) (p : ℝ) : ℝ := (n.choose j : ℝ) * p ^ j * (1 - p) ^ (n - j)

def binomialLowerTail (n k : ℕ) (p : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (min k n + 1), binomialAtom n j p

theorem binomialLowerTail_full (n : ℕ) (p : ℝ) : binomialLowerTail n n p = 1 := by
  calc
    _ = (p + (1 - p)) ^ n := by
      rw [add_pow]
      simp only [binomialLowerTail, min_self, binomialAtom]
      exact Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [show p + (1 - p) = (1 : ℝ) by ring, one_pow]

theorem binomialAtom_nonneg (n j : ℕ) {p : ℝ} (hp : p ∈ Set.Icc (0 : ℝ) 1) :
    0 ≤ binomialAtom n j p := by
  have h₀ := hp.1
  have h₁ : 0 ≤ 1 - p := sub_nonneg.mpr hp.2
  unfold binomialAtom
  positivity

def binomialPValue (n k : ℕ) (target : ℝ) : ℝ :=
  if n = 0 then 1 else binomialLowerTail n k target

theorem binomialPValue_eq_tail (n k : ℕ) (target : ℝ) :
    binomialPValue n k target = binomialLowerTail n k target := by
  cases n
  · simp [binomialPValue, binomialLowerTail, binomialAtom]
  · simp [binomialPValue]

/-- At the target itself, the rejection set has binomial mass at most the test level. -/
theorem binomial_pvalue_mass_at_boundary (n : ℕ) {target α : ℝ}
    (htarget : target ∈ Set.Icc (0 : ℝ) 1) (hα : 0 ≤ α) :
    (∑ j ∈ (Finset.range (n + 1)).filter (fun j => binomialPValue n j target ≤ α),
      binomialAtom n j target) ≤ α := by
  let rejections := (Finset.range (n + 1)).filter (fun j => binomialPValue n j target ≤ α)
  change (∑ j ∈ rejections, binomialAtom n j target) ≤ α
  by_cases hn : rejections.Nonempty
  · let k := rejections.max' hn
    have hk : k ∈ rejections := rejections.max'_mem hn
    have hk' : k ≤ n := Nat.le_of_lt_succ (Finset.mem_range.mp (Finset.mem_filter.mp hk).1)
    have hsubset : rejections ⊆ Finset.range (k + 1) :=
      fun j hj => Finset.mem_range.mpr (Nat.lt_succ_of_le (rejections.le_max' j hj))
    calc
      _ ≤ ∑ j ∈ Finset.range (k + 1), binomialAtom n j target :=
        Finset.sum_le_sum_of_subset_of_nonneg hsubset (fun j _ _ => binomialAtom_nonneg n j htarget)
      _ = binomialPValue n k target := by
        rw [binomialPValue_eq_tail, binomialLowerTail, min_eq_left hk']
      _ ≤ α := (Finset.mem_filter.mp hk).2
  · simpa only [Finset.not_nonempty_iff_eq_empty.mp hn, Finset.sum_empty] using hα

def multistartUCB (n k starts : ℕ) (δ : ℝ) : ℝ :=
  cpUpper n k (δ / starts)

theorem cpUpper_all_errors (n : ℕ) (α : ℝ) : cpUpper n n α = 1 := by simp [cpUpper]

theorem binomialPValue_all_errors (n : ℕ) (target : ℝ) : binomialPValue n n target = 1 := by
  simp [binomialPValue, binomialLowerTail_full]

/-- At the trivial target one, the printed UCB inequality includes the all-error endpoint. -/
theorem tests_at_target_one (n : ℕ) {α : ℝ} (hα : α < 1) :
    cpUpper n n α ≤ 1 ∧ ¬ binomialPValue n n 1 ≤ α := by
  simp [cpUpper_all_errors, binomialPValue_all_errors, not_le_of_gt hα]

def publishedUncertaintyGrid (i : Fin 101) : ℝ := (i.val : ℝ) / 100
def publishedFailureBudget : ℝ := 1/20

def mostPermissive {m : ℕ} (allowed : Fin m → Prop) : Option (Fin m) := by
  classical
  exact ((List.finRange m).filter (fun j => decide (allowed j))).argmax Fin.val

theorem mostPermissive_spec {m : ℕ} (allowed : Fin m → Prop) {j : Fin m}
    (h : mostPermissive allowed = some j) : allowed j ∧ ∀ i, allowed i → i ≤ j := by
  classical
  obtain ⟨hm, hb, _⟩ := List.argmax_eq_some_iff.mp h
  exact ⟨by simpa using (List.mem_filter.mp hm).2,
    fun i hi => hb i (List.mem_filter.mpr ⟨by simp, decide_eq_true hi⟩)⟩

def bonferroniSelection {m : ℕ} (upper : Fin m → ℝ) (target : ℝ) : Option (Fin m) :=
  mostPermissive (fun j => upper j ≤ target)

def certifiedPath {m : ℕ} (pValue : Fin m → ℝ) (α : ℝ) (start ending : Fin m) : Prop :=
  start ≤ ending ∧ ∀ j, start ≤ j → j ≤ ending → pValue j ≤ α

def certifiedByAnyStart {J : Type*} {m : ℕ} (starts : J → Fin m)
    (pValue : Fin m → ℝ) (α : ℝ) (ending : Fin m) : Prop :=
  ∃ s, certifiedPath pValue α (starts s) ending

def multistartSelection {J : Type*} {m : ℕ} (starts : J → Fin m)
    (pValue : Fin m → ℝ) (α : ℝ) : Option (Fin m) :=
  mostPermissive (certifiedByAnyStart starts pValue α)

def bonferroniFromCalibration {I : Type*} {m : ℕ} (items : Finset I)
    (scores : I → ℝ) (errors : I → Bool) (grid : Fin m → ℝ) (δ target : ℝ) : Option ℝ :=
  let upper := fun i =>
    bonferroniUCB (acceptedSampleCount items scores (grid i))
      (acceptedErrorCount items scores errors (grid i)) m δ
  (bonferroniSelection upper target).map grid

def multistartFromCalibration {I J : Type*} [Fintype J] {m : ℕ} (items : Finset I)
    (scores : I → ℝ) (errors : I → Bool) (grid : Fin m → ℝ)
    (starts : J → Fin m) (δ target : ℝ) : Option ℝ :=
  let p := fun i =>
    binomialPValue (acceptedSampleCount items scores (grid i))
      (acceptedErrorCount items scores errors (grid i)) target
  (multistartSelection starts p (δ / Fintype.card J)).map grid

def deploymentAccepts (threshold : Option ℝ) (confidence : ℝ) : Prop :=
  ∃ cutoff, threshold = some cutoff ∧ uncertainty confidence ≤ cutoff

theorem bonferroni_selection_safe {m : ℕ} (upper risks : Fin m → ℝ)
    (target : ℝ) (hband : ∀ i, risks i ≤ upper i) {selected : Fin m}
    (h : bonferroniSelection upper target = some selected) : risks selected ≤ target :=
  (hband selected).trans (mostPermissive_spec (fun i => upper i ≤ target) h).1

theorem multistart_selection_safe {J : Type*} {m : ℕ} (starts : J → Fin m)
    (pValue risks : Fin m → ℝ) (α target : ℝ) {selected : Fin m}
    (h : multistartSelection starts pValue α = some selected)
    (hvalid : ∀ j, certifiedByAnyStart starts pValue α j → risks j ≤ target) :
    risks selected ≤ target :=
  hvalid selected (mostPermissive_spec _ h).1

/-- Proposition 1 takes the one-sided fixed-cutoff coverage as a hypothesis. -/
theorem bonferroni_failure_mass {Ω : Type*} [MeasurableSpace Ω] {m : ℕ} [Nonempty (Fin m)]
    (μ : Measure Ω) (risks : Fin m → ℝ) (upper : Ω → Fin m → ℝ) (δ : ℝ≥0∞)
    (hFixed : ∀ i, μ {ω | upper ω i < risks i} ≤ δ / (m : ℝ≥0∞)) :
    μ {ω | ∃ i, upper ω i < risks i} ≤ δ := by
  let bad (i : Fin m) : Set Ω := {ω | upper ω i < risks i}
  have hmass := HRMerge.finite_failure_mass μ bad δ (fun i => by
    simpa only [Fintype.card_fin] using hFixed i)
  refine (measure_mono ?_).trans hmass
  rintro ω ⟨i, hi⟩
  exact Set.mem_iUnion.mpr ⟨i, hi⟩

theorem bonferroni_success_mass {Ω : Type*} [MeasurableSpace Ω] {m : ℕ} [Nonempty (Fin m)]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (risks : Fin m → ℝ)
    (upper : Ω → Fin m → ℝ) (δ : ℝ≥0∞)
    (hMeasurable : MeasurableSet {ω | ∃ i, upper ω i < risks i})
    (hFixed : ∀ i, μ {ω | upper ω i < risks i} ≤ δ / (m : ℝ≥0∞)) :
    1 - δ ≤ μ {ω | ∀ i, risks i ≤ upper ω i} := by
  have hgood : {ω | ∀ i, risks i ≤ upper ω i} = {ω | ∃ i, upper ω i < risks i}ᶜ := by
    ext ω
    simp [not_lt]
  rw [hgood]
  exact HRMerge.success_mass_at_least μ hMeasurable
    (bonferroni_failure_mass μ risks upper δ hFixed)

/-- Each unsafe certificate implies rejection at the first true null on its path. -/
theorem path_failure_mass {Ω : Type*} [MeasurableSpace Ω] {m : ℕ}
    (μ : Measure Ω) (risks : Fin m → ℝ) (pValue : Ω → Fin m → ℝ)
    (α target : ℝ) (allotted : ℝ≥0∞) (start : Fin m)
    (hValid : ∀ j, target ≤ risks j → μ {ω | pValue ω j ≤ α} ≤ allotted) :
    μ {ω | ∃ j, certifiedPath (pValue ω) α start j ∧ target < risks j} ≤ allotted := by
  let nulls := Finset.univ.filter (fun j : Fin m => start ≤ j ∧ target ≤ risks j)
  by_cases hn : nulls.Nonempty
  · let first := nulls.min' hn
    have hfirst : start ≤ first ∧ target ≤ risks first :=
      (Finset.mem_filter.mp (nulls.min'_mem hn)).2
    refine (measure_mono ?_).trans (hValid first hfirst.2)
    rintro ω ⟨j, hpath, hrisk⟩
    have hj : j ∈ nulls := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hpath.1, hrisk.le⟩
    exact hpath.2 first hfirst.1 (nulls.min'_le j hj)
  · have hempty : {ω | ∃ j, certifiedPath (pValue ω) α start j ∧ target < risks j} = ∅ := by
      apply Set.eq_empty_iff_forall_notMem.mpr
      rintro ω ⟨j, hpath, hrisk⟩
      exact hn ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hpath.1, hrisk.le⟩⟩
    rw [hempty, measure_empty]
    exact bot_le

/-- Proposition 2 needs fixed-null p-value validity and prespecified starts. -/
theorem multistart_failure_mass {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] [Nonempty J] {m : ℕ}
    (μ : Measure Ω) (starts : J → Fin m) (risks : Fin m → ℝ) (pValue : Ω → Fin m → ℝ)
    (δ : ℝ≥0) (target : ℝ)
    (hValid : ∀ j, target ≤ risks j →
      μ {ω | pValue ω j ≤ (δ : ℝ) / Fintype.card J} ≤ (δ : ℝ≥0∞) / Fintype.card J) :
    μ {ω | ∃ j, certifiedByAnyStart starts (pValue ω) ((δ : ℝ) / Fintype.card J) j ∧ target < risks j}
      ≤ δ := by
  let α : ℝ := (δ : ℝ) / Fintype.card J
  let bad (s : J) : Set Ω := {ω | ∃ j, certifiedPath (pValue ω) α (starts s) j ∧ target < risks j}
  have hmass := HRMerge.finite_failure_mass μ bad (δ : ℝ≥0∞) (fun s =>
    path_failure_mass μ risks pValue α target _ (starts s) hValid)
  refine (measure_mono ?_).trans hmass
  rintro ω ⟨j, ⟨s, hs⟩, hr⟩
  exact Set.mem_iUnion.mpr ⟨s, j, hs, hr⟩

theorem multistart_success_mass {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] [Nonempty J] {m : ℕ}
    (μ : Measure Ω) [IsProbabilityMeasure μ] (starts : J → Fin m) (risks : Fin m → ℝ)
    (pValue : Ω → Fin m → ℝ) (δ : ℝ≥0) (target : ℝ)
    (hMeasurable : MeasurableSet
      {ω | ∃ j, certifiedByAnyStart starts (pValue ω) ((δ : ℝ) / Fintype.card J) j ∧ target < risks j})
    (hValid : ∀ j, target ≤ risks j →
      μ {ω | pValue ω j ≤ (δ : ℝ) / Fintype.card J} ≤ (δ : ℝ≥0∞) / Fintype.card J) :
    1 - (δ : ℝ≥0∞) ≤
      μ {ω | ∀ j, certifiedByAnyStart starts (pValue ω) ((δ : ℝ) / Fintype.card J) j → risks j ≤ target} := by
  have hgood : {ω | ∀ j, certifiedByAnyStart starts (pValue ω) ((δ : ℝ) / Fintype.card J) j →
      risks j ≤ target} =
      {ω | ∃ j, certifiedByAnyStart starts (pValue ω) ((δ : ℝ) / Fintype.card J) j ∧ target < risks j}ᶜ := by
    ext ω
    simp [not_and, not_lt]
  rw [hgood]
  exact HRMerge.success_mass_at_least μ hMeasurable
    (multistart_failure_mass μ starts risks pValue δ target hValid)

end
end ICALM
