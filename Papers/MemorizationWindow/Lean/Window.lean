import Papers.HRMerge.Lean.Core

/-! Loss retention, token intervals, and the two constraints on repeated epochs. -/

namespace MemorizationWindow
open scoped BigOperators
noncomputable section

/-- Equation (2), where probabilities already condition on the preceding tokens. -/
def sampleNLL {tokens : ℕ} (probability : Fin tokens → ℝ) : ℝ :=
  -HRMerge.mean (fun j => Real.log (probability j))

/-- Equation (1), with loss supplied on the same sample at each checkpoint. -/
def retentionGap (loss : ℕ → ℝ) (first lag : ℕ) : ℝ :=
  loss first - loss (first + lag)

/-- Equation (3) asks for persistence across the whole interval. -/
def memorized (gap : ℝ → ℝ) (ε horizon : ℝ) : Prop :=
  ∀ lag ∈ Set.Ioc (0 : ℝ) horizon, ε ≤ gap lag

theorem memorized_mono {gap : ℝ → ℝ} {ε earlier later : ℝ} (h : earlier ≤ later) :
    memorized gap ε later → memorized gap ε earlier := by
  intro hl lag hs
  exact hl lag ⟨hs.1, hs.2.trans h⟩

def retentionSet (gap : ℝ → ℝ) (ε : ℝ) : Set ℝ :=
  {lag | 0 ≤ lag ∧ ε ≤ gap lag}

/-- Equation (4) uses the last threshold crossing, including possible later recoveries. -/
def retentionWindow (gap : ℝ → ℝ) (ε : ℝ) : ℝ := sSup (retentionSet gap ε)

theorem memorized_le_retentionWindow {gap : ℝ → ℝ} {ε horizon : ℝ}
    (hpos : 0 < horizon) (hb : BddAbove (retentionSet gap ε))
    (hm : memorized gap ε horizon) : horizon ≤ retentionWindow gap ε :=
  le_csSup hb ⟨hpos.le, hm _ ⟨hpos, le_rfl⟩⟩

theorem below_threshold_after_window {gap : ℝ → ℝ} {ε lag : ℝ}
    (hb : BddAbove (retentionSet gap ε)) (hn : 0 ≤ lag)
    (h : retentionWindow gap ε < lag) : gap lag < ε := by
  exact lt_of_not_ge (fun hgap => (not_le_of_gt h) (le_csSup hb ⟨hn, hgap⟩))

def observedRetentionWindow (gap : ℕ → ℝ) (ε : ℝ) (observed : List ℕ) : Option ℕ :=
  (observed.filter (fun lag => decide (ε ≤ gap lag))).argmax id

/-- Equation (5) as an argmax predicate with its full interval. -/
def generalizationMaximum (score : ℝ → ℝ) (budget lag : ℝ) : Prop :=
  lag ∈ Set.Ioc (0 : ℝ) budget ∧ ∀ t ∈ Set.Ioc (0 : ℝ) budget, score t ≤ score lag

def selectGeneralizationWindow (score : ℕ → ℝ) (budget : ℕ)
    (observed : List ℕ) : Option ℕ :=
  (observed.filter (fun lag => decide (0 < lag ∧ lag ≤ budget))).argmax score

theorem selectGeneralizationWindow_spec (score : ℕ → ℝ) (budget : ℕ) (observed : List ℕ)
    {lag : ℕ} (hr : selectGeneralizationWindow score budget observed = some lag) :
    (lag ∈ observed ∧ 0 < lag ∧ lag ≤ budget) ∧
      ∀ t ∈ observed, 0 < t → t ≤ budget → score t ≤ score lag := by
  obtain ⟨hm, hmax, _⟩ := List.argmax_eq_some_iff.mp hr
  have hm' : lag ∈ observed ∧ 0 < lag ∧ lag ≤ budget := by
    simpa only [List.mem_filter, decide_eq_true_eq] using hm
  exact ⟨hm', fun t ht h0 hb => hmax t (List.mem_filter.mpr ⟨ht, decide_eq_true ⟨h0, hb⟩⟩)⟩

/-- Equation (6). -/
def effectiveWindow (retention generalization : ℝ) : ℝ := min retention generalization

theorem effectiveWindow_le_both (retention generalization : ℝ) :
    effectiveWindow retention generalization ≤ retention ∧
      effectiveWindow retention generalization ≤ generalization :=
  ⟨min_le_left _ _, min_le_right _ _⟩

/-- Equations (7) and (10) are criteria in the paper's model of reuse. -/
def safeReuse (length retention generalization : ℝ) (epochs maximum : ℕ) : Prop :=
  effectiveWindow retention generalization ≤ length ∧ epochs ≤ maximum

def safeMixture (length retention generalization lowFraction : ℝ) (epochs maximum : ℕ) : Prop :=
  safeReuse length retention generalization epochs maximum ∧ 0 < lowFraction

/-- Equation (8) searches epochs one through the budget. -/
def epochMaximum (budget : ℕ) (score : ℕ → ℝ) : Option ℕ :=
  ((List.range budget).map Nat.succ).argmax score

theorem epochMaximum_spec (budget : ℕ) (score : ℕ → ℝ) {epoch : ℕ}
    (h : epochMaximum budget score = some epoch) :
    0 < epoch ∧ epoch ≤ budget ∧ ∀ t, 0 < t → t ≤ budget → score t ≤ score epoch := by
  obtain ⟨hm, hmax, _⟩ := List.argmax_eq_some_iff.mp h
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hm
  have hi' : i < budget := List.mem_range.mp hi
  refine ⟨by omega, by omega, ?_⟩
  intro t ht hb
  exact hmax t (List.mem_map.mpr ⟨t - 1, List.mem_range.mpr (by omega), by omega⟩)

def corpusPosition (epochLength epoch offset : ℕ) : ℕ := epoch * epochLength + offset

theorem fixedOrderSpacing (epochLength epoch offset : ℕ) :
    corpusPosition epochLength (epoch + 1) offset - corpusPosition epochLength epoch offset =
      epochLength := by
  simp only [corpusPosition, Nat.add_mul, Nat.one_mul]
  omega

def shuffledExposureCount (documents epochs : ℕ) : ℕ := documents * epochs

/-- Equation (9), estimated at one fixed model checkpoint. -/
def rollbackGap (unseenMean pastLoss : ℝ) : ℝ := unseenMean - pastLoss

def rollbackFromUnseen {samples : ℕ} (unseenLoss : Fin samples → ℝ) (pastLoss : ℝ) : ℝ :=
  rollbackGap (HRMerge.mean unseenLoss) pastLoss

def lowQualityFraction (highQuality lowQuality : ℕ) : ℝ :=
  (lowQuality : ℝ) / ((highQuality : ℝ) + lowQuality)

def cumulativeHighQuality (perEpoch epochs : ℕ) : ℕ := perEpoch * epochs

def equivalentHighQualityEpochs (cumulative perEpoch : ℝ) : ℝ := cumulative / perEpoch

def reportedEpochLengths : List ℕ :=
  [800000000, 850000000, 950000000, 1600000000, 3200000000]

end
end MemorizationWindow
