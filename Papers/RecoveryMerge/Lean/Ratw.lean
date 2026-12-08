import Papers.HRMerge.Lean.Diagnostics

/-! RaTW scores, experimental statistics and the ReForge++ trial protocol. -/

namespace RecoveryMerge
open scoped BigOperators
noncomputable section

def recoveryCount {n : ℕ} (expert reference : Fin n → Bool) : ℕ :=
  HRMerge.winsOnly reference expert

def reverseCount {n : ℕ} (expert reference : Fin n → Bool) : ℕ :=
  HRMerge.lossesOnly reference expert

def flooredRate (samples : ℕ) (count : ℝ) : ℝ := max count 1 / samples

/-- Equation (1), with the binary count floored before dividing. -/
def recoveryScore {n : ℕ} (expert reference : Fin n → Bool) : ℝ :=
  flooredRate n (recoveryCount expert reference)

def continuousRecoveryCount {n : ℕ} (expert reference : Fin n → ℝ) : ℝ :=
  ∑ i, max 0 (expert i - reference i)

def continuousRecoveryScore {n : ℕ} (expert reference : Fin n → ℝ) : ℝ :=
  flooredRate n (continuousRecoveryCount expert reference)

theorem continuousCount_binary {n : ℕ} (expert reference : Fin n → Bool) :
    continuousRecoveryCount (fun i => HRMerge.correctnessIndicator (expert i))
      (fun i => HRMerge.correctnessIndicator (reference i)) = recoveryCount expert reference := by
  have hsum : (recoveryCount expert reference : ℝ) =
      ∑ i, HRMerge.correctnessIndicator (expert i && !reference i) := by
    simp [recoveryCount, HRMerge.winsOnly, HRMerge.correctnessIndicator]
  rw [continuousRecoveryCount, hsum]
  exact Finset.sum_congr rfl fun i _ => by
    cases hb : expert i <;> cases hc : reference i <;>
      norm_num [HRMerge.correctnessIndicator, hb, hc]

theorem continuousScore_binary {n : ℕ} (expert reference : Fin n → Bool) :
    continuousRecoveryScore (fun i => HRMerge.correctnessIndicator (expert i))
      (fun i => HRMerge.correctnessIndicator (reference i)) = recoveryScore expert reference := by
  unfold continuousRecoveryScore recoveryScore
  rw [continuousCount_binary]

theorem flooredRate_pos {samples : ℕ} (hn : 0 < samples) (count : ℝ) :
    0 < flooredRate samples count := by
  exact div_pos (zero_lt_one.trans_le (le_max_right _ _)) (by exact_mod_cast hn)

theorem flooredRate_of_le_one (samples : ℕ) {count : ℝ} (h : count ≤ 1) :
    flooredRate samples count = 1 / samples := by simp [flooredRate, max_eq_right h]

/-- Equation (2). The weights have arithmetic mean one on positive scores. -/
def meanNormalized {T : ℕ} (x : Fin T → ℝ) (t : Fin T) : ℝ := x t / HRMerge.mean x

def recoveryWeights {T : ℕ} (scores : Fin T → ℝ) (γ : ℝ) (t : Fin T) : ℝ :=
  meanNormalized (fun i => scores i ^ γ) t

theorem meanNormalized_sum {T : ℕ} [Nonempty (Fin T)] (x : Fin T → ℝ) (hx : ∀ t, 0 < x t) :
    ∑ t, meanNormalized x t = T := by
  have hsum : 0 < ∑ t, x t := Finset.sum_pos (fun i _ => hx i) Finset.univ_nonempty
  have hn : (T : ℝ) ≠ 0 := by
    have hpos : 0 < T := by simpa using (Fintype.card_pos (α := Fin T))
    exact_mod_cast hpos.ne'
  change (∑ t, x t / ((∑ i, x i) / (T : ℝ))) = (T : ℝ)
  rw [← Finset.sum_div]
  field_simp [hsum.ne']

theorem recoveryWeights_sum {T : ℕ} [Nonempty (Fin T)] (scores : Fin T → ℝ) (γ : ℝ)
    (hs : ∀ i, 0 < scores i) : ∑ t, recoveryWeights scores γ t = T :=
  meanNormalized_sum _ (fun t => Real.rpow_pos_of_pos (hs t) γ)

theorem recoveryWeights_zero {T : ℕ} (scores : Fin T → ℝ) (t : Fin T) :
    recoveryWeights scores 0 t = 1 := by
  have hT : (T : ℝ) ≠ 0 := by exact_mod_cast (Nat.zero_lt_of_lt t.isLt).ne'
  simp [recoveryWeights, meanNormalized, ArithmeticResidualBlocks.sampleMean, hT]

theorem recoveryWeightRatio {T : ℕ} (scores : Fin T → ℝ) (γ : ℝ)
    (hs : ∀ i, 0 < scores i) (a b : Fin T) :
    recoveryWeights scores γ a / recoveryWeights scores γ b = (scores a / scores b) ^ γ := by
  have hT : (0 : ℝ) < T := by exact_mod_cast Nat.zero_lt_of_lt a.isLt
  have hm : 0 < HRMerge.mean (fun i => scores i ^ γ) :=
    div_pos (Finset.sum_pos (fun i _ => Real.rpow_pos_of_pos (hs i) γ) ⟨a, Finset.mem_univ _⟩) hT
  rw [Real.div_rpow (hs a).le (hs b).le]
  simp only [recoveryWeights, meanNormalized]
  field_simp [(Real.rpow_pos_of_pos (hs b) γ).ne', hm.ne']

/-- Appendix C.4 equation (A20). -/
theorem accuracyGap_from_counts {n : ℕ} (expert reference : Fin n → Bool) :
    HRMerge.mean (fun i => HRMerge.correctnessIndicator (expert i)) -
      HRMerge.mean (fun i => HRMerge.correctnessIndicator (reference i)) =
    HRMerge.pairedAccuracyGain n (recoveryCount expert reference) (reverseCount expert reference) := by
  rw [recoveryCount, reverseCount, HRMerge.pairedAccuracyGain_eq]
  simp [ArithmeticResidualBlocks.sampleMean, Finset.sum_sub_distrib, sub_div]

def referenceErrorSignal {n : ℕ} (reference : Fin n → Bool) : ℝ :=
  flooredRate n ((Finset.univ.filter (fun i => !reference i)).card : ℝ)

def accuracyGapSignal {n : ℕ} (expert reference : Fin n → Bool) : ℝ :=
  flooredRate n ((recoveryCount expert reference : ℝ) - reverseCount expert reference)

def probabilityFloor : ℝ := 1 / (10 : ℝ) ^ 12

def klFromLogits {classes : ℕ} (expert reference : Fin classes → ℝ) : ℝ :=
  let p := fun i => max probabilityFloor (Gram.softmax expert i)
  let q := fun i => max probabilityFloor (Gram.softmax reference i)
  ∑ i, p i * Real.log (p i / q i)

def labelFreeSignal {n classes : ℕ} (expert reference : Fin n → Fin classes → ℝ) : ℝ :=
  HRMerge.mean (fun i => klFromLogits (expert i) (reference i))

def metaGPTWeights {T : ℕ} (norms : Fin T → ℝ) : Fin T → ℝ :=
  meanNormalized (fun i => (norms i) ^ 2)

def nanWeights {T : ℕ} (norms : Fin T → ℝ) : Fin T → ℝ :=
  meanNormalized (fun i => (norms i)⁻¹)

def meanOn {I : Type*} (selected : List I) (values : I → ℝ) : ℝ :=
  (selected.map values).sum / selected.length

def tailTaskCount (tasks : ℕ) : ℕ := tasks / 5

def tailTasks {T : ℕ} (retention : Fin T → ℝ) : List (Fin T) :=
  ((List.finRange T).mergeSort (fun a b => decide (retention a ≤ retention b))).take (tailTaskCount T)

def headTasks {T : ℕ} (retention : Fin T → ℝ) : List (Fin T) :=
  (List.finRange T).filter (fun t => t ∉ tailTasks retention)

def taskRetention {T : ℕ} (expert scores : Fin T → ℝ) (t : Fin T) : ℝ := scores t / expert t

def meanAndTail20 {T : ℕ} (expert scores : Fin T → ℝ) : ℝ × ℝ :=
  let retention := taskRetention expert scores
  (HRMerge.mean scores, meanOn (tailTasks retention) retention)

def fixedTailGain {T : ℕ} (expert native candidate : Fin T → ℝ) : ℝ :=
  meanOn (tailTasks (taskRetention expert native))
    (fun t => taskRetention expert candidate t - taskRetention expert native t)

def fixedHeadGain {T : ℕ} (expert native candidate : Fin T → ℝ) : ℝ :=
  meanOn (headTasks (taskRetention expert native))
    (fun t => taskRetention expert candidate t - taskRetention expert native t)

def tailLift {T : ℕ} (tail : List (Fin T)) (q : Fin T → ℝ) : ℝ :=
  ((tail.map q).sum / (∑ t, q t)) / ((tail.length : ℝ) / T)

def tailResponse (tailGain lift : ℝ) : ℝ := tailGain / (lift - 1)

def pairedBootstrapGain {T : ℕ} {n : Fin T → ℕ}
    (indices : ∀ t, Fin (n t) → Fin (n t))
    (expert native candidate : ∀ t, Fin (n t) → ℝ) : ℝ × ℝ :=
  let resample := fun (score : ∀ t, Fin (n t) → ℝ) t => HRMerge.mean (score t ∘ indices t)
  let before := meanAndTail20 (resample expert) (resample native)
  let after := meanAndTail20 (resample expert) (resample candidate)
  (100 * (after.1 - before.1), 100 * (after.2 - before.2))

def percentileInterval (gains : List ℝ) : Option ℝ × Option ℝ :=
  (NCA.empiricalQuantile gains (1 / 40), NCA.empiricalQuantile gains (39 / 40))

section Search

variable {W P State : Type*}

def evaluatedTrials (ask : State → P) (tell : State → P → ℝ → State)
    (build : P → W) (score : W → ℝ) : ℕ → State → List (W × ℝ)
  | 0, _ => []
  | budget + 1, state =>
      let p := ask state
      let candidate := build p
      let value := score candidate
      (candidate, value) :: evaluatedTrials ask tell build score budget (tell state p value)

/-- Algorithm 1 freezes the reference, scores and anchor for all trials in a round. -/
def reforgeRound {T : ℕ} (recover : W → Fin T → ℝ) (γ : P → ℝ)
    (build : W → (Fin T → ℝ) → P → W) (score : W → ℝ)
    (ask : State → P) (tell : State → P → ℝ → State)
    (anchor : W) (budget : ℕ) (initialState : State) : Option W :=
  let β := recover anchor
  let trials := evaluatedTrials ask tell (fun p => build anchor (recoveryWeights β (γ p)) p)
    score budget initialState
  (trials.argmax Prod.snd).map Prod.fst

def refinementRounds (round : W → Option W) : ℕ → W → Option W
  | 0, anchor => some anchor
  | count + 1, anchor => (round anchor).bind (refinementRounds round count)

end Search

def clipGammaGrid : List ℝ := [0, 1/4, 1/2, 1, 2, 3]
def vlmGammaGrid : List ℝ := [0, 1/4, 1/2, 3/4, 1, 3/2, 2, 3]
def vlmScaleGrid : List ℝ := [1/10, 3/10, 1/2, 7/10, 1, 3/2]

/-- Supply the native configurations in canonical order, after the exponent tie-break. -/
def selectClipConfiguration {Config : Type*} (nativeGrid : List Config)
    (score : ℝ × Config → ℝ) : Option (ℝ × Config) :=
  (clipGammaGrid.product nativeGrid).argmax score

def clipCandidateCounts (native : ℕ) : ℕ × ℕ := (native * clipGammaGrid.length, native * 5)

theorem vlmCandidateCounts :
    (vlmScaleGrid.product vlmGammaGrid).length = 48 ∧ vlmScaleGrid.length * 7 = 42 := by decide

def taskArithmeticScales : List ℝ :=
  [1/100, 1/50, 3/100, 1/20, 7/100, 1/10, 3/20, 1/5, 3/10, 2/5, 1/2, 7/10, 1]

def shrinkageGrid : List ℝ := [1/2, 3/5, 7/10, 4/5, 9/10, 19/20, 1]

def fisherGrid : List (ℕ × Bool) := [64, 128, 256, 512, 1024].product [true, false]

def tiesSumGrid : List (ℕ × ℝ) :=
  [10, 20, 30].product taskArithmeticScales ++ [5].product [1/10, 3/20, 1/5, 3/10]

def tiesMeanGrid : List (ℕ × ℝ) :=
  [10, 20, 30].product [1/2, 7/10, 1, 13/10, 8/5, 2, 5/2, 3] ++
    [5].product [1/2, 7/10, 1, 13/10]

def tsvScales : List ℝ :=
  [1/10, 1/5, 3/10, 1/2, 7/10, 4/5, 9/10, 1, 11/10, 6/5, 7/5, 8/5, 2, 5/2, 3]

def isoGrid : List (ℝ × ℝ) :=
  ((List.range 9).map (fun i => ((i : ℝ) + 1) / 10)).product [1/2, 1, 3/2, 2, 5/2, 3] ++
    [19/20].product [1/2, 1, 3/2]

def regMeanGrid : List (ℕ × ℝ) := [128, 256, 512, 1024].product shrinkageGrid
def regMeanPlusGrid : List (ℕ × ℝ) := [256, 512].product shrinkageGrid ++ [128, 1024].product [9/10, 19/20]
def lotScales : List ℝ := [1/2, 7/10, 9/10, 1, 11/10, 6/5, 13/10, 3/2, 17/10, 2]
def wudiSteps : List ℕ := (List.range 8).map (fun i => 100 * 2 ^ i)

def aceGrid : List (ℝ × ℝ × ℝ) :=
  ((List.range 6).map (fun i => ((10 : ℝ) ^ (7 - i))⁻¹)).product
    (((List.range 6).map (fun i => ((i : ℝ) + 1) / 10)).product [1/2, 3/4, 1, 5/4, 3/2, 2])

set_option maxRecDepth 4096 in
theorem nativeGridCounts :
    [taskArithmeticScales.length, fisherGrid.length, tiesSumGrid.length + tiesMeanGrid.length,
      tsvScales.length, isoGrid.length, regMeanGrid.length, regMeanPlusGrid.length,
      lotScales.length, wudiSteps.length, aceGrid.length] = [13, 10, 71, 15, 57, 28, 18, 10, 8, 216] := by decide

def clipRoundTrials (rounds : ℕ) : ℕ := rounds * 200
def vlmRoundTrials (rounds : ℕ) : ℕ := rounds * 50
def encoderSegment (layers layer : ℕ) : ℕ := layer / (layers / 3)
def clipRefinementScales : Set ℝ := Set.Icc 0 2
def clipRefinementRidges : Set ℝ := Set.Icc (1 / 10000) 100
def vlmRefinementScales : Set ℝ := Set.Icc 1 (13 / 10)
def vlmRefinementRidges : Set ℝ := Set.Icc (1 / 1000) 100
def clipRefinementGamma (large : Bool) : Set ℝ := Set.Icc 0 (if large then 2 else 3)

def halfSelectionGap (bestOnOther crossSelected : ℝ) : ℝ := bestOnOther - crossSelected

end
end RecoveryMerge
