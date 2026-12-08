import Papers.SelfDistilledRLVR.Lean.RLSDObjective
import Papers.GRAM.Lean.Training
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul

/-! Equations (1)–(11) and Appendix C.1 of arXiv:2610.18256v1. -/

open scoped BigOperators Topology

namespace Recurrent.LEAD

noncomputable section

abbrev groupAdvantage := @RLSD.advantage
abbrev grpoObjective := @RLSD.proximalObjective

/-- Equation (3), with the teacher probabilities supplied at a fixed snapshot. -/
def opsd {v} (student frozenTeacher : Vec v) : ℝ := RLSD.KL student frozenTeacher

def increment {E : Type*} (privileged : E → ℝ) (before after : E) : ℝ :=
  privileged after - privileged before

def rolloutScore {I J E : Type*} [AddCommMonoid E]
    (score : I → J → E) (i : I) (valid : Finset J) : E :=
  ∑ j ∈ valid, score i j

def direction {I E : Type*} [Fintype I] [AddCommMonoid E] [SMul ℝ E]
    (adv : I → ℝ) (score : I → E) : E := ∑ i, adv i • score i

/-- Proposition 1's coefficient is the directional derivative of the
privileged log probability along the one-step policy-gradient update. -/
theorem first_order {I E : Type*} [Fintype I] [DecidableEq I]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (adv : I → ℝ) (v : I → E) (i : I) (θ : E) (privileged : E → ℝ)
    (D : E →L[ℝ] ℝ) (hD : HasFDerivAt privileged D θ) :
    HasDerivAt (fun η : ℝ => increment privileged θ (θ + η • direction adv v))
      (adv i * D (v i) + ∑ j ∈ Finset.univ.erase i, adv j * D (v j)) 0 := by
  have hpath : HasDerivAt (fun η : ℝ => θ + η • direction adv v) (direction adv v) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (direction adv v)).const_add θ
  have hD' : HasFDerivAt privileged D (θ + (0 : ℝ) • direction adv v) := by simpa using hD
  have h := (hD'.comp_hasDerivAt 0 hpath).sub_const (privileged θ)
  have hsplit : D (direction adv v) =
      adv i * D (v i) + ∑ j ∈ Finset.univ.erase i, adv j * D (v j) := by
    simp only [direction, map_sum, map_smul, smul_eq_mul]
    rw [add_comm, Finset.sum_erase_add _ _ (Finset.mem_univ i)]
  rw [hsplit] at h
  exact h

theorem first_order_remainder {I E : Type*} [Fintype I] [DecidableEq I]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (adv : I → ℝ) (v : I → E) (i : I) (θ : E) (privileged : E → ℝ)
    (D : E →L[ℝ] ℝ) (hD : HasFDerivAt privileged D θ) :
    Asymptotics.IsLittleO (𝓝 (0 : ℝ))
      (fun η : ℝ => increment privileged θ (θ + η • direction adv v) -
        η * (adv i * D (v i) + ∑ j ∈ Finset.univ.erase i, adv j * D (v j)))
      (fun η : ℝ => η) := by
  simpa only [increment, zero_smul, add_zero, sub_self, sub_zero, smul_eq_mul] using
    (first_order adv v i θ privileged D hD).isLittleO

/-- Equation (6) returns virtual parameters while passing through live state. -/
def virtualUpdate {P S G : Type*}
    (step : P → S → G → P × S) (params : P) (state : S) (gradient : G) : P × (P × S) :=
  ((step params state gradient).1, (params, state))

@[simp] theorem virtual_keeps_state {P S G : Type*} (step : P → S → G → P × S)
    (params : P) (state : S) (grad : G) :
    (virtualUpdate step params state grad).2 = (params, state) := rfl

def virtualAdamW {I : Type*} (rate decay β₁ β₂ eps : ℝ) (params grad : I → ℝ)
    (state : Gram.AdamWMoments I) : (I → ℝ) × ((I → ℝ) × Gram.AdamWMoments I) :=
  virtualUpdate (fun p s g => Gram.adamW rate decay β₁ β₂ eps p g s) params state grad

def opposite (side : Bool) : Bool := !side

theorem opposite_ne (side : Bool) : opposite side ≠ side := by cases side <;> decide

/-- Equation (7) uses the teacher trained on the opposite half. -/
def crossGap {I T : Type*} (side : I → Bool) (teacherScore : Bool → I → T → ℝ)
    (studentScore : I → T → ℝ) (i : I) (t : T) : ℝ :=
  teacherScore (opposite (side i)) i t - studentScore i t

def batchMean {I : Type*} (scored : Finset I) (signal : I → ℝ) : ℝ :=
  (∑ i ∈ scored, signal i) / scored.card

def batchSD {I : Type*} (scored : Finset I) (signal : I → ℝ) : ℝ :=
  Real.sqrt (batchMean scored (fun i => (signal i - batchMean scored signal) ^ 2))

def normalize (signal mean sd c : ℝ) : ℝ :=
  max (-c) (min c ((signal - mean) / (sd + 0.000001)))

theorem normalize_abs_le (signal mean sd c : ℝ) (hc : 0 ≤ c) :
    |normalize signal mean sd c| ≤ c := by
  apply abs_le.mpr
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

theorem centering_can_change_sign : normalize 1 2 1 3 < 0 := by
  norm_num [normalize, max_def, min_def]

def weight (adv evidence c amplify suppress : ℝ) : ℝ :=
  if 0 < evidence ∧ 0 < adv then 1 + amplify * (|evidence| / c)
  else if evidence * adv < 0 then 1 - suppress * (|evidence| / c)
  else 1

def modulate (adv evidence c amplify suppress : ℝ) : ℝ :=
  weight adv evidence c amplify suppress * adv

theorem weight_bounds (adv evidence c amplify suppress : ℝ)
    (hc : 0 < c) (he : |evidence| ≤ c) (ha : 0 ≤ amplify) (hb : 0 ≤ suppress) :
    1 - suppress ≤ weight adv evidence c amplify suppress ∧
      weight adv evidence c amplify suppress ≤ 1 + amplify := by
  have hlo : 0 ≤ |evidence| / c := div_nonneg (abs_nonneg _) hc.le
  have hup : |evidence| / c ≤ 1 := (div_le_one hc).2 he
  unfold weight
  split
  · constructor <;> nlinarith
  · split <;> constructor <;> nlinarith

theorem sign_preserved (adv evidence c amplify suppress : ℝ)
    (hc : 0 < c) (he : |evidence| ≤ c) (ha : 0 ≤ amplify) (hb : 0 ≤ suppress) (hs : suppress < 1) :
    RLSD.rewardSign (modulate adv evidence c amplify suppress) = RLSD.rewardSign adv := by
  have hp : 0 < weight adv evidence c amplify suppress :=
    lt_of_lt_of_le (sub_pos.mpr hs) (weight_bounds adv evidence c amplify suppress hc he ha hb).1
  rcases lt_trichotomy adv 0 with hn | hz | hpos
  · have h := mul_neg_of_pos_of_neg hp hn
    simp [RLSD.rewardSign, modulate, hn, h]
  · simp [RLSD.rewardSign, modulate, hz]
  · have h := mul_pos hp hpos
    simp [RLSD.rewardSign, modulate, hpos, not_lt_of_ge hpos.le, h, not_lt_of_ge h.le]

/-- At the admitted boundary suppress = 1, an opposing token can be suppressed to zero. -/
theorem boundary_can_zero_credit : modulate 1 (-3) 3 (1 / 10) 1 = 0 := by
  norm_num [modulate, weight]

def suppressionAt (initial progress : ℝ) : ℝ :=
  initial * max 0 (1 - progress / 0.7)

end
end Recurrent.LEAD
