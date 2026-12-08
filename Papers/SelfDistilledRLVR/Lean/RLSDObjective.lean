import Papers.SelfDistilledRLVR.Lean.RLSDTheory
import Mathlib.Analysis.Calculus.Deriv.Basic

/-! Equations (1)–(2), (13)–(17), Appendix A.6 and the scope of sign preservation. -/

open scoped BigOperators

namespace Recurrent.RLSD

noncomputable section

def mean {n} (x : Vec n) : ℝ := (∑ i, x i) / n

def groupSD {n} (reward : Vec n) : ℝ :=
  Real.sqrt (mean (fun i => (reward i - mean reward) ^ 2 : Vec n))

/-- Population standard deviation. Lean's division by zero gives zero on tied groups. -/
def advantage {n} (reward : Vec n) (i : Fin n) : ℝ :=
  (reward i - mean reward) / groupSD reward

def rewardSign (a : ℝ) : ℝ := if a < 0 then -1 else if 0 < a then 1 else 0

def multiplier (a teacher student ε mix : ℝ) : ℝ :=
  (1 - mix) + mix * factor (rewardSign a) (teacher - student) ε

def tokenCredit (a teacher student ε mix : ℝ) : ℝ :=
  a * multiplier a teacher student ε mix

theorem multiplier_bounds (a teacher student ε mix : ℝ)
    (he : 0 ≤ ε) (hl : 0 ≤ mix) :
    1 - mix * ε ≤ multiplier a teacher student ε mix ∧
      multiplier a teacher student ε mix ≤ 1 + mix * ε := by
  have hlo : 1 - ε ≤ factor (rewardSign a) (teacher - student) ε := le_max_left _ _
  have hup : factor (rewardSign a) (teacher - student) ε ≤ 1 + ε :=
    max_le (by linarith) (min_le_left _ _)
  have l := mul_le_mul_of_nonneg_left hlo hl
  have u := mul_le_mul_of_nonneg_left hup hl
  unfold multiplier
  constructor <;> nlinarith

theorem multiplier_pos (a teacher student ε mix : ℝ) (he : 0 ≤ ε) (hh : ε < 1)
    (hl : 0 ≤ mix) (hu : mix ≤ 1) :
    0 < multiplier a teacher student ε mix := by
  have h := mul_le_mul_of_nonneg_right hu he
  have hlow := (multiplier_bounds a teacher student ε mix he hl).1
  linarith

theorem tokenCredit_sign (a teacher student ε mix : ℝ) (he : 0 ≤ ε) (hh : ε < 1)
    (hl : 0 ≤ mix) (hu : mix ≤ 1) :
    rewardSign (tokenCredit a teacher student ε mix) = rewardSign a := by
  have hp := multiplier_pos a teacher student ε mix he hh hl hu
  rcases lt_trichotomy a 0 with hn | hz | hpos
  · have h := mul_neg_of_neg_of_pos hn hp
    simp [rewardSign, tokenCredit, hn, h]
  · simp [rewardSign, tokenCredit, hz]
  · have h := mul_pos hpos hp
    simp [rewardSign, tokenCredit, hpos, not_lt_of_ge hpos.le, h, not_lt_of_ge h.le]

@[simp] theorem tokenCredit_zero_mix (a teacher student ε : ℝ) :
    tokenCredit a teacher student ε 0 = a := by
  simp [tokenCredit, multiplier]

theorem tokenCredit_equal_logps (a lp ε mix : ℝ) (he : 0 ≤ ε) :
    tokenCredit a lp lp ε mix = a := by
  have hu : (1 : ℝ) ≤ 1 + ε := by linarith
  have hl : (1 : ℝ) - ε ≤ 1 := by linarith
  simp [tokenCredit, multiplier, factor, min_eq_right hu, max_eq_right hl]

def mixSchedule (initial : ℝ) (steps t : ℕ) : ℝ :=
  if steps = 0 then 0 else initial * max 0 (1 - (t : ℝ) / steps)

def refreshTeacher (period step : ℕ) : Prop := 0 < period ∧ step % period = 0

def ratio (logNew logOld : ℝ) : ℝ := Real.exp (logNew - logOld)

def proximalTerm (logNew logOld credit low high : ℝ) : ℝ :=
  min (ratio logNew logOld * credit)
    (max (1 - low) (min (1 + high) (ratio logNew logOld)) * credit)

def proximalObjective {g t} (new old credits : Mat g t) (valid : Fin g → Finset (Fin t))
    (low high : ℝ) : ℝ :=
  mean (fun i => (∑ j ∈ valid i, proximalTerm (new i j) (old i j) (credits i j) low high) /
    (valid i).card : Vec g)

/-- Equation (16) with rollout, advantage and detached weights fixed. -/
def printedTerm (weight a ε : ℝ) : ℝ :=
  min (weight * a) (max (1 - ε) (min (1 + ε) weight) * a)

theorem printedTerm_deriv_detached (weight a ε θ : ℝ) :
    deriv (fun _ : ℝ => printedTerm weight a ε) θ = 0 :=
  deriv_const _ _

def scoreUpdate {v d} (weights : Vec v) (scores : Mat v d) : Vec d :=
  fun j => ∑ i, weights i * scores i j

/-- Same two positive credits up to positive scaling at each token. The combined
update changes direction in parameter space. -/
theorem aggregate_direction_counterexample :
    ¬ ∃ c : ℝ, ∀ j : Fin 2,
      scoreUpdate (![1, 6 / 5] : Vec 2) (fun i k => if i = k then 1 else 0) j =
        c * scoreUpdate (![1, 1] : Vec 2) (fun i k => if i = k then 1 else 0) j := by
  rintro ⟨c, hc⟩
  have h₀ := hc 0
  have h₁ := hc 1
  norm_num [scoreUpdate, Fin.sum_univ_two] at h₀ h₁
  linarith

/-- Teacher-induced distribution differences can be killed by the student score map. -/
theorem zero_score_deviation {r v d} (w : Vec r) (p : Mat r v) (i : Fin r) :
    scoreGrad (p i) (0 : Mat v d) = scoreGrad (bary w p) (0 : Mat v d) := by
  funext j
  simp [scoreGrad]

end
end Recurrent.RLSD
