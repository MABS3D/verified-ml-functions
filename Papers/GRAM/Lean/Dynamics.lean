import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Tactic

/-! GRAM, arXiv:2605.19376v5, §2.1, §2.3 and Appendix A.1.
The recurrence is deterministic conditional on the supplied innovations. The laws of
those innovations, and therefore of the random trajectories, are defined separately. -/

open scoped BigOperators

namespace Gram

/-- In the paper's hierarchical instance, only the upper stream receives noise. -/
structure Latents (H L : Type*) where
  high : H
  low : L
  deriving DecidableEq

/-- Equation (1) is the encoder field. Equations (6) and (7) are the two core calls. -/
structure Architecture (X E H L Logits : Type*) where
  encode : X → E
  initial : Latents H L
  lowBlock : H → L → E → L
  highBlock : H → L → H
  decode : H → Logits

variable {X E H L Logits Y : Type*}

def refine (lowBlock : H → L → E → L) (h : H) (e : E) : ℕ → L → L
  | 0, l => l
  | k + 1, l => lowBlock h (refine lowBlock h e k l) e

def proposal (a : Architecture X E H L Logits) (k : ℕ) (e : E)
    (z : Latents H L) : H × L :=
  let l := refine a.lowBlock z.high e k z.low
  (a.highBlock z.high l, l)

/-- Equations (5) and (9). The head tags in Alg. 1/2 choose how to obtain the residual. -/
def inject [Add H] (u : H) (ε : H) : H := u + ε

def transition [Add H] (a : Architecture X E H L Logits) (k : ℕ) (e : E)
    (residual : H → H) (z : Latents H L) : Latents H L :=
  let (u, l) := proposal a k e z
  ⟨inject u (residual u), l⟩

@[simp] theorem transition_low [Add H] (a : Architecture X E H L Logits)
    (k : ℕ) (e : E) (residual : H → H) (z : Latents H L) :
    (transition a k e residual z).low = refine a.lowBlock z.high e k z.low := rfl

theorem transition_high_zero [AddZeroClass H] (a : Architecture X E H L Logits)
    (k : ℕ) (e : E) (z : Latents H L) :
    (transition a k e (fun _ => 0) z).high = (proposal a k e z).1 := by
  simp [transition, inject]

/-- Time zero here is just before the first transition. -/
def run {S : Type*} (step : ℕ → S → S) (start : ℕ) : ℕ → S → S
  | 0, s => s
  | depth + 1, s => step (start + depth) (run step start depth s)

theorem run_add {S : Type*} (step : ℕ → S → S) (start m n : ℕ) (s : S) :
    run step start (m + n) s = run step (start + m) n (run step start m s) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change step (start + (m + n)) (run step start (m + n) s) =
      step ((start + m) + n) (run step (start + m) n (run step start m s))
    rw [ih, Nat.add_assoc]

/-- Each supervision segment carries the previous segment's terminal state. -/
def segments {S : Type*} (step : ℕ → S → S) (t : ℕ) (z₀ : S) : ℕ → S
  | 0 => z₀
  | n + 1 => run step (n * t) t (segments step t z₀ n)

/-- Equation (3) and the horizon of Equations (10)–(13). -/
theorem segments_eq_run {S : Type*} (step : ℕ → S → S) (t : ℕ) (z₀ : S) (n : ℕ) :
    segments step t z₀ n = run step 0 (n * t) z₀ := by
  induction n with
  | zero => simp [segments, run]
  | succ n ih =>
    rw [segments, ih, Nat.succ_mul, run_add, Nat.zero_add]

def tiedArchitecture {X H Logits : Type*} [Add H] (encoder : X → H)
    (initial : Latents H H) (core : H → H) (decoder : H → Logits) :
    Architecture X H H H Logits where
  encode := encoder
  initial := initial
  lowBlock := fun h l e => core (l + h + e)
  highBlock := fun h l => core (h + l)
  decode := decoder

def prediction (a : Architecture X E H L Logits) (argmax : Logits → Y)
    (z : Latents H L) : Y := argmax (a.decode z.high)

/-- Algorithm 2: one run per innovation schedule, with ACT disabled. -/
def candidates [Add H] (a : Architecture X E H L Logits)
    (k t nSup : ℕ) (argmax : Logits → Y) (e : E)
    (residual : Fin n → ℕ → H → H) : Fin n → Y :=
  fun i => prediction a argmax
    (segments (fun j => transition a k e (residual i j)) t a.initial nSup)

/-- The unconditional case uses a fixed embedding in exactly the same recurrence. -/
def unconditional [Add H] (a : Architecture X E H L Logits) (empty : E)
    (k t nSup : ℕ) (argmax : Logits → Y) (residual : Fin n → ℕ → H → H) : Fin n → Y :=
  candidates a k t nSup argmax empty residual

def voteCount [DecidableEq Y] (answers : Fin n → Y) (y : Y) : ℕ :=
  (Finset.univ.filter fun i => answers i = y).card

/-- Any maximizing answer is allowed by the paper's unspecified tie rule. -/
def IsMode [DecidableEq Y] (answers : Fin n → Y) (y : Y) : Prop :=
  (∃ i, answers i = y) ∧ ∀ z, voteCount answers z ≤ voteCount answers y

theorem voteCount_pos_iff [DecidableEq Y] (answers : Fin n → Y) (y : Y) :
    0 < voteCount answers y ↔ ∃ i, answers i = y := by
  simp [voteCount, Finset.card_pos, Finset.Nonempty]

theorem mode_exists [DecidableEq Y] (answers : Fin (n + 1) → Y) :
    ∃ y, IsMode answers y := by
  let pool := (Finset.univ : Finset (Fin (n + 1))).image answers
  have hpool : pool.Nonempty := ⟨answers 0, Finset.mem_image_of_mem _ (Finset.mem_univ _)⟩
  obtain ⟨y, hy, hmax⟩ := Finset.exists_max_image pool (voteCount answers) hpool
  refine ⟨y, by simpa [pool] using hy, fun z => ?_⟩
  by_cases hz : z ∈ pool
  · exact hmax z hz
  · have hzero : voteCount answers z = 0 := by
      by_contra hn
      obtain ⟨i, hi⟩ := (voteCount_pos_iff answers z).mp (Nat.pos_of_ne_zero hn)
      exact hz (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, hi⟩)
    rw [hzero]
    exact Nat.zero_le _

noncomputable def majority [DecidableEq Y] (answers : Fin (n + 1) → Y) : Y :=
  (mode_exists answers).choose

theorem majority_spec [DecidableEq Y] (answers : Fin (n + 1) → Y) :
    IsMode answers (majority answers) := (mode_exists answers).choose_spec

theorem identical_paths [Add H] (a : Architecture X E H L Logits)
    (k t nSup : ℕ) (argmax : Logits → Y) (e : E) (r : ℕ → H → H) (i j : Fin n) :
    candidates a k t nSup argmax e (fun _ => r) i =
      candidates a k t nSup argmax e (fun _ => r) j := rfl

/-- Best-of-N selection (Appendix A.4). -/
def IsBestOf (value : Fin n → ℝ) (i : Fin n) : Prop := ∀ j, value j ≤ value i

theorem bestOf_exists (value : Fin (n + 1) → ℝ) : ∃ i, IsBestOf value i := by
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ value
    (show (Finset.univ : Finset (Fin (n + 1))).Nonempty from ⟨0, Finset.mem_univ _⟩)
  exact ⟨i, fun j => hi j (Finset.mem_univ _)⟩

noncomputable def bestOf (answers : Fin (n + 1) → Y) (value : Fin (n + 1) → ℝ) : Y :=
  answers (bestOf_exists value).choose

end Gram
