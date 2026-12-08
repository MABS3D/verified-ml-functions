import Papers.ARB.Lean.Arithmetic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! The terminal guard, Equation (3), the masked output head and the paper's objectives. -/

open scoped BigOperators

namespace ArithmeticResidualBlocks

inductive Token
  | digit (d : Fin 10)
  | op (op : Operation)
  | equals | gap | other
  deriving DecidableEq, BEq, Repr

def trimGaps (ts : List Token) : List Token := ts.dropWhile (· == .gap)

def scanDigits : List Token → List ℕ × List Token
  | .digit d :: rest =>
    let (digits, suffix) := scanDigits rest
    (d.val :: digits, suffix)
  | rest => ([], rest)

/-- Reject a preceding arithmetic token so a tail of a compound expression
cannot be treated as a supported one-step expression. -/
def startsHere (ts : List Token) : Bool :=
  match trimGaps ts with
  | [] | .other :: _ => true
  | _ => false

def parseReversed (width : ℕ) : List Token → Option Equation
  | .equals :: rest => do
    let (b, h) := scanDigits (trimGaps rest)
    if b.isEmpty || b.length > width then none else
      match trimGaps h with
      | .op op :: tail =>
        let (a, prior) := scanDigits (trimGaps tail)
        if a.isEmpty || a.length > width || !startsHere prior then none
        else some ⟨decimalValue a, op, decimalValue b⟩
      | _ => none
  | _ => none

def extract (prompt : List Token) : Option Equation := parseReversed 7 prompt.reverse
def answer (prompt : List Token) : Option ℕ := (extract prompt).bind guardedCore

theorem answer_exact (prompt : List Token) (e : Equation)
    (hx : extract prompt = some e) (hv : e.validDomain) :
    answer prompt = some e.value := by
  simp [answer, hx, guardedCore_exact, hv]

theorem answer_invalid (prompt : List Token) (e : Equation)
    (hx : extract prompt = some e) (hv : ¬ e.validDomain) :
    answer prompt = none := by
  simp [answer, hx, guardedCore_exact, hv]

example : answer [.digit 8, .digit 4, .op .div, .digit 7, .equals] = some 12 :=
  answer_exact _ ⟨84, .div, 7⟩ (by decide) (by decide)

example : answer [.digit 1, .op .add, .digit 2, .op .add, .digit 3, .equals] = none := by decide

def answerPosition (equalsPosition digits t : ℕ) : Option ℕ :=
  if equalsPosition ≤ t ∧ t < equalsPosition + digits then some (t - equalsPosition) else none

theorem answerPosition_before (equalsPosition digits t : ℕ) (h : t < equalsPosition) :
    answerPosition equalsPosition digits t = none := by
  simp [answerPosition, not_le_of_gt h]

noncomputable def sigmoid (g : ℝ) : ℝ := (1 + Real.exp (-g))⁻¹

/-- Equation (3) at a single site. The same guard controls every injection. -/
noncomputable def inject {D R : Type*} (features : R → ℕ → D → ℝ)
    (gate : ℝ) (route : Option (R × ℕ)) (h : D → ℝ) : D → ℝ :=
  match route with
  | none => h
  | some (r, j) => fun d => h d + sigmoid gate * features r j d

@[simp] theorem inject_inactive {D R : Type*} (f : R → ℕ → D → ℝ) (g : ℝ) (h : D → ℝ) :
    inject f g none h = h := rfl

noncomputable def lora {H Rank V : Type*} [Fintype H] [Fintype Rank]
    (a : Rank → H → ℝ) (b : V → Rank → ℝ) (h : H → ℝ) (v : V) : ℝ :=
  ∑ r, b v r * ∑ d, a r d * h d

noncomputable def gatedHead {H Rank V R : Type*} [Fintype H] [Fintype Rank]
    (base : (H → ℝ) → V → ℝ) (a : Rank → H → ℝ) (b : V → Rank → ℝ)
    (scale : ℝ) (route : Option (R × ℕ)) (h : H → ℝ) : V → ℝ :=
  match route with
  | none => base h
  | some _ => fun v => base h v + scale * lora a b h v

@[simp] theorem gatedHead_inactive {H Rank V R : Type*} [Fintype H] [Fintype Rank]
    (base : (H → ℝ) → V → ℝ) (a : Rank → H → ℝ) (b : V → Rank → ℝ)
    (scale : ℝ) (h : H → ℝ) :
    gatedHead base a b scale (none : Option (R × ℕ)) h = base h := rfl

def headParameterCount (rank hidden vocab : ℕ) : ℕ := rank * (hidden + vocab)

example : headParameterCount 32 1024 49088 = 1603584 := by decide
example : headParameterCount 1 1024 49088 + 255490 = 305602 := by decide

noncomputable def tokenNll {V : Type*} [Fintype V] (logits : V → ℝ) (target : V) : ℝ :=
  Real.log (∑ i, Real.exp (logits i)) - logits target

/-- Scoring all next tokens or only the answer digits is a choice of scored positions. -/
noncomputable def meanNll {I V : Type*} [Fintype V] (scored : Finset I)
    (logits : I → V → ℝ) (target : I → V) : ℝ :=
  (∑ i ∈ scored, tokenNll (logits i) (target i)) / scored.card

noncomputable def perplexity (nll : ℝ) : ℝ := Real.exp nll

noncomputable def mixedTargetLoss (facts arithmetic : ℝ) : ℝ := 0.75 * facts + 0.25 * arithmetic

noncomputable def exactMatchRate (correct total : ℕ) : ℝ := (correct : ℝ) / total

noncomputable def sampleMean {n : ℕ} (runs : Fin n → ℝ) : ℝ := (∑ i, runs i) / n

noncomputable def pairedSampleSD {n : ℕ} (baseline arb : Fin n → ℝ) : ℝ :=
  let delta := arb - baseline
  Real.sqrt ((∑ i, (delta i - sampleMean delta) ^ 2) / ((n - 1 : ℕ) : ℝ))

end ArithmeticResidualBlocks
