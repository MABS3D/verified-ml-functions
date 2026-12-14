import Papers.Shared.Lean.Basic

namespace FinalLoopMixtures
open Recurrent
noncomputable section

/-! The last-loop mixture combines probabilities. All loop and branch indices here
are zero-based except for the one-based loss multiplier. -/
variable {b d v : ℕ}

def hidden (F : Vec d → Vec d) (e : Vec d) : ℕ → Vec d
  | 0 => F e
  | n+1 => F (hidden F e n + e)
def residual (att mlp norm : Vec d → Vec d) (x : Vec d) :=
  let u := x + att (norm x)
  u + mlp (norm u)
def weight (l L : ℕ) : ℝ := 2*(l:ℝ)/(L*(L+1:ℝ))
def weighted (loss : Vec d) := ∑ i, weight (i.val+1) d * loss i
def offset (w : Mat d d) (out : Fin b → Mat d d) (u : Vec d) (k : Fin b) :=
  if k.val = 0 then 0 else mv (out k) (fun j => silu (mv w u j))
def gates (w : Mat b d) (g : Vec b) (u : Vec d) := softmax (mv w u + g)
def branch (f norm : Vec d → Vec d) (E : Mat v d) (h δ e : Vec d) :=
  softmax (mv E (norm (f (h+δ+e))))
def mix (π : Vec b) (p : Fin b → Vec v) : Vec v := fun y => ∑ i, π i * p i y
def nll (π loss : Vec b) := -Real.log (∑ i, π i * Real.exp (-loss i))
def responsibility (π loss : Vec b) (i : Fin b) :=
  π i * Real.exp (-loss i) / ∑ j, π j * Real.exp (-loss j)
def differential (π loss dl dη : Vec b) :=
  let r := responsibility π loss
  (∑ i, r i * dl i) + ∑ i, (π i - r i)*dη i
def lossBounds (π loss : Vec b) [NeZero b] : Prop :=
  (Finset.univ.inf' Finset.univ_nonempty loss ≤ nll π loss) ∧
  nll π loss ≤ Finset.univ.inf' Finset.univ_nonempty (fun i => loss i - Real.log (π i))
def uniformGap (k : ℕ) := Real.log k
def gatePartial (π : Vec b) (j k : Fin b) := π j - if j=k then 1 else 0
def pplChange (loss reference : ℝ) := 100*(Real.exp (loss-reference)-1)
def calibrate (p : Vec v) (T : ℝ) := softmax (fun i => Real.log (p i)/T)
def initStd (ρ d : ℝ) := ρ/Real.sqrt (d*0.356)
def residualStd (n L : ℝ) := 0.02/Real.sqrt (2*n*L)
def ramp (step start : ℝ) := min 1 ((step-start+1)/100)
def passes (a L k : ℕ) := a+(L-a)*k
def loopMAC (d f : ℕ) := 2*(4*d^2+3*d*f)
def loopCost (d f n t : ℕ) := n*(loopMAC d f + 2*d*(t+1))
def overhead (d k : ℕ) := 2*k*d^2+2*d*k
def costs (L k C R d : ℕ) :=
  (3*L*(C+R), 3*((L-1+k)*(C+R)+overhead d k), L*C+R,
    (L-1+k)*C+k*R+overhead d k)
def cacheRatio (L k : ℕ) : ℝ := ((L:ℝ)-1+k)/L
def extensionTokens (c : ℝ) := 2000683008+7999586304*c
def gaussian (μ σ ε : Vec d) : Vec d := fun j => μ j + σ j*ε j
def localObjectives (c ck σ normGrad trace k : ℝ) :=
  (c-ck*σ*normGrad, c+σ^2/2*trace, c+σ^2/2*(trace-(1-1/k)*normGrad^2))
def fisherPenalty (σ traceF k : ℝ) := σ^2/(2*k)*traceF
theorem branch_zero (w : Mat d d) (out : Fin b → Mat d d) (u : Vec d) (i : Fin b)
    (hi : i.val = 0) : offset w out u i = 0 := by simp [offset, hi]
theorem mass (π loss : Vec b) (h : (∑ i, π i * Real.exp (-loss i)) ≠ 0) :
    ∑ i, responsibility π loss i = 1 := by
  unfold responsibility
  rw [← Finset.sum_div, div_self h]
theorem normalized (π : Vec b) (p : Fin b → Vec v)
    (hp : ∀ i, ∑ y, p i y = 1) (hw : ∑ i, π i = 1) : ∑ y, mix π p y = 1 := by
  unfold mix
  rw [Finset.sum_comm]
  simp [← Finset.mul_sum, hp, hw]

def averageLoss (loss : Vec b) := (∑ i, loss i)/b
def best [NeZero b] (loss : Vec b) := Finset.univ.inf' Finset.univ_nonempty loss
def oracleMass [NeZero b] (p : Fin b → Vec v) :=
  ∑ y, Finset.univ.sup' Finset.univ_nonempty (fun i => p i y)
def oracleGap [NeZero b] (π loss : Vec b) := nll π loss - best loss
def fisher (w : Vec b) (g : Fin b → Vec d) : Mat d d :=
  fun i j => ∑ a, w a*g a i*g a j
def convention (L k : ℕ) (i : Fin L) :=
  let boosted := if i.val+1=L then (k:ℝ) else 1
  boosted*weight (i.val+1) L / (1+((k:ℝ)-1)*weight L L)
def probPartial (p dlog : ℝ) := p*dlog

end
end FinalLoopMixtures
