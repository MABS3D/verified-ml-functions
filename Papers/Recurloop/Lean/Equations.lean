import Papers.Shared.Lean.Basic

namespace Recurloop
open Recurrent
noncomputable section

/-! The shared network operators are parameters. Token and loop axes are independent.
A pass receives the shifted output from the previous pass. -/
variable {d n v : ℕ}

def shift (z : ℕ → Vec d) : ℕ → Vec d
  | 0 => 0
  | t+1 => z t

def energy (e : Vec d) := Real.sqrt (dot e e / d)
def unitRms (e : Vec d) (eps : ℝ) := rms (fun _ => 1) eps e
def gate (G : Mat d d) (e : Vec d) (eps : ℝ) : Vec d :=
  fun i => sigmoid (mv G (unitRms e eps) i)
def feedback (G U : Mat d d) (e z : Vec d) (eps : ℝ) : Vec d :=
  fun i => energy e * unitRms (fun j => mv U z j * gate G e eps j) eps i
def augmented (e a : Vec d) (α : ℝ) : Vec d × Vec d := (e, e + α • a)
def separate (e a : Vec d) (α : ℝ) : Vec d × Vec d := (e, α • a)
def splitInput (e a : Vec d) (α : ℝ) : Vec d × Vec d :=
  let m := e + (α/2) • a
  (m,m)
theorem anchor (e a : Vec d) (α : ℝ) : (augmented e a α).1 = e := rfl
theorem mean_stream (e a : Vec d) (α : ℝ) (i : Fin d) :
    ((augmented e a α).1 i + (augmented e a α).2 i)/2 = (splitInput e a α).1 i := by
  simp [augmented, splitInput, smul_eq_mul]
  ring

def inject (decay h jx : Vec d) : Vec d := fun i => decay i * h i + jx i
def sequencePass {A B C S : Type} (fuse : A → B → C) (pre : (ℕ → C) → S)
    (core : S → S → S) (readout : S → ℕ → B) (x : ℕ → A) (z : ℕ → B)
    (start : S) (T : ℕ) :=
  let input := pre (fun t => fuse (x t) (z t))
  readout ((fun h => core h input)^[T] start)

def pass (F : (ℕ → Vec d) → ℕ → Vec d) (noise : ℕ → ℕ → Vec d) : ℕ → ℕ → Vec d
  | 0 => F (fun _ => 0)
  | k+1 => F (shift (fun t => pass F noise k t + noise k t))

def predict (out : Mat v d) (h : Vec d) := softmax (mv out h)
def ce (p : Vec v) (y : Fin v) := -Real.log (p y)
def supervised (K : ℕ) (loss : ℕ → ℝ) :=
  (∑ j ∈ Finset.range (K-1), loss (j+2)) / ((K-1 : ℕ) : ℝ)
theorem two_pass (l : ℕ → ℝ) : supervised 2 l = l 2 := by simp [supervised]
def periodic (step : ℕ) := if step % 8 = 7 then 3 else 2
def drawDepth (sample : ℕ) := max 1 sample
def tailDepth (t b : ℕ) := min t b
def frozenDepth (t b : ℕ) := t - tailDepth t b
theorem split_depth (t b : ℕ) : frozenDepth t b + tailDepth t b = t := by
  exact Nat.sub_add_cancel (min_le_left t b)

def truncated {S : Type} (F stop : S → S) (h : S) (t b : ℕ) :=
  F^[tailDepth t b] (stop (F^[frozenDepth t b] h))
def cacheInput (parallel : Bool) (prev : ℕ → Vec d) (last k : ℕ) :=
  if parallel then shift prev k else prev last

def q (d s : ℕ) := 24*d^2+4*s*d
def work (l u v : ℕ) := l*(2+v+u)+2*l*(2+u)
def standard (l d s vocab : ℕ) := 9*l*q d s+6*d*vocab
def looped (w d s vocab : ℕ) := q d s*w+12*d^2+6*d*vocab
def recurCost (w : Fin n → ℕ) (d s vocab : ℕ) :=
  (∑ p, (q d s+56*d)*w p+24*d^2)+(n-1)*6*d*vocab+6*d^2+(n-1)*6*d^2
def cumulative (N s : ℕ) (batch cost : ℕ → Fin n → ℕ) :=
  ∑ i ∈ Finset.range N, ∑ j, batch i j*s*cost i j
def firstMatch (cost : ℕ → ℕ) (target atStep : ℕ) : Prop :=
  target ≤ cost atStep ∧ ∀ j < atStep, cost j < target
def effective (physical core t : ℕ) := physical + (t-1)*core
def rSquared (y pred : Fin n → Vec d) : ℝ :=
  let mu := fun j => (∑ i, y i j) / n
  1 - (∑ i, ∑ j, (y i j - pred i j)^2) / (∑ i, ∑ j, (y i j - mu j)^2)
def dvr (x : Fin n → Vec d) : ℝ :=
  (∑ i, ∑ j, (x i j - (∑ t, x t j)/n)^2) / ∑ i, dot (x i) (x i)
def adjusted (a b : ℝ) := 100*(a-b)/(1-b)
def bitsPerByte (nll bytes : ℝ) := nll / (bytes * Real.log 2)
def mfu (flops seconds peak : ℝ) := flops/(seconds*peak)
def timeRatio (compute baselineMFU actualMFU : ℝ) := compute*baselineMFU/actualMFU

def mixThroughput (r₂ r₃ : ℝ) := 8/(7/r₂+1/r₃)
def peakMemory (m₂ m₃ : ℝ) := max m₂ m₃
def workBatch [NeZero n] (ts : Fin n → ℕ) (l b : ℕ) :=
  work l (Finset.univ.sup (fun i => tailDepth (ts i) b))
    (Finset.univ.sup (fun i => frozenDepth (ts i) b))
def oneOrMany (K : ℕ) (l : ℕ → ℝ) := if K = 1 then l 1 else supervised K l
def cachedForward {C : Type} (step : Vec d → Vec d → C → Vec d × C)
    (e : Vec d) (prev : ℕ → Vec d) (cache : ℕ → C) (parallel : Bool) (last k : ℕ) :=
  step e (cacheInput parallel prev last k) (cache k)
def greedy (p : Vec v) (x : Fin v) := ∀ j, p j ≤ p x
def finish (x eos j budget : ℕ) := x = eos ∨ j = budget
def regression (feature : Fin n → Vec v) (weight : Mat d v) (b : Vec d) :=
  fun i => mv weight (feature i) + b
def leastSquares (feature : Fin n → Vec v) (y : Fin n → Vec d) (weight : Mat d v) (b : Vec d) :=
  ∑ i, ∑ j, (y i j - regression feature weight b i j)^2
def embed (E : Mat v d) (x : Fin v) := E x
def probe (w : Mat d d) (z : Vec d) (eps : ℝ) := mv w (unitRms z eps)

end
end Recurloop
