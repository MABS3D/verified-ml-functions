import Papers.Shared.Lean.Basic

namespace TensorizedEngram
open Recurrent
noncomputable section

variable {v n r d h : ℕ}

def mode (a : Mat h v) (fiber : Vec v) := mv a fiber
def cp (factors : Fin n → Mat v r) (ids : Fin n → Fin v) :=
  ∑ j, ∏ i, factors i (ids i) j
def denseSize (dims : Fin n → ℕ) := ∏ i, dims i
def cpSize (dims : Fin n → ℕ) (rank : ℕ) := (∑ i, dims i) * rank
def concatHeads (e : Fin n → Fin h → Vec r) (p : Fin n × Fin h) := e p.1 p.2
def engramGate (hn kn : Vec d) := sigmoid (dot hn kn / Real.sqrt d)
def absorb (a : Mat v r) (c : Vec v) : Vec r := fun j => ∑ i, c i * a i j
def suffix (a : Fin n → Mat v r) (w : Mat n r) (ids : Fin n → Fin v) (drop : ℕ) :
    Vec r := fun j => ∏ i, if i.val < drop then w i j else a i (ids i) j
def embedding (b gain : Vec r) (logScale ε : ℝ) :=
  Real.exp logScale • rms gain ε b
def fused (f : Mat d r) (w : Mat h d) : Mat h r :=
  fun i j => ∑ k, w i k * f k j
def key (m : Fin n → Mat d r) (e : Mat n r) : Vec d :=
  fun j => ∑ i, mv (m i) (e i) j
def extraction (w q : Vec r) : Vec r := fun j => w j * q j
def spanning (a : Mat v r) := ∀ w : Vec r, ∃ c : Vec v, absorb a c = w

theorem suffix_span (a : Mat v r) (ha : spanning a) (w : Vec r) :
    ∃ c : Vec v, ∀ q : Vec r, ∀ j, extraction w q j =
      ∑ i, c i * extraction (a i) q j := by
  obtain ⟨c, hc⟩ := ha w
  refine ⟨c, ?_⟩
  intro q j
  rw [← hc]
  simp [extraction, absorb, Finset.sum_mul, mul_assoc]

theorem fuse_correct (f : Mat d r) (w : Mat h d) (x : Vec r) :
    mv (fused f w) x = mv w (mv f x) := by
  funext j
  simp only [mv, dot, fused, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]

def signedGate (hn kn : Vec d) (ε : ℝ) :=
  let a := dot hn kn / Real.sqrt d
  sigmoid ((if a < 0 then -1 else if 0 < a then 1 else 0) * Real.sqrt (max |a| ε))
def causal (value normed : ℕ → Vec d) (kernel : Mat 3 d) (t dilation : ℕ) : Vec d :=
  fun j => value t j + silu (∑ i : Fin 3, if i.val*dilation ≤ t then
    kernel i j * normed (t-i.val*dilation) j else 0)
def bpb (ce tokens bytes : ℝ) := ce / Real.log 2 * (tokens / bytes)

def leftInverse (a : Mat v r) (l : Mat r v) :=
  ∀ i j, (∑ t, l i t * a t j) = if i = j then 1 else 0

theorem spans_of_inverse (a : Mat v r) (l : Mat r v) (hl : leftInverse a l) :
    spanning a := by
  intro w
  refine ⟨fun t => ∑ i, w i * l i t, ?_⟩
  funext j
  simp only [absorb, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  unfold leftInverse at hl
  simp [← Finset.mul_sum, hl]

theorem absorption_check (a : Mat v r) (c : Vec v) (q : Vec r) (j : Fin r) :
    extraction (absorb a c) q j = ∑ t, c t * extraction (a t) q j := by
  simp [extraction, absorb, Finset.sum_mul, mul_assoc]

end
end TensorizedEngram
