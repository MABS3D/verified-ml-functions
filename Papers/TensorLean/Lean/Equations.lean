import Papers.Shared.Lean.Basic

namespace TensorLean
open Recurrent
noncomputable section

/-! Finite specifications of the paper's expressions. Program order, synchronization
edges and PTX instruction summaries are inputs to these specifications. -/
variable {n d : ℕ}
def arrives (earlier quota : ℕ) := earlier / quota
def transfer (bytes phaseBytes : ℕ) := bytes / phaseBytes
def wait (initial flips : ℤ) := -initial + flips
def mma (commits : ℕ) := commits
def waitGroup (commits pending : ℕ) := (commits : ℤ) - pending
def matchPhase (arrival : ℕ) (w : ℤ) : Prop := (arrival : ℤ) = w
def fed (occ : ℤ) (total : ℕ) : Prop := occ < 0 ∨ (0 ≤ occ ∧ occ < total)
def occurrence (start : ℤ) (slot k : ℕ) : ℤ :=
  start + ↑(k/2) + (if slot < k%2 then 1 else 0)
def tile (bx B k gx : ℕ) := bx*B+k*gx*B
def live (j np : ℕ) := j < np ∧ np ≤ j+2
def rankLoop (bound i step : ℕ) := (bound-i+(step-1))/step
def rankKernel (remain : Fin n → ℕ) (pending : ℕ) := 2*(∑ i, remain i)+pending
def rankNode (M loop off : ℕ) := M*loop+off
def hb (po sync : ℕ → ℕ → Prop) := Relation.TransGen (fun u v => po u v ∨ sync u v)
def noCycle (po sync : ℕ → ℕ → Prop) (rank : ℕ → ℕ) : Prop :=
  ∀ u v, po u v ∨ sync u v → rank v < rank u
def raceFree (conflict po sync : ℕ → ℕ → Prop) : Prop :=
  ∀ u v, conflict u v → hb po sync u v ∨ hb po sync v u
def oracle (order write : ℕ → ℕ → Prop) (group : ℕ → ℕ) (g addr p : ℕ) :=
  group p ≠ g ∧ write p addr ∧ ∃ q, group q = g ∧ order p q
def relyGuarantee (ext internal : ℕ → ℕ → Prop) (R G : ℕ → Prop) : Prop :=
  (∀ i, R i → (∀ j, internal j i → G j) → G i) ∧ (∀ i, (∀ j, ext j i → G j) → R i)
theorem decreases {po sync : ℕ → ℕ → Prop} {r : ℕ → ℕ} (h : noCycle po sync r)
    {u v : ℕ} (e : hb po sync u v) : r v < r u := by
  induction e with
  | single h' => exact h _ _ h'
  | tail _ h' ih => exact lt_trans (h _ _ h') ih
theorem compose {ext localEdge : ℕ → ℕ → Prop} {R G : ℕ → Prop}
    (h : relyGuarantee ext localEdge R G) (prior : ∀ i j, ext j i ∨ localEdge j i → j < i)
    (i : ℕ) : G i := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
    exact h.1 i (h.2 i (fun j e => ih j (prior i j (.inl e)))) (fun j e => ih j (prior i j (.inr e)))

def gemm (A : Mat n d) (B : Mat d n) : Mat n n := fun i j => ∑ l, A i l * B l j
def lane (A : Mat n d) (B : Mat d n) (i j : Fin n) (t : ℕ) :=
  ∑ l, if l.val%4 = t then A i l*B l j else 0
def xorReduce (x : ℕ → ℝ) (t mask : ℕ) := x t + x (Nat.xor t mask)
def rotate (x y c s : ℝ) := (x*c-y*s,y*c+x*s)
def fold {S : Type} (mul add : S → S → S) (a b : ℕ → S) (x : S) : ℕ → S
  | 0 => x
  | k+1 => add (mul (a k) (fold mul add a b x k)) (b k)
def closed (a b : ℕ → ℝ) (x : ℝ) (k : ℕ) :=
  x*(∏ j ∈ Finset.range k, a j) +
    ∑ i ∈ Finset.range k, b i*(∏ j ∈ Finset.Ico (i+1) k, a j)
def online (m z : ℝ) (x : Vec d) (mx : ℝ) :=
  let u := max m mx
  (u,z*Real.exp (m-u) + ∑ j, Real.exp (x j-u))
def allclose (x y a r : ℝ) := |x-y| ≤ a+r*|y|
def magnitude (lo hi : ℝ) := max |lo| |hi|
def propagated (a r s : ℝ) := a+r*s
def roundBound (a r u : ℝ) := ((1+u)*a, (1+u)*r+u)
def addSub (ax rx sx ay ry sy u : ℝ) :=
  roundBound (propagated ax rx sx + propagated ay ry sy) 0 u
def mulBound (ax rx sx ay ry sy u : ℝ) :=
  roundBound (ax*sy*(1+ry)+ay*sx*(1+rx)+ax*ay) (rx+ry+rx*ry) u
def ex2Bound (a r s u : ℝ) := roundBound 0 (a+r*s) u
def satisfies (a r atol rtol : ℝ) := a ≤ atol ∧ r ≤ rtol
theorem sub_bound (x y X Y a b : ℝ) (hx : |x-X| ≤ a) (hy : |y-Y| ≤ b) :
    |(x-y)-(X-Y)| ≤ a+b := by
  rw [show (x-y)-(X-Y) = (x-X)-(y-Y) by ring]
  exact le_trans (abs_sub _ _) (add_le_add hx hy)
theorem rounded (x u y a r : ℝ) (h : |x-y| ≤ a) (e : |u-x| ≤ r*|x|) (hr : 0 ≤ r) :
    allclose u y ((1+r)*a) r := by
  have hx : |x| ≤ a+|y| := by
    calc
      _ = |x-y+y| := by rw [sub_add_cancel]
      _ ≤ _ := le_trans (abs_add_le _ _) (add_le_add_left h _)
  unfold allclose
  linarith [abs_sub_le u x y, mul_le_mul_of_nonneg_left hx hr]

def rangeSub (lx hx ly hy : ℝ) := (lx-hy,hx-ly)
def rangeMul (lx hx ly hy : ℝ) :=
  (min (min (lx*ly) (lx*hy)) (min (hx*ly) (hx*hy)),
   max (max (lx*ly) (lx*hy)) (max (hx*ly) (hx*hy)))
def scaledTolerance (a b tol s floor : ℝ) := |a-b| ≤ tol*s+floor
def oracleAt (order : ℕ → ℕ → Prop) (group : ℕ → ℕ) (g p w : ℕ) :=
  group w ≠ g ∧ order w p
def invariant (ptile ctile : ℕ → ℕ) := ∀ j, ptile j = ctile j
def addressBound (x y a r ε : ℝ) := allclose x y a r ∧ a+r*|y| ≤ ε
def lastWrite (memory : ℕ → ℝ) (write : ℕ → ℕ → Option ℝ) : ℕ → ℕ → ℝ
  | 0 => memory
  | k+1 => fun addr => (write k addr).getD (lastWrite memory write k addr)
theorem two_steps (a b : ℕ → ℝ) (x : ℝ) :
    fold (· * ·) (· + ·) a b x 2 = (a 1*a 0)*x+a 1*b 0+b 1 := by
  simp [fold]
  ring

end
end TensorLean
