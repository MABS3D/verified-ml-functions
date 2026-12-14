import Papers.Shared.Lean.Basic

namespace WaitCS
open Recurrent
noncomputable section

variable {d n v b : ℕ}

def chain (table : ℕ → ℕ → ℕ) (x : ℕ) (rs : List ℕ) :=
  rs.foldl (fun u r => table r u) x
def recur (f : Mat n d → Mat n d) (x : Mat n d) (k : ℕ) := f^[k] x
def roles (q i : ℕ) := (i = 0, 0 < i ∧ i ≤ q, i = q+1, q+1 < i)
def noise (clean gaussian : Vec d) (σ : ℝ) :=
  clean + (σ * Real.sqrt (dot clean clean) / Real.sqrt d) • gaussian
def displacement (x y : Vec d) (ε : ℝ) :=
  dot (x-y) (x-y) / max (dot x x + dot y y) ε
def cs (q : Fin b → ℕ) (mask : Fin b → Fin n → Bool)
    (out clean : Fin b → Mat n d) (ε : ℝ) :=
  (∑ j, ∑ i : Fin n, if i.val ≠ q j+1 ∧ mask j i = true then
      displacement (out j i) (clean j i) ε else 0) /
    (∑ j, ∑ i : Fin n, if i.val ≠ q j+1 then (1:ℝ) else 0)
def objective (ce a c βA βC : ℝ) := ce + βA*a + βC*c
def expected (table : Mat v d) (p : Vec v) : Vec d := fun j => ∑ i, p i * table i j
def predecessor (block : Vec d → Vec d → Vec d) (norm : Vec d → Vec d)
    (table : Mat v d) (c prev : Vec d) :=
  expected table (softmax (mv table (norm (block c prev))))
def mode (root keep : Bool) (c u : Vec d) := if root then c else if keep then c+u else u
def anchorTarget (t j : ℕ) (orig value : Vec d) :=
  if j = 0 ∨ t < j then orig else value
def anchor (x y : Fin 4 → Mat n d) :=
  (∑ t, (∑ i, dot (x t i-y t i) (x t i-y t i)) / (∑ i, dot (y t i) (y t i))) / 4
def project (f : Mat n d → Mat n d) (x : Mat n d) (i : Fin n) (e : Vec d) :=
  Function.update (f x) i e
def recovery (x clean : Mat n d) (w : Finset (Fin n)) :=
  if w.Nonempty then some ((∑ i ∈ w, displacement (x i) (clean i) 0) / w.card) else none
def center (x : Vec d) : Vec d := fun i => x i - (∑ j, x j)/d
def length (x : Vec d) := Real.sqrt (dot x x)
def drift (δ : Vec d) (s : ℝ) :=
  (length (center δ)/s, Real.sqrt d * |(∑ j, δ j)/d| / s)
def ratio (x correct : Vec d) (nearest : ℝ) := length (x-correct)/nearest
def rho (distance tolerance : ℝ) := distance / tolerance
def mixing (α : ℝ) (x e : Vec d) := (1-α) • x + α • e
def noiseFloor (σ : ℝ) := σ^2 / (2+σ^2)
def survival (p : ℝ) (steps : ℕ) := p^steps
def variance (a : Vec n) :=
  (∑ i, (a i - (∑ j, a j)/n)^2) / ((n:ℝ)-1)

theorem clean_zero (x : Vec d) (ε : ℝ) : displacement x x ε = 0 := by
  simp [displacement, dot]

theorem nonnegative (x y : Vec d) (ε : ℝ) (he : 0 < ε) :
    0 ≤ displacement x y ε := by
  apply div_nonneg
  · exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  · exact le_trans he.le (le_max_right _ _)

theorem prescribed (f : Mat n d → Mat n d) (x : Mat n d) (i : Fin n) (e : Vec d) :
    project f x i e i = e := by simp [project]

theorem extend (table : ℕ → ℕ → ℕ) (x r : ℕ) (rs : List ℕ) :
    chain table x (rs ++ [r]) = table r (chain table x rs) := by
  simp [chain, List.foldl_append]

def shallowCE (logits : Fin 4 → Vec v) (label : Fin v) (depth : ℕ) :=
  (∑ t, if depth ≤ t.val+1 ∧ t.val+1 ≤ depth+2 then
    -Real.log (softmax (logits t) label) else 0) / 3

def sampleAnchor (step : ℕ) (ce a c : ℝ) :=
  objective ce a c 1 (if step < 20000 then 0 else 1)
def relativeError (x ref : Vec d) (ε : ℝ) :=
  length (x-ref)/max (length ref) ε
def waitingDrift (x ref : Mat n d) (ε : ℝ) :=
  (∑ i, relativeError (x i) (ref i) ε)/n
def arc (mean radius θ t : ℝ) (unit tangent : Vec d) : Vec d :=
  fun i => mean + radius * (Real.cos (t*θ) * unit i + Real.sin (t*θ) * tangent i)
def tolerance (waitDist writeDist readerWait readerWrite : ℝ) :=
  (rho waitDist readerWait, rho writeDist readerWrite)

theorem normalized_bound (x y : Vec d) (ε : ℝ) (hp : 0 < ε) :
    displacement x y ε ≤ 2 := by
  have pos : 0 < max (dot x x + dot y y) ε := lt_of_lt_of_le hp (le_max_right _ _)
  apply (div_le_iff₀ pos).mpr
  apply le_trans _ (mul_le_mul_of_nonneg_left (le_max_left _ _) (by norm_num : (0:ℝ) ≤ 2))
  unfold dot
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  simp only [Pi.sub_apply]
  nlinarith [sq_nonneg (x i + y i)]

end
end WaitCS
