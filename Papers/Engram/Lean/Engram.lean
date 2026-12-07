import Papers.Shared.Lean.Basic

/-! Cheng et al., arXiv:2601.07372v2. Time is relative to the beginning of one document. -/
namespace Recurrent.Engram
noncomputable section
open scoped BigOperators

structure Compression (v c : ℕ) where
  project : Fin v → Fin c
  onto : Function.Surjective project

/-- Oldest to newest. A distinguished canonical padding ID supplies missing history. -/
def suffix {v c} (P : Compression v c) (pad : ℕ) (x : ℕ → Fin v) (t n : ℕ) : Fin n → ℕ :=
  fun j => if n ≤ t + 1 + j.val then (P.project (x (t + 1 + j.val - n))).val else pad

/-- One finite, prime-sized table for each (order, head). The integer hash in PyTorch
uses the allowed multiplicative-XOR family. Table size and hash need not be shared. -/
structure Head (n a : ℕ) where
  slots : ℕ
  prime : Nat.Prime slots
  hash : (Fin n → ℕ) → Fin slots
  table : Fin slots → Vec a

/-- Eq. 1. -/
def retrieve {n a} (head : Head n a) (g : Fin n → ℕ) : Vec a := head.table (head.hash g)

/-- Multiply by a lag-specific odd coefficient, XOR, then take the prime modulus.
The numerical backend bounds the coefficients so no signed 64-bit product overflows. -/
def xorAddress {n m} (hm : Nat.Prime m) (oddAtLag : ℕ → ℕ) (g : Fin n → ℕ) : Fin m :=
  let mix := (List.finRange n).foldl (fun r j => Nat.xor r (g j * oddAtLag (n - 1 - j.val))) 0
  ⟨mix % m, Nat.mod_lt _ hm.pos⟩

/-- Eq. 2. First coordinate 0 denotes the 2-gram. Lexicographic coordinates flatten
as (order * heads + head) * width + coordinate in PyTorch. -/
abbrev Memory (orders heads width : ℕ) := Fin orders → Fin heads → Vec width
def memory {v c o h a} (P : Compression v c) (pad : ℕ) (x : ℕ → Fin v)
    (bank : (i : Fin o) → Fin h → Head (i.val + 2) a) (t : ℕ) : Memory o h a :=
  fun i j => retrieve (bank i j) (suffix P pad x t (i.val + 2))
def project {o h a d} (W : Fin d → Memory o h a) (e : Memory o h a) : Vec d :=
  fun q => ∑ i, ∑ j, dot (W q i j) (e i j)
/-- Eq. 3–4. The value projection is independent of the query. -/
def gate {d} (h k gq gk : Vec d) (ε : ℝ) : ℝ :=
  sigmoid (dot (rms gq ε h) (rms gk ε k) / Real.sqrt d)
theorem gate_range {d} (h k gq gk : Vec d) (ε : ℝ) :
    0 < gate h k gq gk ε ∧ gate h k gq gk ε < 1 := sigmoid_range _
/-- Eq. 6 includes Eq. 4 as a one-branch specialization. -/
def gated {o h a d b} (wv : Fin d → Memory o h a) (wk : Fin b → Fin d → Memory o h a)
    (gq gk state : Fin b → Vec d) (ε : ℝ) (e : Memory o h a) (branch : Fin b) : Vec d :=
  fun j => gate (state branch) (project (wk branch) e) (gq branch) (gk branch) ε *
    project wv e j

/-- The kernel is indexed by lag, zero at the current position. Absent taps are zero. -/
def conv {d w} (kernel : Fin w → Vec d) (dilation : ℕ) (x : ℕ → Vec d) (t : ℕ) : Vec d :=
  fun j => ∑ i : Fin w, if i.val * dilation ≤ t then kernel i j * x (t - i.val * dilation) j else 0
def fusion {d w} (kernel : Fin w → Vec d) (dilation : ℕ) (g : Vec d) (ε : ℝ)
    (u : ℕ → Vec d) (t : ℕ) : Vec d :=
  fun j => silu (conv kernel dilation (fun s => rms g ε (u s)) t j) + u t j
def residual {d} (h y : Vec d) : Vec d := fun i => h i + y i

/-- Composite timestep in a document. The slot tables and value map are shared across
branches, the gate parameters and the depthwise taps are separate. -/
def forward {v c o heads a d b w} (P : Compression v c) (pad : ℕ) (x : ℕ → Fin v)
    (bank : (i : Fin o) → Fin heads → Head (i.val + 2) a)
    (wv : Fin d → Memory o heads a) (wk : Fin b → Fin d → Memory o heads a)
    (gq gk gc : Fin b → Vec d) (ker : Fin b → Fin w → Vec d)
    (ε : {r : ℝ // 0 < r}) (states : ℕ → Fin b → Vec d) (t : ℕ) (branch : Fin b) : Vec d :=
  let u := fun s => gated wv wk gq gk (states s) ε.val (memory P pad x bank s) branch
  residual (states t branch) (fusion (ker branch) (o + 1) (gc branch) ε.val u t)
theorem zero_kernel {d w} (δ : ℕ) (g : Vec d) (ε : ℝ) (u : ℕ → Vec d) (t : ℕ) :
    fusion (w := w) (fun _ _ => 0) δ g ε u t = u t := by
  funext j
  simp [fusion, conv, silu]
theorem conv_causal {d w} (kernel : Fin w → Vec d) (δ t : ℕ) (x y : ℕ → Vec d)
    (past : ∀ s ≤ t, x s = y s) : conv kernel δ x t = conv kernel δ y t := by
  funext j
  unfold conv
  apply Finset.sum_congr rfl
  intro i _
  rw [past (t - i.val * δ) (Nat.sub_le ..)]
theorem suffix_causal {v c} (P : Compression v c) (pad t n : ℕ) (x y : ℕ → Fin v)
    (past : ∀ s ≤ t, x s = y s) : suffix P pad x t n = suffix P pad y t n := by
  funext j
  unfold suffix
  split_ifs
  · rw [past _ (by have := j.isLt; omega)]
  · rfl

/-- Eq. 7 uses counts excluding vocabulary embedding and output head. -/
def allocation (total active ρ : ℝ) := (ρ * (total - active), (1 - ρ) * (total - active))
theorem allocated_budget (total active ρ : ℝ) :
    (allocation total active ρ).1 + (allocation total active ρ).2 = total - active := by
  unfold allocation
  ring

def gram {m d} (x : Fin m → Vec d) : Mat m m := fun i j => dot (x i) (x j)
private def off {m} (k : Mat m m) (i j : Fin m) : ℝ := if i = j then 0 else k i j
/-- Unbiased HSIC on symmetric Gram matrices, m≥4. -/
def hsic {m} (_ : 4 ≤ m) (k l : Mat m m) : ℝ :=
  let a := off k
  let b := off l
  let n : ℝ := m
  ((∑ i, ∑ j, a i j * b j i) +
    (∑ i, ∑ j, a i j) * (∑ i, ∑ j, b i j) / ((n - 1) * (n - 2)) -
    2 * (∑ i, (∑ j, a i j) * ∑ j, b i j) / (n - 2)) / (n * (n - 3))
/-- Eq. 8. Aggregate minibatch HSIC estimates before normalization. Degenerate
diagonal terms have no reported CKA. -/
def cka {B m} (hm : 4 ≤ m) (k l : Fin B → Mat m m) : Option ℝ :=
  let xx := ∑ b, hsic hm (k b) (k b)
  let yy := ∑ b, hsic hm (l b) (l b)
  if 0 < xx ∧ 0 < yy then some ((∑ b, hsic hm (k b) (l b)) / Real.sqrt (xx * yy)) else none
def IsTopK {L} (s : Vec L) (k : ℕ) (I : Finset (Fin L)) : Prop :=
  I.card = k ∧ ∀ i ∈ I, ∀ j ∉ I, s j ≤ s i
/-- Eq. 9. Layer labels in the paper are one-based. Either selection at a tie is
valid. The numerical implementation selects lower layer numbers first. -/
def alignment {L} (s : Vec L) (k : ℕ) (I : Finset (Fin L)) (_ : IsTopK s k I) : Option ℝ :=
  if (∑ i ∈ I, s i) = 0 then none
  else some ((∑ i ∈ I, s i * (i.val + 1 : ℕ)) / ∑ i ∈ I, s i)
def kl {V} (p q : Vec V) : ℝ := ∑ i, p i * Real.log (p i / q i)
def logitLens {d V} (unembed : Mat V d) (h : Vec d) : Vec V := softmax (mv unembed h)
def retained (ablated baseline : ℝ) := 100 * ablated / baseline

/-- Increasing the cardinality of a slot table does not change the number
of (order, head) lookups made for a token. This is not a zero-FLOP claim. -/
theorem read_count (orders heads : ℕ) :
    Fintype.card (Fin orders × Fin heads) = orders * heads := by simp

theorem forward_causal {v c o heads a d b w} (P : Compression v c) (pad : ℕ)
    (x y : ℕ → Fin v) (bank : (i : Fin o) → Fin heads → Head (i.val + 2) a)
    (wv : Fin d → Memory o heads a) (wk : Fin b → Fin d → Memory o heads a)
    (gq gk gc : Fin b → Vec d) (ker : Fin b → Fin w → Vec d)
    (ε : {r : ℝ // 0 < r}) (s z : ℕ → Fin b → Vec d) (t : ℕ) (j : Fin b)
    (hx : ∀ i ≤ t, x i = y i) (hs : ∀ i ≤ t, s i = z i) :
    forward P pad x bank wv wk gq gk gc ker ε s t j =
    forward P pad y bank wv wk gq gk gc ker ε z t j := by
  have hm (i : ℕ) (hi : i ≤ t) : memory P pad x bank i = memory P pad y bank i := by
    funext a' b' c'
    unfold memory
    rw [suffix_causal P pad i _ x y (fun k hk => hx k (hk.trans hi))]
  have hu (i : ℕ) (hi : i ≤ t) :
      gated wv wk gq gk (s i) ε.val (memory P pad x bank i) j =
      gated wv wk gq gk (z i) ε.val (memory P pad y bank i) j := by rw [hs i hi, hm i hi]
  funext k
  unfold forward residual fusion
  simp only
  have hc := conv_causal (ker j) (o + 1) t
    (fun i => rms (gc j) ε.val (gated wv wk gq gk (s i) ε.val (memory P pad x bank i) j))
    (fun i => rms (gc j) ε.val (gated wv wk gq gk (z i) ε.val (memory P pad y bank i) j))
    (fun i hi => congrArg (rms (gc j) ε.val) (hu i hi))
  rw [hc, hu t le_rfl, hs t le_rfl]
end
end Recurrent.Engram
