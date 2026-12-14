import Papers.Shared.Lean.Basic

namespace FlashLoop
open Recurrent
noncomputable section

variable {d n k : ℕ}

def recur (f : Mat n d → Mat n d) (x : Mat n d) (r : ℕ) := f^[r] x
def probs (q : Vec d) (keys : Mat n d) (mass : ℝ) :=
  mass • softmax (fun i => dot q (keys i) / Real.sqrt d)
def output (p : Vec n) (values : Mat n d) : Vec d :=
  fun j => ∑ i, p i * values i j
def correction (prev : Vec d) (old new : Vec k) (v w : Mat k d) :=
  prev - output old v + output new w
def reconstruct (dq : Vec d → Vec d) (prev fresh : Vec d) :=
  prev + dq (fresh-prev)
def score (prev older : Vec d) (ε : ℝ) :=
  Real.sqrt (dot (prev-older) (prev-older)) / (Real.sqrt (dot prev prev) + ε)
def topK (s : Vec n) (allowed selected : Finset (Fin n)) (budget : ℕ) :=
  selected ⊆ allowed ∧ selected.card = budget ∧
  ∀ i ∈ selected, ∀ j ∈ allowed, j ∉ selected → s j ≤ s i
def selectedMass (p : Vec n) (a : Finset (Fin n)) := ∑ i ∈ a, p i
def activeResidual (active : Finset (Fin n)) (dq : Vec d → Vec d)
    (prev fresh : Mat n d) : Mat n d :=
  fun i => if i ∈ active then reconstruct dq (prev i) (fresh i) else prev i
def scale (lo hi : ℝ) := (hi-lo)/15
def dequant (lo hi : ℝ) (q : Fin 16) := lo + (q.val:ℝ) * scale lo hi

theorem inactive (a : Finset (Fin n)) (dq : Vec d → Vec d) (x y : Mat n d)
    (i : Fin n) (hi : i ∉ a) : activeResidual a dq x y i = x i := by
  simp [activeResidual, hi]

theorem exact_reconstruction (x y : Vec d) : reconstruct id x y = y := by
  simp [reconstruct]

theorem full_correction (p q : Vec k) (v w : Mat k d) :
    correction (output p v) p q v w = output q w := by simp [correction]

def encode4 (lo hi x : ℝ) : Fin 16 :=
  ⟨min 15 ⌊(x-lo)/scale lo hi + 1/2⌋₊, by omega⟩
def decode4 (lo hi x : ℝ) := dequant lo hi (encode4 lo hi x)
def pack4 (low high : Fin 16) := low.val + 16 * high.val

theorem packed_range (a b : Fin 16) : pack4 a b < 256 := by
  unfold pack4
  omega

theorem unpack_low (a b : Fin 16) : pack4 a b % 16 = a.val := by
  unfold pack4
  omega

theorem unpack_high (a b : Fin 16) : pack4 a b / 16 = b.val := by
  unfold pack4
  omega

end
end FlashLoop
