import Papers.GRAM.Lean.Dynamics
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! Appendix B.1. All weights are explicit. The mathematical patch layout uses
product indices to distinguish patch position, pixel position and channel. -/

open scoped BigOperators

namespace Gram

abbrev Features (n d : ℕ) := Fin n → Fin d → ℝ
abbrev LinearWeights (a b : Type*) := b → a → ℝ

noncomputable def affine {A B : Type*} [Fintype A]
    (w : LinearWeights A B) (bias : B → ℝ) (x : A → ℝ) (j : B) : ℝ :=
  bias j + ∑ i, w j i * x i

noncomputable def sigmoid (x : ℝ) : ℝ := (1 + Real.exp (-x))⁻¹
noncomputable def silu (x : ℝ) : ℝ := x * sigmoid x

noncomputable def swiGLU {A M B : Type*} [Fintype A] [Fintype M]
    (gate up : LinearWeights A M) (down : LinearWeights M B) (x : A → ℝ) : B → ℝ :=
  affine down 0 fun j => silu (affine gate 0 x j) * affine up 0 x j

noncomputable def softmax {A : Type*} [Fintype A] (x : A → ℝ) (i : A) : ℝ :=
  Real.exp (x i) / ∑ j, Real.exp (x j)

theorem softmax_pos {A : Type*} [Fintype A] (x : A → ℝ) (i : A) : 0 < softmax x i := by
  have hp : 0 < ∑ j, Real.exp (x j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (x j)) ⟨i, Finset.mem_univ _⟩
  exact div_pos (Real.exp_pos _) hp

theorem softmax_sum {A : Type*} [Fintype A] [Nonempty A] (x : A → ℝ) :
    ∑ i, softmax x i = 1 := by
  have h : 0 < ∑ j, Real.exp (x j) := by
    exact Finset.sum_pos (fun i _ => Real.exp_pos (x i)) Finset.univ_nonempty
  rw [← div_self (ne_of_gt h), Finset.sum_div]
  rfl

noncomputable def rmsNorm {A : Type*} [Fintype A] (eps : ℝ) (x : A → ℝ) (i : A) : ℝ :=
  x i / Real.sqrt ((∑ j, (x j) ^ 2) / Fintype.card A + eps)

/-- One pair of rotary coordinates. The two halves of each head form the pairs. -/
noncomputable def rotate (angle : ℝ) (v : ℝ × ℝ) : ℝ × ℝ :=
  (v.1 * Real.cos angle - v.2 * Real.sin angle,
    v.1 * Real.sin angle + v.2 * Real.cos angle)

theorem rotate_norm_sq (angle : ℝ) (v : ℝ × ℝ) :
    (rotate angle v).1 ^ 2 + (rotate angle v).2 ^ 2 = v.1 ^ 2 + v.2 ^ 2 := by
  simp only [rotate]
  calc
    _ = (v.1 ^ 2 + v.2 ^ 2) * (Real.sin angle ^ 2 + Real.cos angle ^ 2) := by ring
    _ = _ := by rw [Real.sin_sq_add_cos_sq, mul_one]

noncomputable def ropeAngle (base : ℝ) (position j halfDim : ℕ) : ℝ :=
  (position : ℝ) * base ^ (-(j : ℝ) / (halfDim : ℝ))

noncomputable def rope (base : ℝ) (position : ℕ) (v : Fin halfDim → ℝ × ℝ) :
    Fin halfDim → ℝ × ℝ :=
  fun i => rotate (ropeAngle base position i.val halfDim) (v i)

noncomputable def attentionHead (query key value : Features n d) : Features n d :=
  fun row channel =>
    let scores := fun col =>
      (∑ j, query row j * key col j) / Real.sqrt (d : ℝ)
    ∑ col, softmax scores col * value col channel

/-- The rotary transform is applied to queries and keys, as in the released core. -/
noncomputable def multiheadAttention {C : Type*} [Fintype C]
    (query key value : Fin heads → Features n d)
    (output : LinearWeights (Fin heads × Fin d) C) :
    Fin n → C → ℝ :=
  fun row => affine output 0 fun i => attentionHead (query i.1) (key i.1) (value i.1) row i.2

noncomputable def postNormBlock (eps : ℝ)
    (attention feedForward : Features n d → Features n d) (x : Features n d) :
    Features n d :=
  let r := fun j => rmsNorm eps (x j + attention x j)
  fun j => rmsNorm eps (r j + feedForward r j)

/-- The Sudoku block mixes across positions and then across channels. -/
noncomputable def sudokuBlock (eps : ℝ)
    (mixPositions : (Fin n → ℝ) → Fin n → ℝ)
    (mixChannels : (Fin d → ℝ) → Fin d → ℝ) (x : Features n d) : Features n d :=
  let transposed := fun j i => x i j
  let mixed := fun j => rmsNorm eps (transposed j + mixPositions (transposed j))
  fun i =>
    let row := fun j => mixed j i
    rmsNorm eps (row + mixChannels row)

noncomputable def encodeTokens {V P : Type*} (token : V → Fin d → ℝ)
    (registers : P → Fin r → Fin d → ℝ) (puzzle : P) (x : Fin n → V) :
    Fin r ⊕ Fin n → Fin d → ℝ :=
  fun pos channel => Real.sqrt (d : ℝ) *
    (Sum.elim (registers puzzle) (token ∘ x) pos channel)

def oneHot {V : Type*} [DecidableEq V] (token : V) (v : V) : ℝ :=
  if v = token then 1 else 0

def posteriorTokenFeatures {V : Type*} [DecidableEq V]
    (target : Fin n → V) (j : Fin r ⊕ Fin n) : V → ℝ :=
  Sum.elim (fun _ _ => 0) (oneHot ∘ target) j

def appendFeatures {A B : Type*} (x : A → ℝ) (y : B → ℝ) : A ⊕ B → ℝ :=
  Sum.elim x y

def content {A : Type*} (x : Fin r ⊕ Fin n → A) : Fin n → A :=
  x ∘ Sum.inr

def firstRegister {A : Type*} (x : Fin (r + 1) ⊕ Fin n → A) : A :=
  x (Sum.inl 0)

noncomputable def binarizePixel (pixel : Fin 256) : Bool :=
  decide ((1 / 2 : ℝ) ≤ pixel.val / (255 : ℝ))

def signedPixel (pixel : Bool) : ℝ := if pixel then 1 else -1

def convSize (input kernel padding : ℕ) : ℕ := input + 2 * padding + 1 - kernel

@[simp] theorem conv5_same (input : ℕ) : convSize input 5 2 = input := by
  simp [convSize]

noncomputable def conv2d {C O : Type*} [Fintype C]
    (w : O → C → Fin k → Fin k → ℝ) (bias : O → ℝ)
    (x : C → ℤ → ℤ → ℝ) (padding : ℕ) (o : O) (row col : ℕ) : ℝ :=
  bias o + ∑ c, ∑ i : Fin k, ∑ j : Fin k, w o c i j *
    x c ((row : ℤ) + i.val - padding) ((col : ℤ) + j.val - padding)

def zeroPad {C : Type*} (x : C → Fin h → Fin w → ℝ) (c : C) (i j : ℤ) : ℝ :=
  if hi : 0 ≤ i ∧ i.toNat < h then
    if hj : 0 ≤ j ∧ j.toNat < w then
      x c ⟨i.toNat, hi.2⟩ ⟨j.toNat, hj.2⟩
    else 0
  else 0

/-- The index `J` collects channels within a group and the spatial positions. -/
noncomputable def groupNorm {G J : Type*} [Fintype J] (eps : ℝ)
    (gain bias x : G → J → ℝ) (g : G) (i : J) : ℝ :=
  let mean := (∑ j, x g j) / Fintype.card J
  let var := (∑ j, (x g j - mean) ^ 2) / Fintype.card J
  gain g i * ((x g i - mean) / Real.sqrt (var + eps)) + bias g i

/-- Group normalization's affine weights are shared over spatial positions. -/
noncomputable def imageGroupNorm {G C H W : Type*} [Fintype C] [Fintype H] [Fintype W]
    (eps : ℝ) (gain bias : G → C → ℝ) (x : G → C → H → W → ℝ) :
    G → C → H → W → ℝ :=
  fun g c i j => groupNorm eps (fun (grp : G) (z : C × H × W) => gain grp z.1)
    (fun grp z => bias grp z.1) (fun grp z => x grp z.1 z.2.1 z.2.2) g (c, i, j)

def patchify {C A : Type*} (x : C → (Fin r × Fin p) → (Fin s × Fin p) → A) :
    (Fin r × Fin s) → (C × Fin p × Fin p) → A :=
  fun pos cell => x cell.1 (pos.1, cell.2.1) (pos.2, cell.2.2)

def unpatchify {C A : Type*} (patches : (Fin r × Fin s) → (C × Fin p × Fin p) → A) :
    C → (Fin r × Fin p) → (Fin s × Fin p) → A :=
  fun c row col => patches (row.1, col.1) (c, row.2, col.2)

@[simp] theorem unpatchify_patchify {C A : Type*}
    (x : C → (Fin r × Fin p) → (Fin s × Fin p) → A) :
    unpatchify (patchify x) = x := rfl

@[simp] theorem patchify_unpatchify {C A : Type*}
    (x : (Fin r × Fin s) → (C × Fin p × Fin p) → A) :
    patchify (unpatchify x) = x := rfl

noncomputable def projectPatches {C : Type*} [Fintype C]
    (w : LinearWeights (C × Fin p × Fin p) (Fin d)) (bias : Fin d → ℝ)
    (x : C → (Fin r × Fin p) → (Fin s × Fin p) → ℝ) :
    (Fin r × Fin s) → Fin d → ℝ :=
  affine w bias ∘ patchify x

noncomputable def decodePatches {C V : Type*}
    (w : LinearWeights (Fin d) (C × Fin p × Fin p × V))
    (bias : C × Fin p × Fin p × V → ℝ) (x : (Fin r × Fin s) → Fin d → ℝ) :
    C → (Fin r × Fin p) → (Fin s × Fin p) → V → ℝ :=
  unpatchify fun pos cell v => affine w bias (x pos) (cell.1, cell.2.1, cell.2.2, v)

end Gram
