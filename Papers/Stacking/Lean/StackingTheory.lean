import Papers.Stacking.Lean.Stacking
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
namespace Recurrent.Stacking
noncomputable section
open scoped BigOperators
def log10 (x : ℝ) := Real.log x / Real.log 10
def fit (N C a b c : ℝ) := (10:ℝ)^(a*log10 N+b/log10 C+c)
def growTiming (N C : ℝ) := fit N C 0.88 163.27 (-5.74)
def growFactor (N C : ℝ) := fit N C 1.01 (-29.88) (-7.36)
def optimum {ι : Type*} (loss : ι → ℝ) (i : ι) := ∀ j, loss i ≤ loss j
def pad {d extra} (x : Vec d) : Fin d ⊕ Fin extra → ℝ := Sum.elim x (fun _ => 0)
def wide {d e r s} (w : Mat r d) (a : Mat r e) (b : Mat s d) (c : Mat s e) :
 Matrix (Fin r ⊕ Fin s) (Fin d ⊕ Fin e) ℝ := Matrix.fromBlocks w a b c
theorem padded_linear {d e r s} (w : Mat r d) (a : Mat r e) (c : Mat s e) (x : Vec d) :
 (wide w a 0 c).mulVec (pad x) = pad (mv w x) := by
 funext i; cases i <;> simp [wide, pad, Matrix.mulVec, dotProduct, Fintype.sum_sum_type, mv, dot]
def mask {d e} (rate : ℝ) (x : Fin d ⊕ Fin e → ℝ) := fun j => match j with
 | Sum.inl i => x (.inl i)
 | Sum.inr i => rate*x (.inr i)
theorem masked_linear {d e r s} (w : Mat r d) (a : Mat r e) (b : Mat s d) (c : Mat s e) (x : Vec d) :
 mask 0 ((wide w a b c).mulVec (pad x))=pad (mv w x) := by
 funext i; cases i <;> simp [mask, wide, pad, Matrix.mulVec, dotProduct, Fintype.sum_sum_type, mv, dot]
theorem padded_norm {d e} (x : Vec d) : (∑ i : Fin d ⊕ Fin e, (pad x i)^2)=∑ j, (x j)^2 := by
 rw [Fintype.sum_sum_type]; simp [pad]
theorem rms_compensation (d D s : ℝ) (hd : 0<d) (hD : 0<D) (hs : 0<s) :
 (Real.sqrt d/Real.sqrt D)/Real.sqrt (s/D) = 1/Real.sqrt (s/d) := by
 rw [Real.sqrt_div hs.le,Real.sqrt_div hs.le]
 field_simp [Real.sqrt_ne_zero'.mpr hd, Real.sqrt_ne_zero'.mpr hD, Real.sqrt_ne_zero'.mpr hs]
def residualMask {d} (x y : Vec d) (c : ℝ) : Vec d := fun j => x j+c*y j
theorem inserted_zero {d} (x y : Vec d) : residualMask x y 0 = x := by funext j; simp [residualMask]
abbrev MatrixR (r c : ℕ) := Matrix (Fin r) (Fin c) ℝ
def growEmbedding {v d D} (E : MatrixR v d) (B : MatrixR D d) : MatrixR v D := E*B.transpose
def growWeight {r c R C} (w : MatrixR r c) (left : MatrixR R r) (right : MatrixR C c) :=
 left*w*right.transpose
def growDepth {l L r c} (D : Mat L l) (w : Fin l → MatrixR r c) (j : Fin L) : MatrixR r c :=
 ∑ i, D j i • w i
theorem basis_grow {r c} (w : MatrixR r c) : growWeight w 1 1=w := by simp [growWeight]
def erf (x : ℝ) := 2/Real.sqrt Real.pi * ∫ t : ℝ in 0..x, Real.exp (-t^2)
def gelu (x : ℝ) := x*(1+erf (x/Real.sqrt 2))/2
def swiglu {d f} (up gate : Mat f d) (down : Mat d f) (x : Vec d) :=
 mv down (fun j => silu (mv up x j)*(mv gate x j))
def head {t h} (q : Vec h) (k v : Fin t → Vec h) := fun j =>
 ∑ i, softmax (fun i => dot q (k i)/Real.sqrt h) i * v i j
def compositionRatio (retained all : ℝ) := retained/all
def preserves {α β} (small grown : α → β) := ∀ x, small x=grown x
def noiseBlend (w α ε : ℝ) := (1-α)*w+α*ε
def noiseVariance (d depth : ℝ) (out : Bool) := if out then 1/(d*depth^2) else 2/(5*d)
end
end Recurrent.Stacking
