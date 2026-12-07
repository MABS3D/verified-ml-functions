import Papers.CompleteP.Lean.CompleteP
import Mathlib.Analysis.Asymptotics.AsymptoticEquivalent
import Mathlib.LinearAlgebra.Matrix.ToLin
namespace Recurrent.CompleteP
noncomputable section
open scoped BigOperators Asymptotics
open Filter Asymptotics
abbrev Sq (n : ℕ) := Matrix (Fin n) (Fin n) ℝ
def layer {n} (L a : ℝ) (F : Vec n → Vec n) (h : Vec n) : Vec n :=
 fun j => h j+residual L a*F h j
def latentLazy (change linear : ℕ × ℕ → ℝ) (nonlinearAtFiniteSize : Prop) : Prop :=
 nonlinearAtFiniteSize ∧ (fun p => |change p-linear p|) =o[atTop] (fun p => |linear p|)
theorem two_matrix_update {n} (W U V Z : Sq n) :
 (W+U)*(V+Z)-W*V = U*V + W*Z + U*Z := by noncomm_ring
theorem order_gap (a k : ℝ) : exponent a k-exponent a 1=(k-1)*(a-1) := by unfold exponent; ring
theorem higher_order_smaller (a k : ℝ) (ha : a<1) (hk : 1<k) : exponent a k < exponent a 1 := by
 have h := mul_neg_of_pos_of_neg (sub_pos.mpr hk) (sub_neg.mpr ha)
 linarith [order_gap a k]
def gaussianForwardMoment (h L a s phiSecond : ℝ) := h+L^(-2*a)*s^2*phiSecond
def varianceLimit (h a s : ℝ) : EReal :=
 if a>1/2 then (h: EReal) else if a=1/2 then ((h*Real.exp (s^2/2):ℝ):EReal) else ⊤
def gradient {n} (W : Mat n n) (deriv : ℝ → ℝ) (h g : Vec n) (L a : ℝ) : Vec n :=
 fun i => g i+residual L a*deriv (h i)*(∑ j, W j i*g j)
def depthAvg {l} (c x : Vec l) := dot c x/l
def signGrad (g p : ℝ) := g*p/Real.sqrt ((g*p)^2)
def alignmentVector {n} (g : ℝ) (old now : Vec n) := (∑ j, signGrad g (old j)*now j)/n
def preNorm {n} (h gain shift : Vec n) (ε : ℝ) : Vec n :=
 let mean := (∑ j, h j)/n
 let variance := (∑ j, (h j-mean)^2)/n
 fun j => (h j-mean)*gain j/Real.sqrt (variance+ε)+shift j
def decayStep (w grad z η decay : ℝ) := w-η*grad/z-η*decay*w
def momentUpdate (m v η ε : ℝ) := η*m/(Real.sqrt v+ε)
def alternativeIO (L a η ε n : ℝ) := (L^(-a),L^(2*a),η*L^a,ε*L^(-a)/n)
theorem io_variance_preserved (L a : ℝ) (h : 0<L) : (L^(-a))^2*L^(2*a)=1 := by
 rw [pow_two, ← Real.rpow_add h, ← Real.rpow_add h]
 rw [show -a + -a + 2*a=0 by ring, Real.rpow_zero]
def batchFit (F : ℝ) := max 32 (0.7857*F^(0.1527:ℝ)-306.8)
def flopSavings (dMu dComplete b : ℝ) := 1-(1-(dMu-dComplete))^(-1/b)
end
end Recurrent.CompleteP
