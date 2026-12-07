import Papers.Hyperloop.Lean.Hyperloop
import Mathlib.Analysis.Convex.Birkhoff
namespace Recurrent.MHC
noncomputable section
open scoped BigOperators Matrix.Norms.L2Operator
abbrev Sq (n : ℕ) := Matrix (Fin n) (Fin n) ℝ
def row {n} (M : Sq n) : Sq n := fun i j => M i j/(∑ k, M i k)
def col {n} (M : Sq n) : Sq n := fun i j => M i j/(∑ k, M k j)
def sinkhorn {n} (logits : Sq n) (t : ℕ) : Sq n :=
  Nat.iterate (fun M => row (col M)) t (fun i j => Real.exp (logits i j))
theorem composite {n} {A B : Sq n} (ha : A ∈ doublyStochastic ℝ (Fin n))
    (hb : B ∈ doublyStochastic ℝ (Fin n)) : A*B ∈ doublyStochastic ℝ (Fin n) :=
  (doublyStochastic ℝ (Fin n)).mul_mem ha hb
theorem nonexpansive {n} {A : Sq n} (h : A ∈ doublyStochastic ℝ (Fin n)) : ‖A‖ ≤ 1 :=
  Matrix.l2_opNorm_le_one_of_mem_doublyStochastic h
theorem geometry (n : ℕ) : (doublyStochastic ℝ (Fin n) : Set (Sq n)) =
    convexHull ℝ {σ.permMatrix ℝ | σ : Equiv.Perm (Fin n)} := doublyStochastic_eq_convexHull_permMatrix
def act {n d} (S : Hyperloop.Stream n d) (pre post : Vec n) (res : Sq n)
    (F : Vec d → Vec d) : Hyperloop.Stream n d :=
  let v := F (Hyperloop.combine pre S)
  fun i j => (∑ k, res i k*S k j) + post i*v j
def rawHC {d} (W state : Vec d) (α bias ε : ℝ) :=
  α * Real.tanh (dot W (rms (fun _ => 1) ε state)) + bias
def fused {d} (w z : Vec d) (α b ε : ℝ) :=
  α*dot w z / Real.sqrt (dot z z / d + ε) + b
def checkpointWords (n d L block : ℕ) := n*d*((L+block-1)/block)+(n+2)*d*block
def optimalBlock (n d L b : ℕ) : Prop :=
  0 < b ∧ b ≤ L ∧ ∀ k, 0 < k → k ≤ L → checkpointWords n d L b ≤ checkpointWords n d L k
def relaxedBlock (n L : ℝ) := Real.sqrt (n*L/(n+2))
end
end Recurrent.MHC
