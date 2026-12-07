import Papers.Shared.Lean.Basic
namespace Recurrent.GatedAttention
noncomputable section
open scoped BigOperators
def sdpa {T D} (q : Vec D) (K V : Fin T → Vec D) (allowed : Finset (Fin T)) : Vec D :=
  let z := fun i => Real.exp (dot q (K i)/Real.sqrt D)
  fun j => ∑ i ∈ allowed, z i / (∑ k ∈ allowed, z k) * V i j
def modify {d} (σ : ℝ → ℝ) (additive : Bool) (x gate : Vec d) : Vec d :=
  fun i => if additive then x i + σ (gate i) else x i * σ (gate i)
def g1 {T D d heads} (x : Vec d) (W : Fin heads → Mat D d)
    (Q : Fin heads → Vec D) (K V : Fin heads → Fin T → Vec D) (allowed : Finset (Fin T)) :=
  fun h => modify sigmoid false (sdpa (Q h) (K h) (V h) allowed) (mv (W h) x)
def nsSigmoid (x : ℝ) := 0.5+0.5*sigmoid x
theorem zero_gate {d} (x : Vec d) (i : Fin d) : modify sigmoid false x (fun _ => 0) i = x i/2 := by
  norm_num [modify,sigmoid,div_eq_mul_inv]
def before {T D} (a : Vec T) (v : Fin T → Vec D) (f : Vec D → Vec D) : Vec D :=
  fun j => ∑ i, a i*f (v i) j
def after {T D} (a : Vec T) (v : Fin T → Vec D) (f : Vec D → Vec D) : Vec D :=
  f (fun j => ∑ i, a i*v i j)
theorem linear_read {T D E} (a : Vec T) (v : Fin T → Vec D) (W : Mat E D) (e : Fin E) :
    mv W (fun j => ∑ i, a i*v i j) e = ∑ i, a i * mv W (v i) e := by
  simp only [mv,dot,Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring
end
end Recurrent.GatedAttention
