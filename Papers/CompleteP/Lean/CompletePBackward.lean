import Papers.CompleteP.Lean.CompletePTheory
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
/-! CompleteP v4, Eq. (12) as a derivative identity, and the cancellation
issue in the unrestricted lower-order assertion of Eq. (13). -/
namespace Recurrent.CompleteP
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem backward_directional {n} (W : Mat n n) (φ dφ : ℝ→ℝ) (h g v : Vec n) (L α : ℝ)
    (hd : ∀ i,HasDerivAt φ (dφ (h i)) (h i)) :
    HasDerivAt (fun t : ℝ=>dot g (layer L α (fun u=>mv W (fun j=>φ (u j))) (fun i=>h i+t*v i)))
      (dot (gradient W dφ h g L α) v) 0 := by
  let r:=residual L α
  have line (i) : HasDerivAt (fun t : ℝ=>h i+t*v i) (v i) 0:=by
    simpa using (((hasDerivAt_id (0:ℝ)).mul_const (v i)).const_add (h i))
  have act (i) : HasDerivAt (fun t : ℝ=>φ (h i+t*v i)) (dφ (h i)*v i) 0:=by
    have H : HasDerivAt φ (dφ (h i)) (h i+(0:ℝ)*v i):=by simpa using hd i
    exact H.comp 0 (line i)
  have row (j) : HasDerivAt (fun t : ℝ=>∑ i,W j i*φ (h i+t*v i)) (∑ i,W j i*(dφ (h i)*v i)) 0:=
    HasDerivAt.fun_sum fun i _=>(act i).const_mul (W j i)
  have H:=HasDerivAt.fun_sum (u:=univ) (fun j _=>((line j).add ((row j).const_mul r)).const_mul (g j))
  change HasDerivAt (fun t : ℝ=>∑ j,g j*((h j+t*v j)+r*(∑ i,W j i*φ (h i+t*v i)))) _ _
  have ht : dot (gradient W dφ h g L α) v=∑ j,g j*(v j+r*(∑ i,W j i*(dφ (h i)*v i))):=by
    unfold dot gradient
    simp only [add_mul,mul_add,Finset.sum_add_distrib]
    congr 1
    simp_rw [Finset.mul_sum,Finset.sum_mul]
    rw [Finset.sum_comm]
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    dsimp [r]
    ring
  rw [ht]
  exact H

def centeredWeight (n : ℕ) (i : Fin n) : ℝ := ((2:ℝ)*i.val+1-n)/n

theorem weight_change {n} (i j : Fin n) (h : j.val=i.val+1) :
    centeredWeight n j-centeredWeight n i=2/(n:ℝ) := by
  unfold centeredWeight
  rw [h,Nat.cast_add,Nat.cast_one,←sub_div]
  ring

theorem weight_rev {n} (i : Fin n) : centeredWeight n i.rev= -centeredWeight n i := by
  unfold centeredWeight
  have h : (i.rev.val : ℝ)=(n:ℝ)-1-i.val:=by
    rw [Fin.val_rev]
    push_cast [Nat.cast_sub (by omega : i.val+1≤n)]
    ring
  rw [h]
  ring

theorem weighted_cancellation (n : ℕ) (a : ℝ) : depthAvg (centeredWeight n) (fun _=>a)=0 := by
  have h : (∑ i : Fin n,centeredWeight n i.rev*a)=∑ i : Fin n,centeredWeight n i*a :=
    Equiv.sum_comp Fin.revPerm (fun i : Fin n=>centeredWeight n i*a)
  simp_rw [weight_rev,neg_mul,Finset.sum_neg_distrib] at h
  have zero : (∑ i,centeredWeight n i*a)=0:=by linarith
  simp [depthAvg,dot,zero]

/-- At a strictly negative ReLU state all increments vanish for every weight
matrix, including nonzero matrices. The backward pass is constant there too. -/
theorem inactive_layer {n} (W : Mat n n) (L α : ℝ) :
    layer L α (fun u=>mv W (fun i=>max (u i) 0)) (fun _=>(-1:ℝ))=(fun _=>-1) ∧
    ∀ g : Vec n, gradient W (fun x=>if 0<x then 1 else 0) (fun _=>-1) g L α=g := by
  constructor
  · funext i;simp [layer,mv,dot]
  · intro g;funext i;simp [gradient]

end
end Recurrent.CompleteP
