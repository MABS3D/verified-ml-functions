import Papers.DeepCrossAttention.Lean.DCA
import Mathlib.Topology.Algebra.Module.Basic
namespace Recurrent.DCA
noncomputable section
open scoped BigOperators

/-- Proposition 4.5, the base network at an arbitrary chosen bottleneck, with
arbitrary continuous maps before and after the chosen nonlinear sublayer. -/
theorem serial_bottleneck {d r} (pre : Vec d → Vec d) (act : Vec d → Vec r)
    (out : Vec r → Vec d) (post : Vec d → Vec d)
    (hp : Continuous pre) (ha : Continuous act) (ho : Continuous out) (hq : Continuous post) :
    factorsVia (fun x => post (out (act (pre x)))) r Continuous Continuous :=
  ⟨act ∘ pre,post ∘ out,ha.comp hp,hq.comp ho,rfl⟩

/-- Collect the actual activations of every hidden sublayer. Each encoder is
allowed to depend on the complete previous network, via its function of x.
Each decoder includes the layer output matrix and the final static read.
Consequently the correction to the direct read factors through the SUM of the
widths, with continuous encoder and decoder. This applies to residual, scalar
and coordinatewise reads by taking their respective direct offsets. -/
theorem parallel_bottleneck {d T} (r : Fin T → ℕ)
    (enc : (i : Fin T) → Vec d → Vec (r i)) (dec : (i : Fin T) → Vec (r i) → Vec d)
    (he : ∀ i, Continuous (enc i)) (hd : ∀ i, Continuous (dec i)) :
    factorsVia (fun x => ∑ i, dec i (enc i x)) (∑ i,r i) Continuous Continuous := by
  classical
  let e : (Σ i : Fin T, Fin (r i)) ≃ Fin (∑ i,r i) := Fintype.equivFinOfCardEq (by simp)
  let g (x : Vec d) : Vec (∑ i,r i) := fun j => enc (e.symm j).1 x (e.symm j).2
  let h (z : Vec (∑ i,r i)) : Vec d := ∑ i, dec i (fun j => z (e ⟨i,j⟩))
  refine ⟨g,h,?_,?_,?_⟩
  · apply continuous_pi
    intro j
    exact (continuous_apply _).comp (he _)
  · apply continuous_finsetSum
    intro i _
    exact (hd i).comp (continuous_pi fun j => continuous_apply _)
  · funext x
    change (∑ i,dec i (enc i x)) = ∑ i, dec i (fun j => g x (e ⟨i,j⟩))
    apply Finset.sum_congr rfl
    intro i _
    apply congrArg (dec i)
    funext j
    exact (congrArg (fun z : Σ i : Fin T, Fin (r i) => enc z.1 x z.2) (e.symm_apply_apply ⟨i,j⟩)).symm
end
end Recurrent.DCA
