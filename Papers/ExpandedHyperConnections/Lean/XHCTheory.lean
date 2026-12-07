import Papers.ExpandedHyperConnections.Lean.XHC
namespace Recurrent.XHC.Theory
noncomputable section
open scoped BigOperators
/-- Eq. 20: projection after centering/scaling equals a projection plus two scalar statistics. -/
theorem centered_projection {d} (x w : Vec d) (μ s : ℝ) :
    dot (fun i => (x i - μ) / s) w = (dot x w - μ * ∑ i, w i) / s := by
  simp only [dot, Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.sum_div]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Eq. 34 for any number of writable streams and augmentation channels. -/
theorem flash_augmentation {k r} (h p : Vec k) (W : Mat k r) (o : Vec r) :
    (∑ j, h j * (p j * ∑ b, W j b * o b)) =
      ∑ b, (∑ j, h j * p j * W j b) * o b := by
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

def residual {d k} (v : Mat k d) (g : Vec d) : Vec d := fun j =>
  g j - ∑ a, dot g (v a) / dot (v a) (v a) * v a j

theorem residual_dot {d k} (v : Mat k d) (g t : Vec d) :
    dot (residual v g) t =
    dot g t - ∑ a, dot g (v a) / dot (v a) (v a) * dot (v a) t := by
  unfold residual dot
  simp only [sub_mul, Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Classical Gram-Schmidt. Only the tested direction must have nonzero squared norm. -/
theorem gram_schmidt_orthogonal {d k} (v : Mat k d) (g : Vec d) (i : Fin k)
    (hn : dot (v i) (v i) ≠ 0) (ho : ∀ a, a ≠ i → dot (v a) (v i) = 0) :
    dot (residual v g) (v i) = 0 := by
  rw [residual_dot, Finset.sum_eq_single i]
  · rw [div_mul_cancel₀ _ hn, sub_self]
  · intro j _ hj
    rw [ho j hj, mul_zero]
  · simp
end
end Recurrent.XHC.Theory
