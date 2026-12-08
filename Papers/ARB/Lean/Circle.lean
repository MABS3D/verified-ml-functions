import Papers.ARB.Lean.Arithmetic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-! Equations (1) and (2) over the real unit circle, independently of floating point. -/

namespace ArithmeticResidualBlocks

noncomputable def angle (p : ℕ) (r : ℤ) : ℝ := 2 * Real.pi * (r : ℝ) / p
noncomputable def unit (θ : ℝ) : ℝ × ℝ := (Real.cos θ, Real.sin θ)
noncomputable def circle (p : ℕ) (r : ℤ) : ℝ × ℝ := unit (angle p r)

noncomputable def circleMul (x y : ℝ × ℝ) : ℝ × ℝ :=
  (x.1 * y.1 - x.2 * y.2, x.2 * y.1 + x.1 * y.2)

noncomputable def conjugate (x : ℝ × ℝ) : ℝ × ℝ := (x.1, -x.2)

theorem circle_unit_norm (p : ℕ) (r : ℤ) : (circle p r).1 ^ 2 + (circle p r).2 ^ 2 = 1 := by
  exact (add_comm _ _).trans (Real.sin_sq_add_cos_sq (angle p r))

theorem unit_mul (x y : ℝ) : circleMul (unit x) (unit y) = unit (x + y) := by
  exact Prod.ext (Real.cos_add x y).symm (Real.sin_add x y).symm

theorem unit_conjugate (x : ℝ) : conjugate (unit x) = unit (-x) := by
  simp [conjugate, unit]

theorem circle_mod (p : ℕ) (hp : p ≠ 0) (r : ℤ) :
    circle p (r % (p : ℤ)) = circle p r := by
  have hr : (r : ℝ) = ((r % (p : ℤ) : ℤ) : ℝ) + (p : ℝ) * ((r / (p : ℤ) : ℤ) : ℝ) := by
    exact_mod_cast (Int.emod_add_mul_ediv r (p : ℤ)).symm
  have hangle : angle p r = angle p (r % (p : ℤ)) + (r / (p : ℤ) : ℤ) * (2 * Real.pi) := by
    change 2 * Real.pi * (r : ℝ) / p = _
    rw [hr]
    unfold angle
    field_simp [show (p : ℝ) ≠ 0 by exact_mod_cast hp]
  unfold circle
  rw [hangle]
  simp [unit, Real.cos_add_int_mul_two_pi, Real.sin_add_int_mul_two_pi]

theorem circle_add (p : ℕ) (hp : p ≠ 0) (a b : ℤ) :
    circleMul (circle p a) (circle p b) = circle p ((a + b) % (p : ℤ)) := by
  rw [circle_mod p hp]
  unfold circle
  rw [unit_mul]
  congr 1
  simp [angle, Int.cast_add, mul_add, add_div]

theorem circle_sub (p : ℕ) (hp : p ≠ 0) (a b : ℤ) :
    circleMul (conjugate (circle p b)) (circle p a) = circle p ((a - b) % (p : ℤ)) := by
  rw [circle_mod p hp]
  unfold circle
  rw [unit_conjugate, unit_mul]
  congr 1
  simp only [angle, Int.cast_sub]
  ring

noncomputable def templateScore (x y : ℝ × ℝ) : ℝ := x.1 * y.1 + x.2 * y.2

theorem templateScore_eq_cos (p : ℕ) (a b : ℤ) :
    templateScore (circle p a) (circle p b) = Real.cos (angle p a - angle p b) := by
  exact (Real.cos_sub _ _).symm

def largestPrime : ℕ := 23
noncomputable def minimumAngle : ℝ := 2 * Real.pi / largestPrime

end ArithmeticResidualBlocks
