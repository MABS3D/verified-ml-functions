import Papers.DeepCrossAttention.Lean.DCA
import Papers.DeepCrossAttention.Lean.DCAMoment

/-! Heddes et al., Appendix B. Radial minimization after correcting B.6.
The following theorems are exact about the expression B.8 with coefficient d+2.
They do not assume the paper's network class construction. -/
namespace Recurrent.DCA
noncomputable section
open Real
open scoped BigOperators

def rayRisk (e m q a : ℝ) := e + m*a^2/2 - √(2/π)*q*a
def bestRadius (m q : ℝ) := √(2/π)*max q 0/m
def rayMinimum (e m q : ℝ) := e - (max q 0)^2/(π*m)

theorem bestRadius_nonneg {m : ℝ} (hm : 0 < m) (q : ℝ) : 0 ≤ bestRadius m q := by
  unfold bestRadius
  positivity

theorem rayRisk_at_best {m : ℝ} (hm : 0 < m) (e q : ℝ) :
    rayRisk e m q (bestRadius m q) = rayMinimum e m q := by
  have hc : (√(2/π))^2 = 2/π := Real.sq_sqrt (by positivity)
  by_cases h : 0 ≤ q
  · simp only [rayRisk, bestRadius, rayMinimum, max_eq_left h]
    field_simp [Real.pi_ne_zero, hm.ne'] at hc ⊢
    linear_combination -(q^2) * hc
  · simp [rayRisk, bestRadius, rayMinimum, max_eq_right (le_of_not_ge h)]

theorem rayRisk_minimal {m a : ℝ} (hm : 0 < m) (ha : 0 ≤ a) (e q : ℝ) :
    rayMinimum e m q ≤ rayRisk e m q a := by
  rw [← rayRisk_at_best hm]
  by_cases h : 0 ≤ q
  · unfold rayRisk bestRadius
    rw [max_eq_left h]
    have hn := sq_nonneg (m*a-√(2/π)*q)
    field_simp [hm.ne'] at *
    nlinarith
  · have hc : 0 ≤ √(2/π) := Real.sqrt_nonneg _
    have hl := mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hc (le_of_not_ge h)) ha
    simp only [rayRisk, bestRadius, max_eq_right (le_of_not_ge h), mul_zero, zero_div,
      zero_pow (by decide : 2 ≠ 0), add_zero, sub_zero]
    nlinarith [mul_nonneg hm.le (sq_nonneg a)]

private theorem dot_scaled {d} (a : ℝ) (u v : Vec d) :
    dot (fun i => a*u i) (fun i => a*v i) = a^2*dot u v := by
  unfold dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring
private theorem mv_scaled {d} (B : Sq d) (a : ℝ) (v : Vec d) :
    mv B (fun i => a*v i) = fun j => a*mv B v j := by
  funext j
  unfold mv dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- B.8 along any unit direction including the zero-radius endpoint. -/
theorem gaussianObjective_on_ray {d} (B : Sq d) (v : Vec d) (hv : dot v v = 1)
    (a : ℝ) (ha : 0 ≤ a) :
    gaussianObjective B (fun i => a*v i) (d+2) =
    rayRisk (frob2 B) (d+2) (B.trace + dot v (mv B v)) a := by
  simp only [gaussianObjective, dot_scaled, hv, mul_one, Real.sqrt_sq ha, mv_scaled, rayRisk]
  by_cases hz : a = 0
  · simp [hz]
  · field_simp [hz]

/-- A maximizing Rayleigh direction and the positive-part radius give the
least value over all candidate directions. No symmetry of B is needed. -/
theorem rayleigh_minimum {d} (B : Sq d) (u v : Vec d) (hu : dot u u = 1)
    (hv : dot v v = 1) (hmax : dot v (mv B v) ≤ dot u (mv B u)) (a : ℝ) (ha : 0 ≤ a) :
    gaussianObjective B (fun i => bestRadius (d+2) (B.trace+dot u (mv B u))*u i) (d+2) ≤
    gaussianObjective B (fun i => a*v i) (d+2) := by
  have hm : 0 < (d:ℝ)+2 := by positivity
  rw [gaussianObjective_on_ray _ _ hu _ (bestRadius_nonneg hm _), rayRisk_at_best hm,
      gaussianObjective_on_ray _ _ hv _ ha]
  refine (rayRisk_minimal hm ha _ _).trans ?_
  unfold rayRisk
  have h := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (add_le_add_left hmax B.trace) (Real.sqrt_nonneg (2/π))) ha
  linarith

theorem two_witness_bound (er e g₁ g₂ : ℝ) (h₁ : er ≤ e-g₁) (h₂ : er ≤ e-g₂) :
    er ≤ e-max g₁ g₂ := by
  rcases le_total g₁ g₂ with h | h
  · simpa only [max_eq_right h] using h₂
  · simpa only [max_eq_left h] using h₁
end
end Recurrent.DCA
