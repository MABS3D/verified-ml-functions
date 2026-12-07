import Papers.LatentThoughtsTuning.Lean.LTTuning
import Mathlib.Analysis.Convex.Basic
import Mathlib.Topology.MetricSpace.HausdorffDistance
namespace Recurrent.LTTuning.Theory
noncomputable section
open scoped BigOperators
/-- Eq. 12 on any real normed vector space. The infimum need not be attained. -/
theorem manifold_contraction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {S : Set E} (hS : Convex ℝ S) (h e : E) (he : e ∈ S) (a : ℝ) (ha : 0≤a) (ha1 : a≤1) :
    Metric.infDist (a • h + (1-a) • e) S ≤ a * Metric.infDist h S := by
  rcases ha.eq_or_lt with hz | hp
  · subst a
    simp [Metric.infDist_zero_of_mem he]
  · rw [mul_comm]
    apply (div_le_iff₀ hp).1
    apply (Metric.le_infDist ⟨e,he⟩).2
    intro y hy
    apply (div_le_iff₀ hp).2
    have hc : a • y+(1-a) • e ∈ S := hS hy he ha (sub_nonneg.mpr ha1) (by ring)
    have hd : dist (a • h+(1-a) • e) (a • y+(1-a) • e) = dist h y * a := by
      rw [dist_eq_norm,add_sub_add_right_eq_sub,← smul_sub,norm_smul,Real.norm_eq_abs,abs_of_nonneg ha,dist_eq_norm]
      ring
    rw [← hd]
    exact Metric.infDist_le_dist_of_mem hc

def box (x : ℝ) := max 0 (min 1 x)
theorem nearest_box (x a : ℝ) (h₀ : 0≤a) (h₁ : a≤1) : (box x-x)^2 ≤ (a-x)^2 := by
  by_cases hx : x≤0
  · rw [box,min_eq_right (by linarith),max_eq_left hx]
    nlinarith [mul_nonneg h₀ (sub_nonneg.mpr hx)]
  · by_cases ht : 1≤x
    · rw [box,min_eq_left ht,max_eq_right (by norm_num)]
      nlinarith [mul_nonneg (sub_nonneg.mpr h₁) (sub_nonneg.mpr ht),sq_nonneg (1-a)]
    · rw [box,min_eq_right (le_of_not_ge ht),max_eq_right (le_of_not_ge hx)]
      simp [sq_nonneg]

/-- Eq. 19, minimizer over the stated interval, including minima at its boundary. -/
theorem constrained_optimum (h e r w d a : ℝ) (hp : 0<h+e-2*r+w*d^2) (ha₀ : 0≤a) (ha₁ : a≤1) :
    risk (box (optimum h e r w d)) h e r w d ≤ risk a h e r w d := by
  have he (z : ℝ) : risk z h e r w d - risk (optimum h e r w d) h e r w d =
      (h+e-2*r+w*d^2)*(z-optimum h e r w d)^2 := by
    unfold optimum risk
    field_simp [hp.ne']
    ring
  have hl := mul_le_mul_of_nonneg_left (nearest_box (optimum h e r w d) a ha₀ ha₁) hp.le
  rw [← he, ← he] at hl
  linarith

def adapter {d r} (gelu : ℝ → ℝ) (down : Mat r d) (up : Mat d r) (h : Vec d) : Vec d :=
  mv up (fun i => gelu (mv down h i))
def insertControls {v} : List (Bool × Fin v) → List (Option (Fin v))
  | [] => []
  | (b,t)::rest => (if b then [none,some t] else [some t]) ++ insertControls rest
theorem explicit_preserved {v} (xs : List (Bool × Fin v)) :
    (insertControls xs).filterMap id = xs.map Prod.snd := by
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    rcases p with ⟨b,t⟩
    cases b <;> simp [insertControls] <;> exact ih
end
end Recurrent.LTTuning.Theory
