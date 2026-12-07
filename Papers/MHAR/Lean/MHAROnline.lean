import Papers.MHAR.Lean.MHAR

/-! Appendix E of Multi-Head Attention Residuals. The identity holds over real
numbers for any number of sources and arbitrary signed value coordinates. -/
namespace Recurrent.MHAR
noncomputable section
abbrev State (k : ℕ) := ℝ × ℝ × Vec k
def rawMass {k} (s : State k) := Real.exp s.1 * s.2.1
def rawValue {k} (s : State k) (j : Fin k) := Real.exp s.1 * s.2.2 j

theorem rawMass_step {k} (s : State k) (l : ℝ) (v : Vec k) :
    rawMass (onlineStep s l v) = rawMass s + Real.exp l := by
  simp only [rawMass, onlineStep, Real.exp_sub]
  field_simp

theorem rawValue_step {k} (s : State k) (l : ℝ) (v : Vec k) (j : Fin k) :
    rawValue (onlineStep s l v) j = rawValue s j + Real.exp l * v j := by
  simp only [rawValue, onlineStep, Real.exp_sub]
  field_simp

def scan {k} (s : State k) (xs : List (ℝ × Vec k)) : State k :=
  xs.foldl (fun u x => onlineStep u x.1 x.2) s

theorem rawMass_scan {k} (s : State k) (xs : List (ℝ × Vec k)) :
    rawMass (scan s xs) = rawMass s + (xs.map (fun x => Real.exp x.1)).sum := by
  induction xs generalizing s with
  | nil => simp [scan]
  | cons a xs ih =>
    change rawMass (scan (onlineStep s a.1 a.2) xs) = _
    rw [ih, rawMass_step]
    simp [add_assoc]

theorem rawValue_scan {k} (s : State k) (xs : List (ℝ × Vec k)) (j : Fin k) :
    rawValue (scan s xs) j = rawValue s j + (xs.map (fun x => Real.exp x.1 * x.2 j)).sum := by
  induction xs generalizing s with
  | nil => simp [scan]
  | cons a xs ih =>
    change rawValue (scan (onlineStep s a.1 a.2) xs) j = _
    rw [ih, rawValue_step]
    simp [add_assoc]

/-- Initializing on the first source and scanning the tail yields the usual
exponential-weighted mean, independently for each coordinate of a head. -/
theorem online_eq_batch {k} (l : ℝ) (v : Vec k) (xs : List (ℝ × Vec k)) (j : Fin k) :
    let s := scan (l, 1, v) xs
    s.2.2 j / s.2.1 =
      (Real.exp l * v j + (xs.map (fun x => Real.exp x.1 * x.2 j)).sum) /
      (Real.exp l + (xs.map (fun x => Real.exp x.1)).sum) := by
  dsimp only
  let s : State k := (l, 1, v)
  have hn := rawValue_scan s xs j
  have hd := rawMass_scan s xs
  simp only [rawValue, rawMass, s, mul_one] at hn hd
  rw [← hn, ← hd, mul_div_mul_left _ _ (Real.exp_ne_zero _)]
end
end Recurrent.MHAR
