import Papers.SoftThinking.Lean.SoftThinking
namespace Recurrent.SoftThinking.Theory
noncomputable section
open scoped BigOperators
def simplex {v} (p : Vec v) := (∀ i, 0≤p i) ∧ (∑ i, p i)=1
def conceptSpace {v d} (e : Mat v d) : Set (Vec d) := {z | ∃ p, simplex p ∧ z=concept p e}
theorem concept_in_space {v d} (p : Vec v) (e : Mat v d) (hp : simplex p) :
    concept p e ∈ conceptSpace e := ⟨p,hp,rfl⟩

/-- Eq. 7, full path marginal with history-dependent categorical kernels. -/
def marginal {v} (next : List (Fin v) → Vec v) (out : List (Fin v) → ℝ) :
    ℕ → List (Fin v) → ℝ
  | 0,h => out h
  | n+1,h => ∑ i, next h i * marginal next out n (h++[i])
theorem tree_mass {v} (next : List (Fin v) → Vec v) (hp : ∀ h, simplex (next h)) (n : ℕ) (h) :
    marginal next (fun _ => 1) n h = 1 := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih => simp only [marginal,ih,mul_one]; exact (hp h).2
theorem tree_linear {v} (p : List (Fin v) → Vec v) (f g : List (Fin v) → ℝ) (a b : ℝ) (n) (h) :
    marginal p (fun x => a*f x+b*g x) n h = a*marginal p f n h+b*marginal p g n h := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih =>
    simp only [marginal,ih,Finset.mul_sum,mul_add,← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring

/-- Eq. 10 is exact for affine maps. For a quadratic the omitted term is variance. -/
theorem quadratic_gap {v} (p x : Vec v) (hp : (∑ i, p i)=1) :
    (∑ i, p i*(x i)^2) - (dot p x)^2 = ∑ i, p i*(x i-dot p x)^2 := by
  have he (i : Fin v) : p i*(x i-dot p x)^2 =
      p i*(x i)^2 - (p i*x i)*(2*dot p x) + p i*(dot p x)^2 := by ring
  simp_rw [he]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hp,one_mul]
  change _ = _ - dot p x * (2*dot p x) + (dot p x)^2
  ring
theorem coordinate_bounds {v d} (p : Vec v) (e : Mat v d) (j : Fin d) (hp : simplex p)
    (lo hi : ℝ) (hb : ∀ i, lo ≤ e i j ∧ e i j ≤ hi) : lo ≤ concept p e j ∧ concept p e j ≤ hi := by
  have hl := Finset.sum_le_sum (s:=Finset.univ) (fun i _ => mul_le_mul_of_nonneg_left (hb i).1 (hp.1 i))
  have hu := Finset.sum_le_sum (s:=Finset.univ) (fun i _ => mul_le_mul_of_nonneg_left (hb i).2 (hp.1 i))
  rw [← Finset.sum_mul,hp.2,one_mul] at hl hu
  exact ⟨hl,hu⟩
end
end Recurrent.SoftThinking.Theory
