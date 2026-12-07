import Papers.Shared.Lean.Basic
namespace Recurrent.Coconut
def roll {α : Type} (last : List α → α) : ℕ → List α → List α
 | 0, xs => xs
 | k+1, xs => roll last k (xs++[last xs])
theorem length_roll {α : Type} (f : List α → α) (k : ℕ) (xs : List α) :
 (roll f k xs).length=xs.length+k := by
 induction k generalizing xs with
 | zero => simp [roll]
 | succ k ih => simp [roll,ih]; omega
def curriculum {α : Type} (k c : ℕ) (steps : List α) := (k*c,steps.drop k)
noncomputable def predict {d v} (w : Mat v d) (h : Vec d) := softmax (mv w h)
end Recurrent.Coconut
