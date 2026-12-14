import Papers.Shared.Lean.Basic

namespace SymbolicMechanisms
open Recurrent
noncomputable section

variable {d n h : ℕ}

def center (z : Mat n d) : Vec d := fun j => (∑ i, z i j) / n
def intervene (z a b : Vec d) := z - a + b
def flip (out other : Fin n → ℕ) : ℝ :=
  (∑ i, if out i = other i then (1:ℝ) else 0) / n
def binding (e₁ a₁ e₂ a₂ q : ℕ) : Option ℕ :=
  if q = e₁ then some a₁ else if q = e₂ then some a₂ else none
def bias (exclusive total : ℕ) := (exclusive : ℝ) / total
def shared (w : Mat h d) (x : Vec d) := (mv w x, mv w x, mv w x)
def score (cdf : ℝ → ℝ) (q k : Vec d) (wq wk : Mat h d)
    (b u : Vec h) (c : ℝ) :=
  let z := mv wq q + mv wk k + b
  dot u (fun i => z i * cdf (z i)) + c
def mediation (pC pO bC bO : ℝ) := (pC-pO) - (bC-bO)
def similarity (x y : Vec d) := dot x y / Real.sqrt (dot x x * dot y y)
def weight (s μ σ : ℝ) := if μ + 0.5*σ < s then s else 0
def weighted (w sim : Vec h) := dot w sim / ∑ j, w j
def schedule (progress peak : ℝ) :=
  if progress ≤ 0.1 then peak*progress/0.1 else
    peak * (1 + Real.cos (Real.pi*(progress-0.1)/0.9))/2

theorem undo (z a b : Vec d) : intervene (intervene z a b) b a = z := by
  simp [intervene]

theorem permute_pairs (x y a b : ℕ) (hxy : x ≠ y) :
    binding x a y b x = binding y b x a x := by simp [binding, hxy]

def roleToken (a b : ℕ) (isB : Bool) := if isB then b else a
def centered (x : Mat n d) : Mat n d := fun i => x i - center x
def project (x : Mat n d) (axes : Mat h d) : Mat n h := fun i => mv axes (centered x i)

theorem matched_token (a b : ℕ) :
    roleToken a b true = roleToken b a false := rfl

end
end SymbolicMechanisms
