import Papers.Shared.Lean.Basic

namespace SymbolShortcuts
open Recurrent
noncomputable section

variable {n v r d : ℕ}

def prompt (rule : List ℕ) (demo query : ℕ → ℕ) :=
  rule.map demo ++ rule.dropLast.map query
def equivariant (h : List ℕ → ℕ) (π : Equiv.Perm ℕ) :=
  ∀ x, h (x.map π) = π (h x)
def agree (covered : Fin n → Bool) (f g : Fin n → ℕ) :=
  ∀ i, covered i = true → f i = g i
def count (covered : Fin n → Bool) (choices : Fin n → ℕ) :=
  ∏ i, if covered i then 1 else choices i
def slots (classes : ℕ) := 2 * classes^4
def unpin (p : ℝ) (N : ℕ) := 2*(1-p)^N - (1-2*p)^N
def biasRisk (V b : ℝ) (N : ℕ) := b+(1-b)*unpin (1/((2-b)*V)) N
def pairs (V : ℝ) := V*(V-1)/2
def pairHit (V : ℝ) (N : ℕ) := 1-(1-1/pairs V)^N
def bounds (V δ : ℝ) :=
  (2*V*Real.log (2*V/δ), pairs V * Real.log (pairs V/δ))
def unionBound (m : ℝ) (N : ℕ) := m * Real.exp (-(N:ℝ)/m)
def semantic (q : Vec r) (p : Vec v) (ans : Fin r → Fin v) :=
  -Real.log (∑ z, q z * p (ans z))
def steer (g a b : Vec d) := g + (b-a)
def swap (g donor : Vec d) (p : Mat d d) := g + mv p (donor-g)
def code (s : ℝ) (t : Fin v) : Vec v := fun i => if i = t then s else 0
def leverage (p : Mat v v) (t : Fin v) := dot (p t) (p t)
def codeBound (V m : ℕ) := (V:ℝ)-1 < 16*(m:ℝ)
def distance (x y : Vec n) := (∑ i, |x i - y i|)/n
def preference (p q : ℝ) := Real.log p - Real.log q

theorem fixed_program (ans : Fin r → Fin v) (inj : Function.Injective ans)
    (a b : Fin r) : ans a = ans b ↔ a = b := inj.eq_iff

theorem interchange_code {X U : Type} (f : X → U → ℕ) (g : X → U)
    (ans : X → ℕ → ℕ) (role : X → ℕ) (h : ∀ x y, f x (g y) = ans x (role y))
    (x : X) (hi : Function.Injective (ans x)) (a b : X) (he : g a = g b) :
    role a = role b := by
  apply hi
  rw [← h x a, ← h x b, he]

theorem target_semantic (q : Vec r) (ans : Fin r → Fin v) (inj : Function.Injective ans)
    (a : Fin r) :
    semantic q (fun t => if t = ans a then 1 else 0) ans = -Real.log (q a) := by
  simp [semantic, inj.eq_iff]

theorem no_observations (p : ℝ) : unpin p 0 = 1 := by norm_num [unpin]

def lookupScore (intended selected : Bool) (a b : Bool) : ℝ :=
  if a ∧ b then 1/2 else if a then (if intended then 0 else 1)
  else if b then (if intended then 1 else 0) else if selected = intended then 1 else 0
def meets (value threshold good later : ℝ) :=
  threshold ≤ value ∧ 0.9*later ≤ good
def expo (v t : Vec n) := (fun i => Real.log (v i), fun j => Real.log (t j))
def slope (x y : Vec n) :=
  let center := fun a : Vec n => fun i => a i - (∑ j, a j)/n
  dot (center x) (center y) / dot (center x) (center x)

theorem exclusive_reversal (r : Bool) :
    lookupScore r (!r) false false = 0 := by cases r <;> norm_num [lookupScore]

theorem unpin_two (p : ℝ) : unpin p 2 = 1 - 2*p^2 := by unfold unpin; ring

end
end SymbolShortcuts
