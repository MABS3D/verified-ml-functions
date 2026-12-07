import Papers.Shared.Lean.Basic
namespace Recurrent.Ouro
noncomputable section
open scoped BigOperators
def recurrent {α : Type} (f : α → α) (h : α) (t : ℕ) := Nat.iterate f t h
/-- Each list entry is a non-terminal hazard. Last depth receives the remaining mass. -/
def exitMass : List ℝ → List ℝ
  | [] => [1]
  | p :: ps => p :: (exitMass ps).map ((1-p)*·)
private theorem sum_scaled (a : ℝ) (xs : List ℝ) : (xs.map (a*·)).sum = a*xs.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih,mul_add]
theorem normalized (hazards : List ℝ) : (exitMass hazards).sum = 1 := by
  induction hazards with
  | nil => simp [exitMass]
  | cons p ps ih =>
    simp only [exitMass,List.sum_cons,sum_scaled,ih,mul_one]
    ring
def survival (h : List ℝ) := (h.map (1-·)).prod
def exitCDF (h : List ℝ) := 1-survival h
def stage1 {t} (p ℓ : Vec t) (β : ℝ) := ∑ i, p i*(ℓ i+β*Real.log (p i))
def vi {t} (p ℓ prior : Vec t) (β : ℝ) := ∑ i, p i*(ℓ i+β*Real.log (p i/prior i))
def continuation (prev curr slope γ : ℝ) := sigmoid (slope*(max 0 (prev-curr)-γ))
def stage2 (pExit targetContinue : ℝ) :=
  -(targetContinue*Real.log (1-pExit)+(1-targetContinue)*Real.log pExit)
def capacity (people names facts p₁ p₂ params : ℝ) :=
  people*(Real.log names-p₁+Real.log facts-p₂)/(Real.log 2*params)
def fit (E A B C N D T t₁ t₂ t₃ α β γ : ℝ) :=
  E+A/(N+t₁)^α+B/(D+t₂)^β+C/(T+t₃)^γ

abbrev R (v : Type) := v → v → Prop
def sq {v} (r : R v) : R v := fun i j => ∃ k, r i k ∧ r k j
def clStep {v} (hidden r : R v) : R v := fun i j => r i j ∨ sq r i j ∨ hidden i j
def combined {v} (hidden ctx : R v) : R v := fun i j => i = j ∨ ctx i j ∨ hidden i j
def state {v} (hidden ctx : R v) : ℕ → R v
  | 0 => fun i j => i=j ∨ ctx i j
  | t+1 => clStep hidden (state hidden ctx t)
def doubling {v} (c : R v) : ℕ → R v
  | 0 => c
  | k+1 => sq (doubling c k)
/-- B.5 lower bound C^(2^k) ≤ R_(k+1), Boolean matrix order. -/
theorem coverage {v} (h c : R v) (k : ℕ) : ∀ i j, doubling (combined h c) k i j → state h c (k+1) i j := by
  induction k with
  | zero =>
    intro i j e
    rcases e with e | e | e
    · exact Or.inl (Or.inl e)
    · exact Or.inl (Or.inr e)
    · exact Or.inr (Or.inr e)
  | succ k ih =>
    rintro i j ⟨z,h₁,h₂⟩
    exact Or.inr (Or.inl ⟨z,ih i z h₁,ih z j h₂⟩)
/-- Upper bound: all represented edges are true paths in the union graph. -/
theorem sound {v} (h c : R v) (k : ℕ) : ∀ i j, state h c k i j →
    Relation.ReflTransGen (combined h c) i j := by
  induction k with
  | zero =>
    rintro i j (e|e)
    · subst j; exact .refl
    · exact .single (Or.inr (Or.inl e))
  | succ k ih =>
    rintro i j (old|⟨z,a,b⟩|edge)
    · exact ih i j old
    · exact (ih i z a).trans (ih z j b)
    · exact .single (Or.inr (Or.inr edge))
end
end Recurrent.Ouro
