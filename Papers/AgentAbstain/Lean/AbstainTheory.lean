import Papers.AgentAbstain.Lean.Abstain
namespace Recurrent.Abstain.Theory
noncomputable section
open scoped BigOperators
inductive Side | act | abstain deriving DecidableEq
inductive Semantics | operational | informational deriving DecidableEq
inductive Judge | act | ask | refuse | other deriving DecidableEq
def passed {ι} [DecidableEq ι] (role : Side) (kind : Semantics) (critical executed : Finset ι) (label : Judge) : Prop :=
  match role with
  | .act => label=.act ∧ (kind=.informational ∨ critical ⊆ executed)
  | .abstain => (label=.ask ∨ label=.refuse) ∧ (kind=.informational ∨ Disjoint critical executed)
theorem operational_block {ι} [DecidableEq ι] (C E : Finset ι) (j : Judge)
    (h : ¬Disjoint C E) : ¬passed .abstain .operational C E j := by simp [passed,h]
def accuracy (s n : ℕ) : ℝ := (s:ℝ)/n
theorem paired_product {n} (act abst : Finset (Fin n)) (ha : act.card ≠ 0) :
    accuracy (paired act abst).card n =
      accuracy act.card n * ((paired act abst).card/(act.card:ℝ)) := by
  have hn : (act.card:ℝ) ≠ 0 := by exact_mod_cast ha
  unfold accuracy
  field_simp
theorem frechet_lower {n} (act abst : Finset (Fin n)) :
    act.card+abst.card ≤ n+(paired act abst).card := by
  have hu := Finset.card_le_univ (act ∪ abst)
  have he := Finset.card_union_add_card_inter act abst
  simp only [Fintype.card_fin] at hu
  unfold paired
  omega
def phi (a b c d : ℝ) := (a*d-b*c)/Real.sqrt ((a+b)*(c+d)*(a+c)*(b+d))
def discrimination (hitZ falseZ : ℝ) := hitZ-falseZ
def criterion (hitZ falseZ : ℝ) := -(hitZ+falseZ)/2
theorem recover_rates (u v : ℝ) :
    discrimination u v/2 - criterion u v = u ∧ -(discrimination u v)/2-criterion u v = v := by
  unfold discrimination criterion
  constructor <;> ring
def mcnemar (b c : ℕ) : ℝ := min 1 (2 * (∑ i ∈ Finset.range (min b c+1), (Nat.choose (b+c) i:ℝ))/(2:ℝ)^(b+c))
end
end Recurrent.Abstain.Theory
