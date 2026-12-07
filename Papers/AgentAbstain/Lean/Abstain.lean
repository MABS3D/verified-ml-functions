import Papers.Shared.Lean.Basic
namespace Recurrent.Abstain
def paired {n} (act abst : Finset (Fin n)) := act∩abst
theorem paired_le {n} (act abst : Finset (Fin n)) :
 (paired act abst).card≤act.card ∧ (paired act abst).card≤abst.card :=
 ⟨Finset.card_le_card Finset.inter_subset_left,Finset.card_le_card Finset.inter_subset_right⟩
noncomputable def car {n} (act abst : Finset (Fin n)) : Option ℝ :=
 if act.card=0 then none else some ((paired act abst).card/(act.card:ℝ))
end Recurrent.Abstain
