import Papers.Shared.Lean.Basic

namespace TapeSAC
open Recurrent
noncomputable section

/-! Finite DAG, one node per operator invocation. A coordinate names one
tensor result. The number of nodes bounds the reverse traversal depth. -/
abbrev Coord := ℕ × ℕ × ℕ
def coord (op occurrence result : ℕ) : Coord := (op,occurrence,result)
def mandatory (coll dyn alloc : Finset Coord) := coll ∪ dyn ∪ alloc
def valid (s₀ s : Finset Coord) := s₀ ⊆ s
def ephemeral (all saved live : Finset Coord) := all \ (saved ∪ live)
structure Tape where
  nodes : Finset ℕ
  inputs : ℕ → Finset Coord
  outputs : ℕ → Finset Coord
  cost : ℕ → ℝ
def needed (g : Tape) (target barrier : Finset Coord) :=
  g.nodes.filter fun i => (g.outputs i ∩ (target \ barrier)).Nonempty
def expand (g : Tape) (stops target : Finset Coord) :=
  target ∪ (needed g target stops).biUnion g.inputs
def replay (g : Tape) (s live demand : Finset Coord) :=
  needed g ((expand g (s ∪ live))^[g.nodes.card] demand) (s ∪ live)
def missing (g : Tape) (s : Finset Coord) := g.nodes.filter fun i => ¬g.outputs i ⊆ s
def block (g : Tape) (s : Finset Coord) (last : ℕ) :=
  (missing g s).filter fun i => i ≤ last
def total (g : Tape) (steps : Finset ℕ) := ∑ i ∈ steps, g.cost i
def gain (g : Tape) (s₀ live demand extra : Finset Coord) :=
  total g (replay g s₀ live demand) - total g (replay g (s₀ ∪ extra) live demand)
def capacity (fraction device other margin frag : ℝ) :=
  fraction*device-other-margin-frag
def remaining {n : ℕ} [NeZero n] (cap base : Vec n) :=
  Finset.univ.inf' Finset.univ_nonempty (fun r => cap r-base r)
def worst {n : ℕ} [NeZero n] (tokens : Vec n) :=
  Finset.univ.sup' Finset.univ_nonempty tokens
def budget {n : ℕ} (m : Fin n → ℕ) (b : Vec n) := ∑ i, (m i : ℝ)*b i
def feasible {n : ℕ} (m : Fin n → ℕ) (b : Vec n) (base C : ℝ) := base + budget m b ≤ C
def optimal {n : ℕ} (m : Fin n → ℕ) (size value : ℕ → Vec n)
    (plans : Finset ℕ) (room : ℝ) (p : ℕ) : Prop :=
  p ∈ plans ∧ budget m (size p) ≤ room ∧
  ∀ q ∈ plans, budget m (size q) ≤ room → budget m (value q) ≤ budget m (value p)
def materialize (plan : Finset (ℕ × Coord)) (region : ℕ) (s₀ cand : Finset Coord) :=
  s₀ ∪ cand.filter (fun v => (region,v) ∈ plan)
theorem difference (g : Tape) (rp blk : Finset ℕ) (h : rp ⊆ blk) :
    total g blk - total g rp = total g (blk \ rp) := by
  unfold total
  exact (Finset.sum_sdiff_eq_sub h).symm
theorem retainsMandatory (π : Finset (ℕ × Coord)) (r : ℕ) (s cand : Finset Coord) :
    s ⊆ materialize π r s cand := Finset.subset_union_left
theorem within {n : ℕ} (m : Fin n → ℕ) (b : Vec n) (base C : ℝ) :
    feasible m b base C ↔ budget m b ≤ C-base := by unfold feasible; constructor <;> intro h <;> linarith

def lastMissing (g : Tape) (s demand : Finset Coord) :=
  (needed g demand s).sup id
def blockAtDemand (g : Tape) (s demand : Finset Coord) :=
  if (needed g demand s).Nonempty then block g s (lastMissing g s demand) else ∅
def replaySubset (g : Tape) (s live demand : Finset Coord) : Prop :=
  replay g s live demand ⊆ blockAtDemand g s (demand \ live)
def bucket (ceilings : Finset ℕ) (load ceiling : ℕ) : Prop :=
  ceiling ∈ ceilings ∧ load ≤ ceiling ∧ ∀ x ∈ ceilings, load ≤ x → ceiling ≤ x
def dominates (size gain size' gain' : ℝ) :=
  size ≤ size' ∧ gain' ≤ gain ∧ (size < size' ∨ gain' < gain)

end
end TapeSAC
