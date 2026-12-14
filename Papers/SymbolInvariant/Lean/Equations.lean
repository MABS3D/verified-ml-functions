import Papers.Shared.Lean.Basic

namespace SymbolInvariant
open Recurrent
noncomputable section

variable {k d v : ℕ}

def renamed (π : Equiv.Perm (Fin v)) (a b : Fin v) := π.symm b = a
def variations (v k : ℕ) := v.descFactorial k
def consistency (u p : ℕ) : ℝ := 1 - ((u:ℝ)-1)/((p:ℝ)-1)
def encode (base token i : ℕ) :=
  if token < base then token else if token = base+i then base else base+1
def perStream (f : Vec d → Vec d) (x : Mat k d) : Mat k d := fun i => f (x i)
def aggregate (x : Mat k d) (owner : Option (Fin k)) : Vec d :=
  match owner with
  | none => fun j => (∑ i, x i j) / k
  | some i => x i
def residual (norm : Vec d → Vec d) (x y : Vec d) := norm (x + y)
def stage (att : Vec d → Vec d → Vec d) (norm : Vec d → Vec d)
    (x : Mat k d) (owner : Option (Fin k)) : Mat k d :=
  fun i => residual norm (x i) (att (x i) (aggregate x owner))
def project (base : Mat v d) (self : Vec d) (x : Mat k d) : Vec v × Vec k :=
  (mv base (aggregate x none), fun i => dot (x i) self)

theorem per_reindex (π : Equiv.Perm (Fin k)) (x : Mat k d) (f : Vec d → Vec d) :
    perStream f (x ∘ π) = perStream f x ∘ π := rfl

theorem aggregate_reindex (π : Equiv.Perm (Fin k)) (x : Mat k d) (o : Option (Fin k)) :
    aggregate (x ∘ π) (o.map π.symm) = aggregate x o := by
  cases o with
  | none =>
    funext j
    simp only [Option.map_none, aggregate, Function.comp_apply]
    rw [Equiv.sum_comp π (fun i => x i j)]
  | some i => simp [aggregate]

theorem output_reindex (π : Equiv.Perm (Fin k)) (x : Mat k d)
    (b : Mat v d) (s : Vec d) :
    project b s (x ∘ π) = ((project b s x).1, (project b s x).2 ∘ π) := by
  have h : aggregate (x ∘ π) none = aggregate x none := aggregate_reindex π x none
  simp only [project, h]
  rfl

inductive Formula
  | truth
  | atom (i : ℕ)
  | neg (a : Formula)
  | conj (a b : Formula)
  | disj (a b : Formula)
  | iff_ (a b : Formula)
  | xor_ (a b : Formula)
  | next_ (a : Formula)
  | until_ (a b : Formula)

def holds (p : ℕ → ℕ → Prop) : Formula → ℕ → Prop
  | .truth, _ => True
  | .atom i, t => p t i
  | .neg a, t => ¬ holds p a t
  | .conj a b, t => holds p a t ∧ holds p b t
  | .disj a b, t => holds p a t ∨ holds p b t
  | .iff_ a b, t => holds p a t ↔ holds p b t
  | .xor_ a b, t => ¬ (holds p a t ↔ holds p b t)
  | .next_ a, t => holds p a (t+1)
  | .until_ a b, t => ∃ j ≥ t, holds p b j ∧ ∀ i, t ≤ i → i < j → holds p a i

def selfStage (att : Vec d → Vec d → Vec d) (norm : Vec d → Vec d)
    (x : Mat k d) : Mat k d := fun i => residual norm (x i) (att (x i) (x i))
def cross (att : Vec d → Vec d → Vec d) (norm : Vec d → Vec d)
    (useAggregate : Bool) (x enc : Mat k d) (owner : Option (Fin k)) : Mat k d :=
  fun i => residual norm (x i)
    (att (x i) (if useAggregate then aggregate enc owner else enc i))
def decoder (att shared : Vec d → Vec d → Vec d) (norm ff : Vec d → Vec d)
    (x : Mat k d) (owner : Option (Fin k)) (layers : List (Mat k d → Mat k d)) :=
  let h := stage shared norm (selfStage att norm x) owner
  perStream (fun z => residual norm z (ff z)) (layers.foldl (fun u f => f u) h)

theorem stage_reindex (π : Equiv.Perm (Fin k)) (x : Mat k d) (o : Option (Fin k))
    (att : Vec d → Vec d → Vec d) (norm : Vec d → Vec d) :
    stage att norm (x ∘ π) (o.map π.symm) = stage att norm x o ∘ π := by
  funext i
  simp only [stage, aggregate_reindex, Function.comp_apply]

theorem cross_reindex (π : Equiv.Perm (Fin k)) (x e : Mat k d) (o : Option (Fin k))
    (att : Vec d → Vec d → Vec d) (norm : Vec d → Vec d) (agg : Bool) :
    cross att norm agg (x ∘ π) (e ∘ π) (o.map π.symm) = cross att norm agg x e o ∘ π := by
  funext i
  simp only [cross, aggregate_reindex, Function.comp_apply]

end
end SymbolInvariant
