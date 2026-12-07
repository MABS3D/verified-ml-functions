import Papers.Shared.Lean.Basic
namespace Recurrent.Lotus
def latent {α : Type} [Add α] (f : α → α) (e : α) : ℕ → α
 | 0 => f e
 | r+1 => f (e + latent f e r)
theorem identity_loops (e : ℝ) (r : ℕ) : latent id e r = (r+1 : ℝ)*e := by
 induction r with
 | zero => simp [latent]
 | succ r ih => simp [latent,ih]; ring
def jointSupport {ι α : Type} (joint : Set (ι → α)) (i : ι) := (fun x : ι → α => x i) '' joint
theorem support_product {ι α : Type} (joint : Set (ι → α)) (x : ι → α) (hx : x∈joint) :
 ∀ i,x i ∈ jointSupport joint i := fun _ => ⟨x,hx,rfl⟩
noncomputable def objective (ans step w : ℝ) := ans+w*step
end Recurrent.Lotus
