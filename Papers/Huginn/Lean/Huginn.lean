import Papers.Shared.Lean.Basic
namespace Recurrent.Huginn
noncomputable section
open scoped BigOperators
def iterateWith {E S : Type} (R : E → S → S) (e : E) (s₀ : S) (r : ℕ) := Nat.iterate (R e) r s₀
theorem loop_split {E S : Type} (R : E → S → S) (e : E) (s₀ : S) (r k : ℕ) :
    iterateWith R e s₀ (r+k) = iterateWith R e (iterateWith R e s₀ k) r :=
  Function.iterate_add_apply ..
def sandwich {d} (att mlp n₁ n₂ n₃ n₄ : Vec d → Vec d) (x : Vec d) :=
  let h := n₂ (fun j => x j+att (n₁ x) j)
  n₄ (fun j => h j+mlp (n₃ h) j)
def adapter {d} (Ws We : Mat d d) (s e : Vec d) : Vec d := fun j => mv Ws s j+mv We e j
def gaussianLocation (rbar σ : ℝ) := Real.log rbar-σ^2/2
def rate (rbar σ standardNormal : ℝ) := Real.exp (gaussianLocation rbar σ+σ*standardNormal)
def cacheSlot (i k : ℕ) (hk : 0 < k) : Fin k := ⟨i%k,Nat.mod_lt _ hk⟩
def trainedLoops (r k : ℕ) := min r k
def initVariances (d depth : ℝ) := (2/(5*d), 1/(5*d*depth), (2/5:ℝ))
def embedScale (d : ℝ) := Real.sqrt d
def kl {V} (p q : Vec V) := ∑ i, p i*Real.log (p i/q i)
end
end Recurrent.Huginn
