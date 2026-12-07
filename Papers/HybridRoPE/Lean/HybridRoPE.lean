import Papers.Shared.Lean.Basic
namespace Recurrent.HybridRoPE
noncomputable section
def first (p x y : ℝ) := x*Real.cos p-y*Real.sin p
def second (p x y : ℝ) := x*Real.sin p+y*Real.cos p
theorem relative (p q x y u v : ℝ) :
 first p x y * first q u v + second p x y * second q u v =
 x*first (q-p) u v+y*second (q-p) u v := by
 simp only [first, second, Real.cos_sub, Real.sin_sub]; ring
def rope (layer : ℕ) := layer % 4 ≠ 3
def visible (layer window q k : ℕ) : Prop := k ≤ q ∧ (rope layer → q < k+window)
theorem last_global (q k j window : ℕ) : visible (4*j+3) window q k ↔ k ≤ q := by
 simp [visible, rope, Nat.add_mod]
end
end Recurrent.HybridRoPE
