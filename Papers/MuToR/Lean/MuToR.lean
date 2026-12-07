import Papers.Shared.Lean.Basic
namespace Recurrent.MuToR
def visible (q k : ℕ) : Prop := k ≤ q ∧ (k%2=0 ∨ q=k)
def target (t d : ℕ) := t+d
def position (t d : ℕ) := t+d-1
def imageOffset (h w width : ℕ) := (h-1)*width+w-1
noncomputable def objective (a ntp reg : ℝ) := (1-a)*ntp + a*reg
theorem regular_view (t k : ℕ) : visible (2*t) k ↔ k%2=0 ∧ k/2 ≤ t := by
 unfold visible; omega
theorem register_diagonal (r : ℕ) : visible (2*r+1) (2*r+1) := by simp [visible]
theorem register_isolation (q k : ℕ) (h : visible q k) (odd : k%2=1) : q=k := by
 unfold visible at h; omega
theorem at_target_predecessor (t d : ℕ) (h : 0<d) : position t d + 1 = target t d := by
 unfold position target; omega
end Recurrent.MuToR
