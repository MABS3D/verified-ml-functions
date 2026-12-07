import Papers.Shared.Lean.Basic
namespace Recurrent.NorMuon
noncomputable section
open scoped BigOperators
def ema (b old x : ℝ) := b*old + (1-b)*x
def rowPower {n : ℕ} (x : Vec n) := dot x x/n
def normal (x v ε : ℝ) := x/(Real.sqrt v+ε)
def mm {m n k} (a : Mat m n) (b : Mat n k) : Mat m k := fun i j => ∑ s, a i s*b s j
def gram {m n} (x : Mat m n) : Mat m m := fun i j => dot (x i) (x j)
def ns {m n} (a b c : ℝ) (x : Mat m n) : Mat m n := fun i j =>
 a*x i j+b*mm (gram x) x i j+c*mm (mm (gram x) (gram x)) x i j
def adjust (η count norm : ℝ) := (1/5:ℝ)*η*Real.sqrt count/norm
def step (η wd adjusted w u : ℝ) := w-η*wd*w-adjusted*u
theorem rms_update (η n f : ℝ) (hn : 0<n) (hf : f ≠ 0) :
 adjust η n f * f / Real.sqrt n = η/5 := by
 have hs := Real.sqrt_pos.2 hn
 unfold adjust; field_simp
theorem second_nonneg (b v p : ℝ) (hl : 0≤b) (hu : b≤1) (hv : 0≤v) (hp : 0≤p) :
 0 ≤ ema b v p := by unfold ema; positivity
end
end Recurrent.NorMuon
