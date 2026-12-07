import Papers.Shared.Lean.Basic

/-! Luo, Cai, Hu, arXiv:2607.27230v2; one token at a time. D=H*K.
No factor 1/sqrt(K) in this paper. RMS reduction spans ALL H*K channels. -/
namespace Recurrent.MHAR
noncomputable section
open scoped BigOperators
abbrev Split (H K : ℕ) := Fin H → Vec K
def inner {H K} (x y : Split H K) := ∑ h, dot (x h) (y h)
def invRms {H K} (x : Split H K) (ε : ℝ) := 1 / Real.sqrt (inner x x / (H*K : ℕ) + ε)
def score {H K} (q g x : Split H K) (ε : ℝ) : Vec H :=
  fun h => dot (q h) (fun j => g h j * x h j * invRms x ε)
def weights {N H K} (q g : Split H K) (ε : ℝ) (s : Fin N → Split H K) (h : Fin H) :=
  softmax (fun i => score q g (s i) ε h)
def route {N H K} (q g : Split H K) (ε : ℝ) (s : Fin N → Split H K) : Split H K :=
  fun h j => ∑ i, weights q g ε s h i * s i h j
def attres {N K} (q g : Vec K) (ε : ℝ) (s : Fin N → Vec K) : Vec K :=
  fun j => ∑ i, (softmax fun n => dot q (fun k => g k * s n k *
    (1 / Real.sqrt (dot (s n) (s n) / (K : ℝ) + ε)))) i * s i j
theorem one_head {N K} (q g : Vec K) (ε : ℝ) (s : Fin N → Vec K) :
    route (H := 1) (fun _ => q) (fun _ => g) ε (fun n _ => s n) 0 = attres q g ε s := by
  funext j
  simp [route, weights, score, invRms, inner, attres]
theorem query_cardinality (H K : ℕ) : Fintype.card (Fin H × Fin K) = H*K := by simp
def delta {H K} (p read : Split H K) (a : ℝ) : Split H K := fun h j => p h j + a * read h j
theorem delta_closed {H K} (p r : Split H K) : delta p r 0 = p := by
  funext h j
  simp [delta]
def baseline {d} (s : Vec d) (f g norm : Vec d → Vec d) : Vec d :=
  let u := fun j => s j + f (norm s) j
  fun j => u j + g (norm u) j
/-- Online softmax state (max logit, renormalized partition, renormalized numerator)
after a nonempty prefix. The first state is (l₀,1,v₀). -/
def onlineStep {K} (old : ℝ × ℝ × Vec K) (l : ℝ) (v : Vec K) : ℝ × ℝ × Vec K :=
  let m := max old.1 l
  let a := Real.exp (old.1 - m)
  let b := Real.exp (l - m)
  (m, a * old.2.1 + b, fun j => a * old.2.2 j + b * v j)
/-- Appendix E, vector-Jacobian product for a routing site. -/
def dlogit {N H K} (s : Fin N → Split H K) (w : Fin H → Vec N) (dy : Split H K)
    (i : Fin N) (h : Fin H) : ℝ :=
  w h i * (dot (dy h) (s i h) - ∑ n, w h n * dot (dy h) (s n h))
def sourceGrad {H K} (q g s dy : Split H K) (dl w : Vec H) (ε : ℝ) : Split H K :=
  let r := invRms s ε
  let z := fun h j => g h j * dl h * q h j
  fun h j => r*z h j - r^3/(H*K : ℕ) * inner z s * s h j + w h * dy h j
def queryGrad {N H K} (g : Split H K) (s : Fin N → Split H K) (dl : Fin N → Vec H)
    (ε : ℝ) : Split H K := fun h j => ∑ n, dl n h * g h j * s n h j * invRms (s n) ε
def gainGrad {N H K} (q : Split H K) (s : Fin N → Split H K) (dl : Fin N → Vec H)
    (ε : ℝ) : Split H K := fun h j => ∑ n, dl n h * q h j * s n h j * invRms (s n) ε
/-- Shared logits add over slices before a single softmax. Appendix D's KL direction
is slice || shared, not slice || mean of slice distributions. -/
def disagreement {N H K} (q g : Split H K) (ε : ℝ) (s : Fin N → Split H K) : ℝ :=
  let a := softmax (fun n => ∑ h, score q g (s n) ε h)
  (∑ h, ∑ i, (weights q g ε s h i) * Real.log (weights q g ε s h i / a i)) / H
def powerLoss (A C α : ℝ) := A * C ^ (-α)
def equivalentCompute (base improved α : ℝ) := (base / improved) ^ (1 / α)
def collinearity {N H K} (s : Fin N → Split H K) : ℝ :=
  (∑ i, ∑ j, if i = j then 0 else inner (s i) (s j) /
    Real.sqrt (inner (s i) (s i) * inner (s j) (s j))) / (N * (N-1) : ℕ)
def deviation {N H} (w : Fin H → Vec N) (h : Fin H) (n : Fin N) : ℝ :=
  w h n - (∑ j, w j n) / H
end
end Recurrent.MHAR
