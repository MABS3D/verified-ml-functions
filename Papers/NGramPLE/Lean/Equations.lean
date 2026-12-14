import Papers.Shared.Lean.Basic

namespace NGramPLE
open Recurrent
noncomputable section

/-! Exact unigram, canonical multi-head n-grams, site-major readouts.
The CDF of the standard normal is passed to the exact GELU. -/
variable {d h : ℕ}

def address (tokens salt : Fin d → ℕ) (rows : ℕ) :=
  (List.finRange d |>.foldl (fun x i => Nat.xor x (tokens i * salt i)) 0) % rows
def key (raw canon : ℕ → ℕ) (pad order pos lag : ℕ) : ℕ :=
  if lag > pos then pad else if order = 1 then raw (pos-lag) else canon (raw (pos-lag))
def packedOffset (row sites site width col : ℕ) := (row*sites+site)*width+col
def width (uni bi tri : ℕ) := uni + bi + tri
def tableParams (sites : ℕ) (rows widths : Fin d → ℕ) :=
  sites * ∑ i, rows i * widths i
def active (backbone sites hidden readWidth : ℕ) := backbone + 3*hidden*readWidth*sites
def lookups (heads orders : ℕ) := 1 + heads*(orders-1)
def scaled (raw : Vec d) : Vec d := fun j => Real.sqrt d * raw j
def mix (t c : Vec d) : Vec d := fun j => (t j + c j) / Real.sqrt 2
def write (cdf : ℝ → ℝ) (wg : Mat d h) (wo : Mat h d) (gain hidden : Vec h)
    (slice : Vec d) (eps : ℝ) : Vec h :=
  let z := mv wg hidden
  rms gain eps (mv wo (fun j => (z j * cdf (z j)) * slice j))
def site (cdf : ℝ → ℝ) (wg wc : Mat d h) (wo : Mat h d) (gc : Vec d) (go e x : Vec h)
    (raw : Vec d) (eps : ℝ) : Vec h :=
  let c := rms gc eps (mv wc e)
  x + write cdf wg wo go x (mix (scaled raw) c) eps
def noContext (cdf : ℝ → ℝ) (wg : Mat d h) (wo : Mat h d) (go x : Vec h)
    (raw : Vec d) (eps : ℝ) := x + write cdf wg wo go x (scaled raw) eps
def scalarGate (hn kn : Vec h) := sigmoid (dot hn kn / Real.sqrt h)
def engram (wk wv : Mat h d) (gain norm x : Vec h) (t : Vec d) (eps : ℝ) :=
  let a := scalarGate (rms gain eps x) (rms norm eps (mv wk t))
  a • mv wv t
def denseLoss (N : ℝ) := 1.087 + 0.436 * Real.rpow N (-0.43)
def equivalent (loss : ℝ) := Real.rpow (0.436/(loss-1.087)) (1/0.43)
def fraction (N T : ℝ) := (T-N)/N
def liftRatio (N T : ℝ) :=
  let z := Real.rpow (fraction N T) 0.63
  1+0.87*Real.rpow N 0.12*z/(z+Real.rpow 4.2 0.63)
def combinedLift (experts tables : ℝ) := 1+experts+tables
def gateProbe (cosine : ℝ) := sigmoid (cosine+3)
def writeRatio (y x : Vec h) := Real.sqrt (dot y y) / Real.sqrt (dot x x)
def lion (w m g lr decay b₁ b₂ : ℝ) :=
  let z := b₁*m+(1-b₁)*g
  (w*(1-lr*decay)-lr*(if 0 < z then 1 else if z < 0 then -1 else 0), b₂*m+(1-b₂)*g)
def hashRate (lr : ℝ) := 5*lr
theorem exact_unigram (x c : ℕ → ℕ) (p t : ℕ) : key x c p 1 t 0 = x t := by
  simp [key]
theorem adjacent (r s l w j : ℕ) :
    packedOffset r s (l+1) w j = packedOffset r s l w j + w := by
  unfold packedOffset
  ring
theorem mix_swap (a b : Vec d) : mix a b = mix b a := by
  funext i
  simp [mix, add_comm]

def skips (t : ℕ) := ((t-2,t),(t-3,t-1,t))
def corr (x y : Vec d) :=
  let xc : Vec d := fun i => x i - (∑ j, x j)/d
  let yc : Vec d := fun i => y i - (∑ j, y j)/d
  dot xc yc / Real.sqrt (dot xc xc * dot yc yc)
def rSquared (y pred : Vec d) :=
  1-(∑ i, (y i-pred i)^2)/(∑ i, (y i-(∑ j, y j)/d)^2)
def scalarWrite (cdf : ℝ → ℝ) (wg : Vec h) (wo : Mat h d) (gain hidden : Vec h)
    (slice : Vec d) (eps : ℝ) : Vec h :=
  let z := dot wg hidden
  hidden + rms gain eps (mv wo ((z*cdf z) • slice))

end
end NGramPLE
