import Papers.Shared.Lean.Basic

namespace LatentRectification
open Recurrent
noncomputable section

variable {d s n : ℕ}

def depth (enc : Vec d → Vec s → Vec s) (normZ : Vec d → Vec d)
    (normS : Vec s → Vec s) (z : Vec d) (prev : Vec s) :=
  enc (normZ z) (normS prev) + prev

def rate (decoder : Vec s) (state : Vec s) := 2 * sigmoid (dot decoder state)
def update (h u : Vec d) (η : ℝ) := h + η • u
def rectify (r : Vec d → Vec d) (δ : Vec d) := δ + r δ
def clip (δ : Vec d) (c ε : ℝ) := (min 1 (c / (Real.sqrt (dot δ δ) + ε))) • δ
def step (block r : Vec d → Vec d) (enc : Vec d → Vec s → Vec s)
    (decoder : Vec s) (c ε : ℝ) (p : Vec d × Vec s) :=
  let z := block p.1
  let st := enc z p.2 + p.2
  (update p.1 (clip (rectify r (z - p.1)) c ε) (rate decoder st), st)

def roll (f : Vec d × Vec s → Vec d × Vec s) (h : Vec d) (t : ℕ) :=
  f^[t] (h, 0)
def nll (tokens : Fin n → ℕ) (p : (i : Fin n) → Vec (tokens i)) :=
  -(∑ i, (∑ j, Real.log (p i j)) / (tokens i : ℝ)) / n

theorem bounded (w state : Vec s) : 0 < rate w state ∧ rate w state < 2 := by
  obtain ⟨hl, hu⟩ := sigmoid_range (dot w state)
  unfold rate
  constructor <;> linarith

theorem initial_rate (w : Vec s) : rate w 0 = 1 := by
  norm_num [rate, dot, sigmoid]

theorem exact_step (h z : Vec d) : update h (z - h) 1 = z := by
  simp [update]

def movement (z h : Vec d) := Real.sqrt (dot (z-h) (z-h)) / Real.sqrt (dot h h)
def driftCos (a b : Vec d) := dot a b / Real.sqrt (dot a a * dot b b)
theorem clip_inactive (x : Vec d) (c ε : ℝ) (hp : 0 < Real.sqrt (dot x x) + ε)
    (hc : Real.sqrt (dot x x) + ε ≤ c) : clip x c ε = x := by
  unfold clip
  rw [min_eq_left ((one_le_div hp).mpr hc), one_smul]

end
end LatentRectification
