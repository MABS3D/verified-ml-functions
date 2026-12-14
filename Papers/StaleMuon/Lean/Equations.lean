import Papers.Shared.Lean.Basic

namespace StaleMuon
open Recurrent
noncomputable section

/-! Each matrix is a finite real array. Singular factors are explicit inputs to
the spectral representation. Bounds below are predicates with their hypotheses. -/
variable {m n k : ℕ}
def momentum (β : ℝ) (M G : Mat m n) := β • M + (1-β) • G
def nesterov (β : ℝ) (M G : Mat m n) := momentum β (momentum β M G) G
def coeff (m n : ℕ) := 0.2 * Real.sqrt (max m n)
def update (Φ : Mat m n → Mat m n) (w M g : Mat m n) (η β : ℝ) :=
  w - (η*coeff m n) • Φ (nesterov β M g)
def p (z : ℝ) := 3.4445*z-4.775*z^3+2.0315*z^5
def spectrum (j : ℕ) (z : ℝ) := p^[j] z
def innerF (x y : Mat m n) := ∑ i, dot (x i) (y i)
def fro (x : Mat m n) := Real.sqrt (innerF x x)
def spectral (U : Mat m k) (s : Vec k) (V : Mat n k) (r : ℝ) (j : ℕ := 5) : Mat m n :=
  fun i l => ∑ a, U i a * spectrum j (s a/r) * V l a
def history (β : ℝ) (t : ℕ) (M : Mat m n) := (β^(t+2)) • M
def input (N H : Mat m n) (a : ℝ) := N + a • H
def delta (Φ : Mat m n → Mat m n) (N H : Mat m n) (a : ℝ) := Φ (input N H a) - Φ N
def output (Φ : Mat m n → Mat m n) (N H : Mat m n) (l : ℝ) := Φ N + l • delta Φ N H 1
def rho (x y a : ℝ) := Real.sqrt (x^2 + a^2*y^2)
def square (N H : Mat m n) (a : ℝ) := innerF N N + 2*a*innerF N H + a^2*innerF H H
def perpendicular (U W : Mat m k) : Prop := ∀ i j, (∑ l, U l i*W l j) = 0
def blockDelta (U U' : Mat m k) (s t : Vec k) (V V' : Mat n k) (r r₀ a : ℝ) (j : ℕ) :=
  spectral U s V r j - spectral U s V r₀ j + spectral U' (a • t) V' r j
def normSplit (s t : Vec k) (a r r₀ : ℝ) (j : ℕ) :=
  ∑ i, ((spectrum j (s i/r) - spectrum j (s i/r₀))^2 + spectrum j (a*t i/r)^2)
def curvature {E : Type} [AddCommGroup E] [Module ℝ E] (D : ℝ → E) :=
  D (1/2) - (1/2 : ℝ) • D 1
def tent (t : ℝ) := min t (1-t)
def integralForm (integrate01 : (ℝ → ℝ) → ℝ) (F'' : ℝ → ℝ) :=
  -(integrate01 (fun t => tent t * F'' t))/2
def ratio (D : ℝ → Mat m n) := fro (D (1/2)) / fro (D 1)
def attenuation (j : ℕ) (z : ℝ) := 1-spectrum j z/(3.4445^j*z)
def bound (j : ℕ) (z : ℝ) :=
  4.775/3.4445*((3.4445:ℝ)^(2*j)-1)/(3.4445^2-1)*z^2
def smallSignal (j : ℕ) (z : ℝ) : Prop :=
  0 < z → (3.4445:ℝ)^(j-1)*z ≤ 1/4 → attenuation j z ∈ Set.Icc 0 (bound j z)
def normalized (a x y ε : ℝ) := a*y/(rho x y a+ε)
def interval (δ r rhalf : ℝ) := ((1-δ)*r/(2*rhalf),r/(2*(1-δ)*rhalf))
def exposure (w : Vec k) (D : Fin k → ℝ → Mat m n) (a : ℝ) :=
  (∑ i, w i * fro (D i a)^2) / ∑ i, w i * fro (D i 1)^2
def matched (P : ℝ) := Real.sqrt P
def shock (L : ℕ → ℝ) (b : ℕ) := L (b+50) - L b
def excess (muon adam : ℕ → ℝ) (b : ℕ) := shock muon b - shock adam b
def effects (retainA newA retainB newB : ℝ) := (retainA-newA,newB-retainB)
theorem dose_zero (Φ : Mat m n → Mat m n) (N H : Mat m n) : delta Φ N H 0 = 0 := by
  simp [delta, input]
theorem full_dose (Φ : Mat m n → Mat m n) (N H : Mat m n) : output Φ N H 1 = Φ (N+H) := by
  simp [output, delta, input]
theorem one_step (β : ℝ) (M G : Mat m n) (i : Fin m) (l : Fin n) :
    nesterov β M G i l - nesterov β 0 G i l = history β 0 M i l := by
  simp [nesterov, momentum, history, smul_eq_mul]
  ring
theorem midpoint (f : ℝ → ℝ) :
    (f (1/2)-f 0)-(f 1-f 0)/2=f (1/2)-(f 0+f 1)/2 := by ring

def control (G : Mat m n) : Mat m n :=
  fun i j => (if 0 < G i j then 1 else if G i j < 0 then -1 else 0)/Real.sqrt (max m n)
def horizon (β : ℝ) := 1/(1-β)
def fit (N : ℝ) := 0.26*Real.exp (-N/378)
def exponentialControls (base current β : ℝ) (t : ℕ) := (base*β^t,current*β^t)
def directionControls (B U V : Mat m n) (q₀ q₅ : ℝ) :=
  (B+V,B+q₅ • U,B+q₀ • U,B+(1/2:ℝ) • U)
def weight (η c : ℝ) := (η*c)^2
theorem decomposition (X Y P : ℝ) : X-P = (Y-P)+(X-Y) := by ring

end
end StaleMuon
