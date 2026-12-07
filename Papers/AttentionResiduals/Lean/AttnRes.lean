import Papers.Shared.Lean.Basic
namespace Recurrent.AttnRes
noncomputable section
open scoped BigOperators
/-- Eq. 1–4 incl. the nonnegative-kernel variant. The embedding occupies source 0. -/
def read {n d} (φ : Vec d → Vec d → ℝ) (q : Vec d) (v : Fin n → Vec d) : Vec d :=
  fun j => ∑ i, (φ q (v i) / ∑ k, φ q (v k)) * v i j
def kernel {d} (g : Vec d) (ε : ℝ) (q k : Vec d) := Real.exp (dot q (rms g ε k))
def blockSum {d} (v : List (Vec d)) : Vec d := fun j => (v.map (fun x => x j)).sum
/-- Eq. 5–6. The current block does not contribute a zero vector at its first layer. -/
def bank {d} (complete : List (Vec d)) (current : List (Vec d)) :=
  if current.isEmpty then complete else complete ++ [blockSum current]
theorem no_phantom_source {d} (b : List (Vec d)) : bank b [] = b := by simp [bank]
def merge {d} (m₁ z₁ m₂ z₂ : ℝ) (o₁ o₂ : Vec d) : Vec d :=
  let m := max m₁ m₂
  let a := Real.exp (m₁-m)
  let b := Real.exp (m₂-m)
  fun k => (a * o₁ k + b * o₂ k) / (a*z₁+b*z₂)
/-- Online merge recovers the exact joint normalized numerator; weights are already
rescaled into one common exponential frame. -/
theorem merge_exact (a b x y u v : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    (a*(x/a)+b*(y/b))/(a*(u/a)+b*(v/b)) = (x+y)/(u+v) := by
  field_simp [ha,hb]
def naiveComm (P V n d : ℕ) := (P*V*(P*V-1)/2)*n*d
def cachedComm (P V n d : ℕ) := (P*(P-1)/2 + (V-1)*P^2)*n*d
def interRead (n S d : ℕ) := 2*(n-1)*S*d
def interTotal (N S d : ℕ) := d*(N*S)*(N-1)
def interWrite (N S d : ℕ) := N*S*d
def intraRead (S d : ℕ) := S*(S-1)*d
def fullTraffic (N S d : ℕ) := (interTotal N S d + N*intraRead S d, 2*N*S*d)
def perLayerIO (N S d : ℕ) := (S+N)*d
def blockIO (N S d : ℝ) := ((N/S+3)*d, 2*d)
def mHCIO (m d : ℕ) := (8*m+2)*d+2*m^2+4*m
def weighted {d} (α β x v : Vec d) : Vec d := fun j => α j*x j+β j*v j
def gradStep {d} (w grad : Vec d) (η : ℝ) : Vec d := fun j => w j-η*grad j
def linearStore {m n} (S : Mat m n) (k : Vec m) (v : Vec n) : Mat m n :=
  fun i j => S i j + k i*v j
def hcWeight {m} (β α : Vec m) (transition : List (Mat m m)) :=
  dot β (transition.foldr (fun A x => mv A x) α)
def residualVJP {d} (Js : List (Mat d d)) (up : Vec d) : Vec d :=
  Js.foldr (fun J v i => v i + ∑ j, v j * J j i) up
def highwayWeight (gate : ℝ) (laterGates : List ℝ) := gate*(laterGates.map (1-·)).prod
/-- Descriptive fitted laws from Fig. 4, valid over the reported compute range. -/
def fitted (C : ℝ) := (1.891 * C ^ (-(0.057:ℝ)), 1.870 * C ^ (-(0.058:ℝ)),
  1.865 * C ^ (-(0.057:ℝ)))
end
end Recurrent.AttnRes
