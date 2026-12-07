import Papers.DeepCrossAttention.Lean.DCAParity
import Mathlib.LinearAlgebra.Matrix.Rank
namespace Recurrent.DCA
noncomputable section
open scoped BigOperators
open Real
abbrev History (t d : ℕ) := Fin t → Vec d
def grn1 {t d} (b : Vec t) (G : History t d) : Vec d := fun j => ∑ i, b i*G i j
def grn2 {t d} (b G : History t d) : Vec d := fun j => ∑ i, b i j*G i j
def grn3 {t d} (b G : History t d) (w : Vec d) : Vec d :=
  fun j => ∑ i, (b i j + max (dot w (G i)) 0)*G i j
theorem init_sum {t d} (G : History t d) :
    grn3 (fun _ _ => 1) G (fun _ => 0) = fun j => ∑ i, G i j := by
  funext j
  simp [grn3,dot]
def composeQKV {t d} (b : Fin 3 → History t d) (w : Fin 3 → Vec d) (G : History t d) :=
  fun i => grn3 (b i) G (w i)
/-- Fig. 4. The raw Q branch enters the FFN pre-norm skip. Only the attention
output bypasses the FFN all the way to this layer's new history entry. -/
def decoder {d} (q k v : Vec d) (nq nk nv nf f : Vec d → Vec d)
    (att : Vec d → Vec d → Vec d → Vec d) : Vec d :=
  let a := att (nq q) (nk k) (nv v)
  let z := f (nf (fun j => q j + a j))
  fun j => a j + z j
def residualStack {d} (embedding : Vec d) (outs : List (Vec d)) : List (Vec d) := outs.reverse ++ [embedding]
def compressedStack {d} (embedding : Vec d) (chronological : List (Vec d)) (k : ℕ) :=
  let recent := chronological.reverse.take k
  let mid := chronological.reverse.drop k
  recent ++ (if mid.isEmpty then [] else [fun j => (mid.map (· j)).sum]) ++ [embedding]
def mlp {d r} (V : Mat d r) (U : Mat r d) (φ : ℝ → ℝ) (x : Vec d) := mv V (fun i => φ (mv U x i))

abbrev Sq (d : ℕ) := Matrix (Fin d) (Fin d) ℝ
def diagOf {d} (M : Sq d) := Matrix.diagonal M.diag
def frob2 {d} (M : Sq d) := ∑ i, ∑ j, (M i j)^2
def linearClass {d} (r : ℕ) (offset : Set (Sq d)) : Set (Sq d) :=
  {A | ∃ D ∈ offset, (A-D).rank ≤ r}
def excess {d} (A : Sq d) (C : Set (Sq d)) := sInf ((fun M => frob2 (A-M)) '' C)
def baseClass (d r : ℕ) := linearClass (d:=d) r {0}
def resClass (d r : ℕ) := linearClass (d:=d) r {1}
def scalarClass (d r : ℕ) := linearClass (d:=d) r (Set.range fun a : ℝ => a • (1 : Sq d))
def diagClass (d r : ℕ) := linearClass (d:=d) r (Set.range (@Matrix.diagonal (Fin d) ℝ _ _))
def reluWitness {d} (D M : Sq d) (w x : Vec d) : Vec d :=
  fun j => mv (D+M) x j + max (dot w x) 0 * x j
/-- The factor maps for bottleneck rank are passed with their allowed regularity.
Unrestricted set-theoretic injections would trivialize a real bottleneck. -/
def factorsVia {d} (f : Vec d → Vec d) (r : ℕ) (okIn : (Vec d → Vec r) → Prop)
    (okOut : (Vec r → Vec d) → Prop) : Prop :=
  ∃ g h, okIn g ∧ okOut h ∧ f = h ∘ g

/-- §4.2 evaluated on the SVD tail Δ and the projection onto its left subspace. -/
def tailTerms {d} (r : ℕ) (Δ : Sq d) :=
  (frob2 Δ, Δ.trace^2/(d-r : ℕ), ∑ j, (Δ j j)^2)
def witnessOne {d} (r : ℕ) (Δ P : Sq d) := Δ - (Δ.trace/(d-r : ℕ)) • P
def witnessTwo {d} (Δ : Sq d) := Δ - diagOf Δ
def v12Bounds {d} (r : ℕ) (Δ : Sq d) :=
  let (base,t,q) := tailTerms r Δ
  (base, base-t, base-max t q)
/-- Literal numerical expression in the published Thm 4.2. No proof of this bound is assumed. -/
def publishedV3 {d} (r : ℕ) (Δ : Sq d) (ν ν' : ℝ) :=
  let (base,t,q) := tailTerms r Δ
  base - max (t+ν^2/(π*(d+1))) (q+ν'^2/(π*(d+1)))
def b7 {d} (w : Vec d) : Sq d := fun i j =>
  let n := √(dot w w)
  ((if i=j then n else 0)+w i*w j/n)/√(2*π)
def gaussianObjective {d} (B : Sq d) (w : Vec d) (dimTerm : ℝ) :=
  let n := √(dot w w)
  frob2 B + dot w w * dimTerm / 2 - √(2/π)*(n*B.trace + dot w (mv B w)/n)
def xi (d : ℝ) := 1/(π*(d^2-1))
def eta (d κ : ℝ) := √(((κ*(1+xi d)-xi d)^2+xi d)/(1+xi d))
def budgetThresholds (d κ : ℝ) :=
  let f := fun a b => (1+a*(√(a^2+b)-a))^2
  (f κ 1 - 1, f κ d - 1, f (eta d κ) d - 1.6)
def gains (d r lo hi : ℝ) :=
  let c := (d-r)*lo^2
  let v := hi^2-lo^2
  (c-(√(d+r)-√d)^2*v, c-(√(1+r)-1)^2*v,
    (d-1/(π*(d+1))-r)*lo^2 + hi^2/(2*π*(d+1)) - (√(1.6+r)-1)^2*v)
def reducedRank (r d x : ℝ) := (r-d*x^2)/(1-x^2)
def parameterBudgets (d t r : ℕ) :=
  let base := 2*d*r
  let tri := t*(t-1)/2
  (base, base+tri, base+d*tri, base+d*tri+d*t)
end
end Recurrent.DCA
