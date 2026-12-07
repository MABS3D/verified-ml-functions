import Papers.MultiEpochSGD.Lean.MultiEpoch
import Mathlib.Analysis.Asymptotics.AsymptoticEquivalent
import Mathlib.LinearAlgebra.Matrix.ToLin
namespace Recurrent.MultiEpoch
noncomputable section
open scoped BigOperators Asymptotics
open Filter Asymptotics
abbrev Sq (d : ℕ) := Matrix (Fin d) (Fin d) ℝ
structure Aff (d : ℕ) where
  mat : Sq d
  shift : Vec d
def act {d} (s : Aff d) (v : Vec d) : Vec d := s.mat.mulVec v+s.shift
def after {d} (b a : Aff d) : Aff d := ⟨b.mat*a.mat,b.mat.mulVec a.shift+b.shift⟩
theorem act_after {d} (a b : Aff d) (v : Vec d) : act (after b a) v=act b (act a v) := by
 simp [act, after, Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]
def sampleStep {d} (x : Vec d) (y η : ℝ) : Aff d :=
 ⟨1-η • Matrix.vecMulVec x x, fun j => η*y*x j⟩
def epoch {d} (steps : List (Aff d)) : Aff d :=
 steps.foldl (fun s t => after t s) ⟨1,0⟩
theorem fold_act {d} (steps : List (Aff d)) (init : Aff d) (v : Vec d) :
 act (steps.foldl (fun s t => after t s) init) v = steps.foldl (fun w t => act t w) (act init v) := by
 induction steps generalizing init v with
 | nil => rfl
 | cons t ts ih => simp only [List.foldl_cons, ih, act_after]
theorem epoch_exact {d} (steps : List (Aff d)) (v : Vec d) :
 act (epoch steps) v = steps.foldl (fun w t => act t w) v := by
 rw [epoch,fold_act]; simp [act]

/-- Appendix E (2–5). Surrogate means factorise occurrences of the population covariance. -/
def meanProp {d} (H : Sq d) (η : ℝ) (n : ℕ) := (1-η • H)^n
def meanPair {d} (H : Sq d) (η : ℝ) (l r : ℕ) := meanProp H η l * H * (meanProp H η r).transpose
/-- Appendix G, spectral components of the risk surrogate. Coordinates of the initial error
are expressed in the eigenbasis of the covariance. No diagonal approximation is made here. -/
def biasEach (lami θ η : ℝ) (k n : ℕ) := lami*θ^2*(1-η*lami)^(2*k*n)/2
def crossEach (lami σ2 η : ℝ) (k n : ℕ) :=
 let q := 1-η*lami
 σ2/n*(1-q^(k*n))*(q^n-q^(k*n))/(1+q^n)
def withinEach (lami σ2 η : ℝ) (k n : ℕ) :=
 η*σ2/2*lami*(1-(1-η*lami)^(2*k*n))/(2-η*lami)
def surrogate {d} (lams θ : Vec d) (σ2 η : ℝ) (k n : ℕ) :=
 ∑ i, (biasEach (lams i) (θ i) η k n + crossEach (lams i) σ2 η k n + withinEach (lams i) σ2 η k n)
theorem one_epoch_cross (lami σ2 η : ℝ) (n : ℕ) : crossEach lami σ2 η 1 n=0 := by simp [crossEach]
/-- Factorisation that turns the difference of the two cross-epoch geometric sums into Ψ1. -/
theorem geometric_cross (a z : ℝ) (h : 1+a≠0) :
 (1-z)^2-(1-a)*(1-z^2)/(1+a)=2*(1-z)*(a-z)/(1+a) := by field_simp; ring
def effectiveReuse (risk : ℕ → ℕ → ℝ) (k n : ℕ) (h : ∃ t, risk 1 t≤risk k n) : ℝ :=
 (Nat.find h : ℝ)/n
theorem reuse_minimal (risk : ℕ → ℕ → ℝ) (k n : ℕ) (h : ∃ t, risk 1 t≤risk k n) :
 risk 1 (Nat.find h) ≤ risk k n ∧ ∀ t < Nat.find h, risk k n < risk 1 t := by
 exact ⟨Nat.find_spec h,fun t ht => lt_of_not_ge (Nat.find_min h ht)⟩
def lowRisk (σ2 tr lammin t : ℝ) := σ2*tr/(8*lammin)*Real.log t/t
def highRisk (σ2 d n : ℝ) := σ2*d/(2*n)
def highReuse (tr lammin d n : ℝ) := tr/(4*lammin*d)*Real.log n
def powThreshold (a b n : ℝ) := n^(b/(a-b))
def logThreshold (b n : ℝ) := Real.log n ^ b
def highDimRisk (a t : ℝ) := t^(-(a-1)/a)
def lawExponent (i : ℕ) (a b : ℝ) := ((i+1 : ℕ) : ℝ)^(-(a-b))
def lawScale (i : ℕ) (b : ℝ) := ((i+1 : ℕ) : ℝ)^(-b)
def logMass (i : ℕ) (a b : ℝ) := ((i+1 : ℕ) : ℝ)^(-a) * (Real.log (i+2))^b
def logScale (i : ℕ) (b : ℝ) := (Real.log (i+2))^(-b)
/-- Conclusions of Thms 4.1–4.2, as predicates on risk optimised over the allowed
step sizes and effective reuse for an admissible sequence of epoch counts. Boundary K≍log N
is intentionally unspecified. These definitions do not assert sufficiency of the assumptions. -/
def strongLaws (K : ℕ → ℕ) (risk reuse : ℕ → ℝ) (σ2 tr lammin d : ℝ) : Prop :=
 let ks := fun n => (K n : ℝ)
 let ls := fun n : ℕ => Real.log n
 ((ks =o[atTop] ls) → (risk ~[atTop] fun n => lowRisk σ2 tr lammin (ks n * n)) ∧ (reuse ~[atTop] ks)) ∧
 ((ls =o[atTop] ks) → (risk ~[atTop] fun n => highRisk σ2 d n) ∧ (reuse ~[atTop] fun n => highReuse tr lammin d n))
/-- Thms 5.1–5.3 and D.1. Use threshold N^(b/(a-b)) or log(N)^b. -/
def spectralLaws (K : ℕ → ℕ) (threshold risk reuse : ℕ → ℝ) (a : ℝ) : Prop :=
 let ks := fun n => (K n : ℝ)
 ((ks =o[atTop] threshold) → (risk =Θ[atTop] fun n => highDimRisk a (ks n*n)) ∧ (reuse ~[atTop] ks)) ∧
 ((threshold =o[atTop] ks) → (risk =Θ[atTop] fun n => highDimRisk a (threshold n*n)) ∧ (reuse =Θ[atTop] threshold))
def polynomialLR (η0 b α t : ℝ) := η0/(1+b*t^α)
def hoeffding (d n D t : ℝ) := 2*d*Real.exp (-n*t^2/(8*D^4))
def smallBall (a r : ℝ) := a*r
def netSmallest (d n : ℕ) (D A t : ℝ) :=
 (3*D)^d*(2*A)^n*(n:ℝ)^(((n:ℝ)-d)/2)*t^(((n:ℝ)-d)/2)
def recurrenceStep (α k0 k A β z : ℝ) := Real.exp (-α/(k0+k+1))*z+A/(k0+k+1)^(β+1)
end
end Recurrent.MultiEpoch
