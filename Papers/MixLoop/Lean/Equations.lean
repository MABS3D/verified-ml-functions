import Papers.Shared.Lean.Basic

namespace MixLoop
open Recurrent
noncomputable section

variable {d n k v m : ℕ}

/- Main text 1–4, 8.1–8.3. Rows of a matrix are output coordinates. -/
def recur (f : Vec d → Vec d) (x : Vec d) (depth : ℕ) := f^[depth] x
def scale (α : ℝ) (rank : ℕ) := α/rank
def delta (a : Mat k d) (b : Mat m k) (α : ℝ) (x : Vec d) :=
  scale α k • mv b (mv a x)
def merged (w : Mat m d) (a : Mat k d) (b : Mat m k) (α : ℝ) : Mat m d :=
  fun i j => w i j + scale α k * ∑ r, b i r * a r j
def calls (H L : ℕ) := H*(L+1)
def hrmDepth (H L : ℕ) := (calls H L : ℝ)/2
def pages (depth tokens blockSize : ℕ) := depth*((tokens + blockSize - 1)/blockSize)
def dim (dims : Fin n → ℕ × ℕ) (rank : ℕ) :=
  ∑ i, rank*((dims i).1+(dims i).2)
def ce (z : Vec v) (y : Fin v) := Real.log (∑ j, Real.exp (z j)) - z y
def risk (z : Mat n v) (y : Fin n → Fin v) := (∑ i, ce (z i) (y i)) / n
def frob (a b : Mat m d) := ∑ i, dot (a i) (b i)
def hiddenInner (prob : Vec n) (x y : Mat n d) := ∑ i, prob i * dot (x i) (y i)

theorem merge_exact (w : Mat m d) (a : Mat k d) (b : Mat m k) (α : ℝ) (x : Vec d) :
    mv (merged w a b α) x = mv w x + delta a b α x := by
  funext i
  simp only [mv, dot, merged, delta, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    add_mul, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  congr 1
  rw [Finset.sum_comm]

/- 5–6 and 8.4–8.15. Derivatives, norm bounds and SVD data are inputs.
   Use weighted coordinates (multiply observations by the square root of mass). -/
def smooth (difference K distance : ℝ) := difference ≤ K*distance
def m1 (J K radius : ℝ) := J+K*radius
def tangent (A : Mat d d) (B : Mat d k) (prev : Vec d) (e : Vec k) :=
  mv A prev + mv B e
def remainder (y y₀ : Vec d) (J : Mat d k) (e : Vec k) := y-y₀-mv J e
def quadratic (K normSq : ℝ) := K*normSq/2
def pinv (left : Mat n d) (right : Mat n k) (σ : Vec n) (gap : Vec d) : Vec k :=
  fun i => ∑ j, (dot (left j) gap / σ j) * right j i
def unreachable (J : Mat d k) (gap : Vec d) (c : Vec k) := gap - mv J c
def truncated (u : Mat d n) (σ : Vec n) (vT : Mat n m) (rank : ℕ) : Mat d m :=
  fun i j => ∑ a, if a.val < rank then u i a * σ a * vT a j else 0
def tailSq (σ : Mat m n) (rank : ℕ) :=
  ∑ s, ∑ j, if j.val < rank then 0 else (σ s j)^2
def errorSq (uSq J τSq : ℝ) := uSq+J^2*τSq
def distanceBound (gap err K η cSq : ℝ) :=
  (1-η)*gap + η*err + K*η^2*cSq/2
def bestStep (gap err K cSq : ℝ) := (gap-err)/(K*cSq)
def factorScale (η κ σ : ℝ) := Real.sqrt (η/κ) * Real.sqrt σ
def factorSq (η κ : ℝ) (σ : Vec k) := 2*η/κ * ∑ j, σ j

theorem improves_distance (gap err K η cSq : ℝ) (hp : 0 < η)
    (h : K*η*cSq < 2*(gap-err)) : distanceBound gap err K η cSq < gap := by
  unfold distanceBound
  linarith [mul_lt_mul_of_pos_left h hp]

/- 7–9 and 8.16–8.31. Conditional risk certificates. -/
def adjoint (w : Mat v d) (a : Vec v) : Vec d := fun j => ∑ i, w i j * a i
def grad (w : Mat v d) (b : Vec v) (u : Vec d) (π : Vec v) :=
  adjoint w (softmax (mv w u + b)-π)
def hessian (p z : Vec v) := (∑ j, p j*(z j)^2) - (dot p z)^2
def gapCE (before after : ℝ) := before-after
def bregman (before after linearTerm : ℝ) := after-before-linearTerm
def gradBound (w : ℝ) := Real.sqrt 2 * w
def gradLip (w distance : ℝ) := w^2*distance
def beta (w M K : ℝ) := w^2*M^2 + Real.sqrt 2*w*K
def descent (base linearTerm β normSq : ℝ) := base + linearTerm + β*normSq/2
def margin (gap q err : ℝ) := gap - q*err
def sufficient (q J tail gap uSq : ℝ) := q^2*J^2*tail < gap^2 - q^2*uSq
def benefit (η μ β cSq : ℝ) := η*μ - β*η^2*cSq/2
def maxBenefit (μ β cSq : ℝ) := μ^2/(2*β*cSq)
def riskBound (b opt γ : ℝ) := -b+opt+2*γ

theorem benefit_pos (η μ β cSq : ℝ) (hη : 0 < η)
    (h : β*η*cSq < 2*μ) : 0 < benefit η μ β cSq := by
  unfold benefit
  linarith [mul_lt_mul_of_pos_left h hη]

theorem trained_bound (trained empTrain empCandidate candidate base b opt γ : ℝ)
    (ht : trained ≤ empTrain+γ) (ho : empTrain ≤ empCandidate+opt)
    (hc : empCandidate ≤ candidate+γ) (hb : candidate-base ≤ -b) :
    trained-base ≤ riskBound b opt γ := by unfold riskBound; linarith

/- Appendix 8.32–8.35. Sequence-weighted sampling with token averaging. -/
def tokenMean (s w : Vec n) := (∑ i, s i)/(∑ i, w i)
def eventProb (prob events counts : Vec n) := dot prob events / dot prob counts
def maxLoss (vocab zmax : ℝ) := Real.log vocab + 2*zmax
def cover (radius a : ℝ) (p : ℕ) := (1+2*radius/a)^p
def hoeffding (samples ε : ℝ) := 2*Real.exp (-2*samples*ε^2)
def threshold (p radius a ζ samples : ℝ) :=
  Real.sqrt ((p*Real.log (1+2*radius/a)+Real.log (4/ζ))/(2*samples))
def deviations (lmax wmax t : ℝ) := (lmax*wmax*t,wmax*t)
def deviation (lip a lmax wmax meanW t : ℝ) := 2*lip*a + 2*lmax*wmax*t/meanW

theorem ratio_difference (s w S W : ℝ) (hw : w ≠ 0) (hW : W ≠ 0) :
    s/w-S/W = (s-S)/w - (S/W)*(w-W)/w := by
  field_simp
  ring

def ceRemainder (u z : Vec v) (label : Fin v) :=
  ce z label - ce u label - (dot (softmax u) (z-u) - (z label-u label))
def remainderBound (diff normSq : ℝ) := 0 ≤ diff ∧ diff ≤ normSq/2
def chainGradient (J : Mat v d) (q : Vec v) := adjoint J q
def gradDifference (J K : Mat v d) (a b : Vec v) :=
  adjoint J (a-b) + adjoint (J-K) b
def finiteDeviation (trained expected : ℝ) (γ : ℝ) :=
  |trained-expected| ≤ γ

theorem gradient_split (J K : Mat v d) (a b : Vec v) :
    chainGradient J a - chainGradient K b = gradDifference J K a b := by
  funext i
  simp only [chainGradient, gradDifference, adjoint, Pi.sub_apply, Pi.add_apply,
    ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem sufficient_iff (q J tail gap uSq : ℝ) :
    sufficient q J tail gap uSq ↔ q^2 * errorSq uSq J tail < gap^2 := by
  unfold sufficient errorSq
  constructor <;> intro h <;> linarith

theorem realized_improvement (trained empTrain empCandidate candidate base b opt γ : ℝ)
    (ht : finiteDeviation trained empTrain γ) (ho : empTrain ≤ empCandidate+opt)
    (hc : finiteDeviation candidate empCandidate γ) (hb : candidate-base ≤ -b)
    (hp : opt+2*γ < b) : trained < base := by
  obtain ⟨_, hu⟩ := abs_le.mp ht
  obtain ⟨hl, _⟩ := abs_le.mp hc
  linarith

def empirical (totals counts : Vec n) := tokenMean totals counts
def nearOptimal (loss best ε : ℝ) := loss ≤ best+ε
def admissible (η K cSq radius : ℝ) :=
  0 ≤ η ∧ η ≤ 1 ∧ 0 ≤ K ∧ η*Real.sqrt cSq ≤ radius

theorem adjoint_identity (w : Mat v d) (x : Vec d) (a : Vec v) :
    dot (adjoint w a) x = dot a (mv w x) := by
  simp only [adjoint, dot, mv, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem difference_split (delta approx : Vec d) (η : ℝ) :
    delta - η • approx = (1-η) • delta + η • (delta-approx) := by
  funext j
  simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem error_decomposition (gap full truncated : Vec d) :
    gap-truncated = (gap-full)+(full-truncated) := by abel

theorem advantage (risk base slope β cSq η μ : ℝ) (hp : 0 ≤ η)
    (hl : slope ≤ -μ) (hu : risk ≤ descent base (η*slope) β (η^2*cSq)) :
    risk-base ≤ -benefit η μ β cSq := by
  unfold descent at hu
  unfold benefit
  linarith [mul_le_mul_of_nonneg_left hl hp]

end
end MixLoop
