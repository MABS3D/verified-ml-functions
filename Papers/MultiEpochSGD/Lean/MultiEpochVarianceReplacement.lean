import Papers.MultiEpochSGD.Lean.MultiEpochActualSuffix
import Papers.MultiEpochSGD.Lean.MultiEpochInfluenceRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] {d n : ℕ}

def conditionalVariance (x : Fin n→Vec d) (u : J→Vec d) (η v : ℝ) (s : List (List (Fin n))) :=
  let c:=s.flatten.foldl (coeffStep x η) (coeffStart (0:Vec d))
  (v/2)*∑ l,∑ i,(u l ⬝ᵥ c.gain i)^2

theorem actual_noise_gram (x : Fin n→Vec d) (u : J→Vec d) (η v : ℝ) (s : List (List (Fin n)))
    (hs : ∀ t∈s,t.Nodup) (allRows : ∀ t∈s,∀ i : Fin n,i∈t) :
    let A:=fun i=>rowA η (x i)
    conditionalVariance x u η v s=(v*η^2/2)*noiseGram u x (fun i j=>chron A (suffixSchedule s i j).flatten) := by
  let A:=fun i=>rowA η (x i)
  let c:=s.flatten.foldl (coeffStep x η) (coeffStart (0:Vec d))
  have g (i) : c.gain i=η • ∑ j : Fin s.length,(chron A (suffixSchedule s i j).flatten).mulVec (x i) := by
    simpa [c,A,coeffStart] using gain_all_epochs x η s hs allRows (coeffStart (0:Vec d)) i
  change v/2*(∑ l,∑ i,(u l ⬝ᵥ c.gain i)^2)=(v*η^2/2)*_
  simp_rw [g,dotProduct_smul,dotProduct_sum,smul_eq_mul,mul_pow,←mul_sum]
  unfold noiseGram;ring

/-- The suffix-product proxy for a deterministic chronological sequence of reshuffles.
The row itself is left inside both integrands. This avoids treating it as independent
from suffix matrices formed by later visits to the same original data. -/
theorem variance_replacement (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (u : J→Vec d) (η D v : ℝ) (he : 0 ≤ η) (hv : 0 ≤ v)
    (stable : η*D^2 ≤ 2) (bound : ∀ w,venergy (x w) ≤ D^2) (s : List (List (Fin n)))
    (hs : ∀ t∈s,t.Nodup) (allRows : ∀ t∈s,∀ i : Fin n,i∈t) :
    let R:=intMat P (fun z=>rowA η (x z))
    let proxy:=fun (z : Fin n→Ω)=>(v*η^2/2)*noiseGram u (fun i=>x (z i))
      (fun i j=>R^(suffixSchedule s i j).flatten.length)
    |(∫ z,conditionalVariance (fun i=>x (z i)) u η v s ∂(batchLaw P n))-(∫ z,proxy z ∂(batchLaw P n))| ≤
      v*η^3*D^4*(∑ l,venergy (u l))*(s.length:ℝ)^3*n*sqrt n := by
  let A:=fun z=>rowA η (x z)
  let R:=intMat P A
  let X:=fun (z : Fin n→Ω) (i : Fin n)=>x (z i)
  let M:=fun (z : Fin n→Ω) (i : Fin n) (j : Fin s.length)=>chron (fun l=>A (z l)) (suffixSchedule s i j).flatten
  let B:=fun (i : Fin n) (j : Fin s.length)=>R^(suffixSchedule s i j).flatten.length
  let c:=v*η^2/2
  have C (z) : Contractive (A z):=row_contractive _ he ((mul_le_mul_of_nonneg_left (bound z) he).trans stable)
  have a:=bounded_rowA (bounded_feature m bound) η
  have cR : Contractive R:=int_contractive P a C
  have hx (i j) : BVar (fun z=>X z i j):=(bounded_feature m bound j).comp (measurable_pi_apply i)
  have hm (i j) : BMat (fun z=>M z i j):=chron_observable (fun l=>a.comp (measurable_pi_apply l)) _
  have cm (z i j) : Contractive (M z i j):=chron_contractive _ _ (fun l=>C (z l))
  let b:ℝ:=(s.length:ℝ)^2*n*η^2*D^4
  have exactB (i j) : (∫ z,frob2 (M z i j-B i j) ∂(batchLaw P n)) ≤ b:=
    actual_suffix_energy P x m η D he stable bound s hs i j
  have H:=expected_noise_diff (batchLaw P n) u X M (fun _=>B) hx hm
    (fun i j=>BMat.constant (B i j)) cm (fun _ i j=>pow_contractive cR _) D (fun z i=>bound (z i))
    (fun _ _=>b) exactB
  have root:sqrt b=(s.length:ℝ)*sqrt n*η*D^2:=by
    dsimp only [b];rw [show D^4=(D^2)^2 by ring]
    rw [sqrt_mul (by positivity),sqrt_mul (by positivity),sqrt_mul (by positivity),
      sqrt_sq (Nat.cast_nonneg _),sqrt_sq he,sqrt_sq (sq_nonneg _)]
  have cp:0 ≤ c:=by dsimp only [c];positivity
  have eq (z : Fin n→Ω) : conditionalVariance (X z) u η v s=c*noiseGram u (X z) (M z):=actual_noise_gram _ _ _ _ s hs allRows
  change |(∫ z,conditionalVariance (X z) u η v s ∂_)-(∫ z,c*noiseGram u (X z) B ∂(batchLaw P n))| ≤ _
  simp_rw [eq,integral_const_mul,←mul_sub,abs_mul,abs_of_nonneg cp]
  refine (mul_le_mul_of_nonneg_left H cp).trans_eq ?_
  simp only [root,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,c];ring
end
end Recurrent.MultiEpoch
