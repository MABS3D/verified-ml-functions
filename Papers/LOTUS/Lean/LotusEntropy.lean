import Papers.LOTUS.Lean.Lotus
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.Jensen
/-! LOTUS v2, eq. (11). The conditioning latent can have any finite support.
Within a latent, w is the conditional law of the gold prefix and q its next-token kernel. -/
namespace Recurrent.Lotus
noncomputable section
open scoped BigOperators
variable {p t z : ℕ}
def conditionalMean (w : Vec p) (q : Mat p t) (j : Fin t) := ∑ i,w i*q i j
def fineH (w : Vec p) (q : Mat p t) := ∑ i,w i*(∑ j,Real.negMulLog (q i j))
def coarseH (w : Vec p) (q : Mat p t) := ∑ j,Real.negMulLog (conditionalMean w q j)
private def atomGap (w : Vec p) (q : Mat p t) (j : Fin t) :=
 Real.negMulLog (conditionalMean w q j) - ∑ i,w i*Real.negMulLog (q i j)

private theorem atom_nonneg (w : Vec p) (q : Mat p t) (hw : ∀ i,0≤w i)
 (hs : ∑ i,w i=1) (hq : ∀ i j,0≤q i j) (j : Fin t) : 0≤atomGap w q j := by
 apply sub_nonneg.mpr
 simpa [conditionalMean,smul_eq_mul] using Real.concaveOn_negMulLog.le_map_sum
  (t:=Finset.univ) (w:=w) (p:=fun i=>q i j) (fun i _=>hw i) hs (fun i _=>hq i j)

private theorem gap_sum (w : Vec p) (q : Mat p t) :
 coarseH w q - fineH w q = ∑ j,atomGap w q j := by
 simp only [coarseH,fineH,atomGap,Finset.sum_sub_distrib,Finset.mul_sum]
 rw [Finset.sum_comm (f:=fun i j=>w i*Real.negMulLog (q i j))]

theorem conditioning_reduces_entropy (w : Vec p) (q : Mat p t) (hw : ∀ i,0≤w i)
 (hs : ∑ i,w i=1) (hq : ∀ i j,0≤q i j) : fineH w q ≤ coarseH w q := by
 apply sub_nonneg.mp
 rw [gap_sum]
 exact Finset.sum_nonneg fun j _ => atom_nonneg w q hw hs hq j

theorem equality_iff_independent (w : Vec p) (q : Mat p t) (hw : ∀ i,0≤w i)
 (hs : ∑ i,w i=1) (hq : ∀ i j,0≤q i j) :
 fineH w q = coarseH w q ↔ ∀ i,w i≠0 → ∀ j,q i j=conditionalMean w q j := by
 have eqj (j : Fin t) : atomGap w q j=0 ↔ ∀ i,w i≠0 → q i j=conditionalMean w q j := by
  simpa [atomGap,sub_eq_zero,conditionalMean,smul_eq_mul] using
   Real.strictConcaveOn_negMulLog.map_sum_eq_iff' (t:=Finset.univ) (w:=w) (p:=fun i=>q i j)
    (fun i _=>hw i) hs (fun i _=>hq i j)
 constructor
 · intro h i hi j
   have e : ∑ j,atomGap w q j=0 := by rw [← gap_sum, h,sub_self]
   exact (eqj j).mp ((Finset.sum_eq_zero_iff_of_nonneg (fun j _=>atom_nonneg w q hw hs hq j)).mp e j (Finset.mem_univ _)) i hi
 · intro h
   apply sub_eq_zero.mp
   rw [← neg_sub, gap_sum]
   simp [(fun j=>(eqj j).mpr (fun i hi=>h i hi j))]

theorem latent_conditioning (u : Vec z) (w : Mat z p) (q : Fin z → Mat p t)
 (hu : ∀ a,0≤u a) (hw : ∀ a i,0≤w a i) (hs : ∀ a,∑ i,w a i=1) (hq : ∀ a i j,0≤q a i j) :
 ∑ a,u a*fineH (w a) (q a) ≤ ∑ a,u a*coarseH (w a) (q a) :=
 Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (conditioning_reduces_entropy _ _ (hw a) (hs a) (hq a)) (hu a)
theorem latent_equality_iff (u : Vec z) (w : Mat z p) (q : Fin z → Mat p t)
 (hu : ∀ a,0≤u a) (hw : ∀ a i,0≤w a i) (hs : ∀ a,∑ i,w a i=1) (hq : ∀ a i j,0≤q a i j) :
 (∑ a,u a*fineH (w a) (q a)) = (∑ a,u a*coarseH (w a) (q a)) ↔
 ∀ a,u a≠0 → ∀ i,w a i≠0 → ∀ j,q a i j=conditionalMean (w a) (q a) j := by
 constructor
 · intro h a ha
   apply (equality_iff_independent _ _ (hw a) (hs a) (hq a)).mp
   have e : ∑ b,u b*(coarseH (w b) (q b)-fineH (w b) (q b))=0 := by
    simp only [mul_sub,Finset.sum_sub_distrib,h,sub_self]
   have nz b := mul_nonneg (hu b) (sub_nonneg.mpr (conditioning_reduces_entropy _ _ (hw b) (hs b) (hq b)))
   have he := (Finset.sum_eq_zero_iff_of_nonneg fun b _=>nz b).mp e a (Finset.mem_univ _)
   exact (sub_eq_zero.mp ((mul_eq_zero.mp he).resolve_left ha)).symm
 · intro h
   apply Finset.sum_congr rfl
   intro a _
   by_cases ha : u a=0
   · simp [ha]
   · rw [(equality_iff_independent _ _ (hw a) (hs a) (hq a)).mpr (h a ha)]
end
end Recurrent.Lotus
