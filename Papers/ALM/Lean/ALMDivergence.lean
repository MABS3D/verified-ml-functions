import Papers.ALM.Lean.ALM
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Order.WithBot
/-! ALM v4 appendix: grouping outcomes contracts every convex f-divergence.
Endpoint support failures in the binary KL are represented by +∞. -/
namespace Recurrent.ALM
noncomputable section
open scoped BigOperators
def fcell (g : ℝ→ℝ) (p q : ℝ) := q*g (p/q)
theorem group_contract {n} (p q : Vec n) (s : Finset (Fin n)) (g : ℝ→ℝ)
 (hg : ConvexOn ℝ (Set.Ici 0) g) (hp : ∀ i∈s,0≤p i) (hq : ∀ i∈s,0<q i)
 (ht : 0<∑ i∈s,q i) :
 fcell g (∑ i∈s,p i) (∑ i∈s,q i) ≤ ∑ i∈s,fcell g (p i) (q i) := by
 let Q:=∑ i∈s,q i
 have hQ : 0<Q:=ht
 have hw : ∑ i∈s,q i/Q=1 := by rw [← Finset.sum_div];exact div_self hQ.ne'
 have mix : ∑ i∈s,(q i/Q)*(p i/q i)=(∑ i∈s,p i)/Q := by
  rw [Finset.sum_div];apply Finset.sum_congr rfl
  intro i hi;field_simp [(hq i hi).ne']
 have cost : ∑ i∈s,(q i/Q)*g (p i/q i) = (∑ i∈s,fcell g (p i) (q i))/Q := by
  rw [Finset.sum_div];apply Finset.sum_congr rfl
  intro i _;unfold fcell;ring
 have h:=hg.map_sum_le (w:=fun i=>q i/Q) (p:=fun i=>p i/q i)
   (fun i hi=>div_nonneg (hq i hi).le hQ.le) hw (fun i hi=>div_nonneg (hp i hi) (hq i hi).le)
 simp only [smul_eq_mul,mix,cost] at h
 exact (mul_comm _ _).trans_le ((le_div_iff₀ hQ).mp h)

def extendedCell (p q : ℝ) : WithTop ℝ := if p=0 then 0 else if q=0 then ⊤ else (cell p q:ℝ)
def extendedBinary (p q : ℝ) := extendedCell p q+extendedCell (1-p) (1-q)
theorem binary_missing_support {p q : ℝ} (h : (p≠0 ∧ q=0) ∨ (p≠1 ∧ q=1)) :
 extendedBinary p q=⊤ := by
 rcases h with ⟨hp,rfl⟩|⟨hp,rfl⟩
 · simp [extendedBinary,extendedCell,hp]
 · simp [extendedBinary,extendedCell,sub_ne_zero.mpr hp.symm]
theorem binary_common_zero : extendedBinary 0 0=0 := by simp [extendedBinary,extendedCell,cell]
theorem binary_common_one : extendedBinary 1 1=0 := by simp [extendedBinary,extendedCell,cell]
end
end Recurrent.ALM
