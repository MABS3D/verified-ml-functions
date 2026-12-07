import Papers.MultiEpochSGD.Lean.MultiEpochSpectralShape
import Papers.MultiEpochSGD.Lean.MultiEpochSpectralProfiles
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology
namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)

/-- Coordinate probabilities sum to one in each finite problem, even as the dimension varies. -/
theorem sum_prob {d : ℕ} (dp : 0<d) : ∑ i∈range d,s.prob d i=1:=by
  obtain ⟨c,cp,norm⟩:=s.norm_bounds
  have E:0<s.norm d:=cp.trans_le (norm d dp).1
  unfold prob;rw [←mul_sum];unfold SpectralShape.norm at E ⊢
  exact inv_mul_cancel₀ (inv_pos.mp E).ne'

def magnitude (L : ℝ) (i : ℕ) := L/s.B (idx i)
def axisRisk (L η : ℝ) (d k n : ℕ) := ∑ i∈range d,(s.prob d i*s.magnitude L i/2)*
  survives (s.prob d i) (η*s.magnitude L i) (2*k) n
def axisOptimum (L : ℝ) (d k n : ℕ) := sInf ((fun η=>s.axisRisk L η d k n) '' Set.Ioc 0 (1/L))

theorem axis_source (L η : ℝ) (d k n : ℕ) : s.axisRisk L η d k n =
    ∑ i∈range d,(s.prob d i*s.magnitude L i/2)*(1-s.prob d i+s.prob d i*(1-η*s.magnitude L i)^(2*k))^n :=by
  apply sum_congr rfl;intro i _
  unfold survives hit;congr 2;ring
theorem axis_minimizer {L η : ℝ} (lp : 0<L) (h : η∈Set.Ioc 0 (1/L)) (d k n : ℕ) :
    s.axisRisk L (1/L) d k n ≤ s.axisRisk L η d k n :=by
  apply sum_le_sum;intro i hi
  have B:=s.b_pos (idx_one i)
  have ll:0 ≤ s.magnitude L i:=div_nonneg lp.le B.le
  have U:(1/L)*s.magnitude L i ≤ 1:=by
    change 1/L*(L/s.B (idx i)) ≤ 1
    rw [show 1/L*(L/s.B (idx i))=(s.B (idx i))⁻¹ by field_simp]
    exact (inv_le_one₀ B).mpr (s.b_one (idx_one _))
  have P:=s.prob_unit (mem_range.mp hi)
  exact mul_le_mul_of_nonneg_left (optimal_categorical P.1 P.2 ll h.2 U (2*k) n) (div_nonneg (mul_nonneg P.1 ll) (by norm_num))
theorem axis_value {L : ℝ} (lp : 0<L) (d k n : ℕ) :
    s.axisRisk L (1/L) d k n=(s.norm d*L/2)*s.risk d k n :=by
  unfold axisRisk risk catRisk;rw [mul_sum];apply sum_congr rfl;intro i _
  have B:=s.b_pos (idx_one i)
  have H:1/L*s.magnitude L i=(s.B (idx i))⁻¹:=by unfold magnitude;field_simp
  have W:s.prob d i*s.magnitude L i/2=(s.norm d*L/2)*wt (a:=a) i:=by
    unfold prob magnitude mass wt;rw [rpow_neg (idx_pos i).le];field_simp
  rw [H,W,mul_assoc]
  unfold survives hit2;rw [hit_compose]
theorem optimum_value {L : ℝ} (lp : 0<L) (d k n : ℕ) :
    s.axisOptimum L d k n=(s.norm d*L/2)*s.risk d k n :=by
  rw [←s.axis_value lp]
  have adm:(1/L)∈Set.Ioc 0 (1/L):=⟨one_div_pos.mpr lp,le_rfl⟩
  let A:=(fun η=>s.axisRisk L η d k n) '' Set.Ioc 0 (1/L)
  have mem:s.axisRisk L (1/L) d k n∈A:=⟨_,adm,rfl⟩
  have lower:∀ g∈A,s.axisRisk L (1/L) d k n ≤ g:=by rintro _ ⟨η,h,rfl⟩;exact s.axis_minimizer lp h d k n
  exact le_antisymm (csInf_le ⟨_,lower⟩ mem) (le_csInf ⟨_,mem⟩ lower)
theorem crossing_source {L : ℝ} (lp : 0<L) {d : ℕ} (dp : 0<d) (k n : ℕ) :
    firstMatch (s.axisOptimum L d 1) (s.axisOptimum L d k n)=s.crossing d k n :=by
  obtain ⟨c,cp,norm⟩:=s.norm_bounds
  have C:0<s.norm d*L/2:=by exact div_pos (mul_pos (cp.trans_le (norm d dp).1) lp) (by norm_num)
  let m:=s.crossing d k n;let z:=firstMatch (s.axisOptimum L d 1) (s.axisOptimum L d k n)
  have equiv (v) : s.axisOptimum L d 1 v ≤ s.axisOptimum L d k n ↔ s.risk d 1 v ≤ s.risk d k n:=by
    rw [s.optimum_value lp,s.optimum_value lp,mul_le_mul_iff_right₀ C]
  have E:∃ v,s.risk d 1 v ≤ s.risk d k n:=⟨k*n,cat_fresh (s.prob d) s.hit2 (wt (a:=a)) d k n (fun _=>s.prob_unit) (fun i _=>s.hit_unit i) (fun i _=>rpow_nonneg (idx_pos i).le _)⟩
  have H:∃ v,s.axisOptimum L d 1 v ≤ s.axisOptimum L d k n:=⟨m,(equiv m).mpr (match_spec E).1⟩
  apply le_antisymm
  · by_contra! h
    exact (not_lt_of_ge ((equiv m).mpr (match_spec E).1)) ((match_spec H).2 m h)
  · by_contra! h
    exact (not_lt_of_ge ((equiv z).mp (match_spec H).1)) ((match_spec E).2 z h)
end SpectralShape
end
end Recurrent.MultiEpoch
