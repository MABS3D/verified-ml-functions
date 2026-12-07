import Papers.MultiEpochSGD.Lean.MultiEpochCategoricalComparison
import Mathlib.Analysis.PSeries
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

/-- B is the reciprocal of the normalized squared feature magnitude. The ratio
bound supplies one common envelope for powers and logarithmic powers. -/
structure SpectralShape (a q : ℝ) where
  B : ℝ→ℝ
  J : ℝ
  exponent : 1<q
  order : q ≤ a
  one : B 1=1
  mono : MonotoneOn B (Set.Ici 1)
  factor : 1 ≤ J
  ratio : ∀ {x y : ℝ},1 ≤ x→x ≤ y→B y ≤ J*(y/x)^(a-q)*B x

def idx (i : ℕ) : ℝ := ((i+1:ℕ):ℝ)
theorem idx_one (i : ℕ) : 1 ≤ idx i:=by unfold idx;exact_mod_cast (by omega : 1 ≤ i+1)
theorem idx_pos (i : ℕ) : 0 < idx i:=zero_lt_one.trans_le (idx_one i)

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
include s in
theorem ae : 1<a:=s.exponent.trans_le s.order
theorem b_one {x : ℝ} (h : 1 ≤ x) : 1 ≤ s.B x:=s.one ▸ s.mono (by simp) h h
theorem b_pos {x : ℝ} (h : 1 ≤ x) : 0<s.B x:=zero_lt_one.trans_le (s.b_one h)
def mass (i : ℕ) := s.B (idx i)/(idx i)^a
def norm (d : ℕ) := (∑ i∈range d,s.mass i)⁻¹
def prob (d i : ℕ) := s.norm d*s.mass i
def hit2 (i : ℕ) := hit (s.B (idx i))⁻¹ 2
def wt (i : ℕ) := (idx i)^(-a)
def risk (d k n : ℕ) := catRisk (s.prob d) s.hit2 (wt (a:=a)) d k n
def crossing (d k n : ℕ) := firstMatch (s.risk d 1) (s.risk d k n)
theorem mass_pos (i : ℕ) : 0<s.mass i:=div_pos (s.b_pos (idx_one _)) (rpow_pos_of_pos (idx_pos i) _)
theorem mass_le (i : ℕ) : s.mass i ≤ s.J*(idx i)^(-q):=by
  have H:=s.ratio (x:=1) le_rfl (idx_one i)
  rw [div_one,s.one,mul_one,rpow_sub (idx_pos i)] at H
  unfold mass
  rw [div_le_iff₀ (rpow_pos_of_pos (idx_pos i) _),rpow_neg (idx_pos i).le]
  exact H.trans_eq (by ring)
theorem norm_bounds : ∃ c>0,∀ d>0,c ≤ s.norm d ∧ s.norm d ≤ 1:=by
  have summ:Summable (fun i : ℕ=>(idx i)^(-q)):=by
    simp only [idx];exact ((summable_nat_add_iff 1).2 ((Real.summable_nat_rpow).mpr (by linarith only [s.exponent] : -q < -1)))
  let C:=1+s.J*(∑' i : ℕ,(idx i)^(-q))
  have Jp:0 ≤ s.J:=zero_le_one.trans s.factor
  have V:0 ≤ ∑' i : ℕ,(idx i)^(-q):=tsum_nonneg fun i=>rpow_nonneg (idx_pos i).le _
  have Cp:0<C:=by dsimp only [C];linarith only [mul_nonneg Jp V]
  refine ⟨C⁻¹,inv_pos.mpr Cp,fun d dp=>?_⟩
  let S:=∑ i∈range d,s.mass i
  have one:1 ≤ S:=by
    have H:=single_le_sum (s:=range d) (fun i _=>(s.mass_pos i).le) (mem_range.mpr dp)
    have E:s.mass 0=1:=by simp [mass,idx,s.one]
    exact E ▸ H
  have H:=sum_le_sum (s:=range d) (fun i _=>s.mass_le i)
  rw [←mul_sum] at H
  have E: S ≤ C:=H.trans ((mul_le_mul_of_nonneg_left (summ.sum_le_tsum (range d) (fun i _=>rpow_nonneg (idx_pos i).le _)) Jp).trans (by dsimp only [C];linarith))
  exact ⟨inv_anti₀ (zero_lt_one.trans_le one) E,(inv_le_one₀ (zero_lt_one.trans_le one)).mpr one⟩
theorem prob_unit {d i : ℕ} (hi : i<d) : s.prob d i∈Set.Icc (0:ℝ) 1:=by
  have H:=single_le_sum (s:=range d) (fun j _=>(s.mass_pos j).le) (mem_range.mpr hi)
  have S:0<∑ j∈range d,s.mass j:=(s.mass_pos i).trans_le H
  change 0 ≤ (∑ j∈range d,s.mass j)⁻¹*s.mass i ∧ (∑ j∈range d,s.mass j)⁻¹*s.mass i ≤ 1
  rw [show (∑ j∈range d,s.mass j)⁻¹*s.mass i=s.mass i/(∑ j∈range d,s.mass j) by ring]
  exact ⟨div_nonneg (s.mass_pos i).le S.le,(div_le_one S).mpr H⟩
theorem hit_unit (i : ℕ) : s.hit2 i∈Set.Icc (0:ℝ) 1:=hit_in_unit ⟨inv_nonneg.mpr (s.b_pos (idx_one i)).le,(inv_le_one₀ (s.b_pos (idx_one i))).mpr (s.b_one (idx_one i))⟩ 2
theorem hit_range (i : ℕ) : (s.B (idx i))⁻¹ ≤ s.hit2 i ∧ s.hit2 i ≤ 2*(s.B (idx i))⁻¹:=by
  have H:0 ≤ (s.B (idx i))⁻¹:=inv_nonneg.mpr (s.b_pos (idx_one i)).le
  have U:(s.B (idx i))⁻¹ ≤ 1:=(inv_le_one₀ (s.b_pos (idx_one i))).mpr (s.b_one (idx_one i))
  dsimp only [hit2,hit];constructor <;> nlinarith only [mul_nonneg H (sub_nonneg.mpr U),sq_nonneg ((s.B (idx i))⁻¹)]
theorem exposure (d i : ℕ) (np : 0 ≤ s.norm d) :
    s.norm d/(idx i)^a ≤ s.prob d i*s.hit2 i ∧ s.prob d i*s.hit2 i ≤ 2*s.norm d/(idx i)^a :=by
  have P:0 ≤ s.prob d i:=mul_nonneg np (s.mass_pos i).le
  obtain ⟨h,j⟩:=s.hit_range i
  have B:=s.b_pos (idx_one i)
  constructor
  · apply le_trans _ (mul_le_mul_of_nonneg_left h P);dsimp only [prob,mass];field_simp;ring_nf;exact le_rfl
  · apply (mul_le_mul_of_nonneg_left j P).trans;dsimp only [prob,mass];field_simp;ring_nf;exact le_rfl
end SpectralShape
end
end Recurrent.MultiEpoch
