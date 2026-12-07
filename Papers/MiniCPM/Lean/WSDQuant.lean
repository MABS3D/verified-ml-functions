import Papers.MiniCPM.Lean.WSD
import Mathlib.Algebra.Order.Round
import Mathlib.LinearAlgebra.Matrix.PosDef
/-! MiniCPM v3 Appendix D. Signed 4-bit affine grid and the constrained Hessian correction.
`round` chooses the greater integer on an exact half-tie. -/
namespace Recurrent.WSD
noncomputable section
open scoped Matrix BigOperators
open Matrix
def scale4 (lo hi : ℝ) := (hi-lo)/15
def zero4 (lo hi : ℝ) := -lo/scale4 lo hi-8
def quant4 (lo hi x : ℝ) := round (x/scale4 lo hi+zero4 lo hi)
def dequant4 (lo hi : ℝ) (i : ℤ) := scale4 lo hi*((i:ℝ)-zero4 lo hi)
theorem scale4_pos {lo hi : ℝ} (h : lo<hi) : 0<scale4 lo hi := by unfold scale4;positivity
theorem grid_endpoints {lo hi : ℝ} (h : lo<hi) : quant4 lo hi lo = -8 ∧ quant4 lo hi hi=7 := by
 have hs := (scale4_pos h).ne'
 have l : lo/scale4 lo hi+zero4 lo hi = -8 := by unfold zero4;ring
 have r : hi/scale4 lo hi+zero4 lo hi=7 := by
  unfold zero4; field_simp [hs]; unfold scale4; ring
 norm_num [quant4,l,r,round_eq]
theorem grid_error {lo hi : ℝ} (h : lo<hi) (x : ℝ) :
 |x-dequant4 lo hi (quant4 lo hi x)|≤scale4 lo hi/2 := by
 have hp := scale4_pos h
 have he : x-dequant4 lo hi (quant4 lo hi x) =
  scale4 lo hi*((x/scale4 lo hi+zero4 lo hi)-(quant4 lo hi x:ℝ)) := by
   unfold dequant4;field_simp [hp.ne'];ring
 rw [he,abs_mul,abs_of_pos hp]
 simpa [quant4,div_eq_mul_inv] using mul_le_mul_of_nonneg_left (abs_sub_round (x/scale4 lo hi+zero4 lo hi)) hp.le

variable {n : ℕ}
def correction (K : Matrix (Fin n) (Fin n) ℝ) (q : Fin n) (e : ℝ) : Vec n :=
 (e/K q q) • (fun i=>K i q)
theorem correction_hits (K : Matrix (Fin n) (Fin n) ℝ) (q : Fin n) (e : ℝ) (hk : K q q≠0) :
 correction K q e q=e := by simp [correction,div_mul_cancel₀ _ hk]
theorem correction_minimal (H K : Matrix (Fin n) (Fin n) ℝ) (q : Fin n) (e : ℝ)
 (hs : H.transpose=H) (hinv : H*K=1) (hk : K q q≠0)
 (hps : ∀ v : Vec n,0≤v ⬝ᵥ (H *ᵥ v)) (y : Vec n) (hy : y q=e) :
 let d:=correction K q e
 d ⬝ᵥ (H *ᵥ d) ≤ y ⬝ᵥ (H *ᵥ y) := by
 let d:=correction K q e
 let v:=y-d
 have hv : v q=0 := by simp [v,d,hy,correction_hits _ _ _ hk]
 have hcol : H *ᵥ (fun i=>K i q) = Pi.single q (1:ℝ) := by
  funext j
  change (H*K) j q=_
  rw [hinv]
  simp [Matrix.one_apply,Pi.single_apply,eq_comm]
 have hd : H *ᵥ d=(e/K q q) • Pi.single q (1:ℝ) := by
  simp only [d,correction,Matrix.mulVec_smul,hcol]
 have cross : v ⬝ᵥ (H *ᵥ d)=0 := by rw [hd,dotProduct_smul, dotProduct_single,hv]; simp
 have other : d ⬝ᵥ (H *ᵥ v)=0 := by
  rw [dotProduct_mulVec,← Matrix.mulVec_transpose,hs,dotProduct_comm,cross]
 have sum : d+v=y := by dsimp [v];abel
 change d ⬝ᵥ (H *ᵥ d)≤_
 rw [← sum,Matrix.mulVec_add,add_dotProduct,dotProduct_add,dotProduct_add,cross,other]
 linarith [hps v]

/-- At fixed compute a multiplicative perturbation of parameters and tokens has opposite
log increments. At the stationary allocation no such perturbation can improve the fit. -/
theorem balanced_allocation_minimizes (A B a b t : ℝ) (ha : 0≤A) (hb : 0≤B)
 (hbalance : A*a=B*b) : A+B≤A*Real.exp (-a*t)+B*Real.exp (b*t) := by
 have h₁:=mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-a*t)) ha
 have h₂:=mul_le_mul_of_nonneg_left (Real.add_one_le_exp (b*t)) hb
 nlinarith [congrArg (fun x : ℝ => x*t) hbalance]

end
end Recurrent.WSD
