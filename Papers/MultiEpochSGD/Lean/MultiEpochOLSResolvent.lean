import Papers.MultiEpochSGD.Lean.MultiEpochGramFloor
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators Topology Matrix
variable {n d : ℕ}

def empirical (X : Rows n d) : Sq d:=(n:ℝ)⁻¹ • gram X
def inverseEmp (X : Rows n d) : Sq d:=(n:ℝ) • (gram X)⁻¹
def coercive (X : Rows n d) (l : ℝ) := ∀ u,(n:ℝ)*l*venergy u ≤ ∑ i,(X i ⬝ᵥ u)^2
def traceScore (lam : Vec d) (X : Rows n d) := ∑ j,lam j*inverseEmp X j j
theorem gram_form (X : Rows n d) (u : Vec d) : u ⬝ᵥ (gram X *ᵥ u)=∑ i,(X i ⬝ᵥ u)^2:=by
  rw [gram,←mulVec_mulVec,dotProduct_transpose_mulVec];simp only [dotProduct,sq];rfl
theorem venergy_eq_zero {u : Vec d} : venergy u=0 ↔ u=0:=by
  simpa only [venergy,sq,dotProduct] using (dotProduct_self_eq_zero (v:=u))
theorem gram_unit (X : Rows n d) {l : ℝ} (np : 0<n) (lp : 0<l) (low : coercive X l) : IsUnit (gram X).det:=by
  apply isUnit_iff_ne_zero.mpr;intro z
  obtain ⟨u,nz,kill⟩:=(Matrix.exists_mulVec_eq_zero_iff (M:=gram X)).mpr z
  have H:=low u;rw [←gram_form,kill,dotProduct_zero] at H
  exact (not_lt_of_ge H) (mul_pos (mul_pos (by exact_mod_cast np) lp) ((vpos u).lt_of_ne (Ne.symm (fun E=>nz (venergy_eq_zero.mp E)))))
theorem col_cancel (X : Rows n d) (full : IsUnit (gram X).det) (j : Fin d) :
    gram X *ᵥ (fun i=>inverseEmp X i j)=(n:ℝ) • coordUnit j:=by
  funext i;have V:=congrFun (congrFun (Matrix.mul_nonsing_inv (gram X) full) i) j
  change (∑ k,gram X i k*((n:ℝ)*((gram X)⁻¹ k j)))=_;simp_rw [mul_left_comm _ (n:ℝ),←mul_sum]
  change (n:ℝ)*((gram X*(gram X)⁻¹) i j)=_;rw [V];simp [coordUnit,Matrix.one_apply,Pi.single_apply,eq_comm]
theorem col_bound (X : Rows n d) {l : ℝ} (np : 0<n) (lp : 0<l) (low : coercive X l) (j : Fin d) :
    vsize (fun i=>inverseEmp X i j) ≤ 1/l:=by
  let c:=fun i=>inverseEmp X i j
  have N:0<(n:ℝ):=by exact_mod_cast np
  have H:=low c;rw [←gram_form,col_cancel X (gram_unit X np lp low),dotProduct_smul] at H
  have D:c ⬝ᵥ coordUnit j=c j:=by simp [dotProduct,coordUnit,Pi.single_apply,mul_ite]
  rw [D,smul_eq_mul] at H
  have V:l*venergy c ≤ c j:=by apply le_of_mul_le_mul_left (a:=(n:ℝ)) _ N;linarith only [H]
  have C:|c j| ≤ vsize c:=by rw [←sqrt_sq_eq_abs];exact sqrt_le_sqrt (single_le_sum (s:=Finset.univ) (f:=fun i=>(c i)^2) (fun i _=>sq_nonneg _) (mem_univ j))
  have Q:=V.trans ((le_abs_self _).trans C)
  have S:(vsize c)^2=venergy c:=sq_sqrt (vpos _)
  rw [←S] at Q
  by_cases z:vsize c=0
  · change vsize c ≤ _;rw [z];positivity
  · have vp:0<vsize c:=(sqrt_nonneg _).lt_of_ne (Ne.symm z)
    apply (le_div_iff₀ lp).mpr
    apply le_of_mul_le_mul_right (a:=vsize c) _ vp
    nlinarith only [Q]
theorem trace_bound (lam : Vec d) (X : Rows n d) {l : ℝ} (np : 0<n) (lp : 0<l) (low : coercive X l) :
    |traceScore lam X-d| ≤ d*fsize (diagonal lam-empirical X)/l:=by
  let B:=inverseEmp X;let F:=diagonal lam-empirical X
  have N:0<(n:ℝ):=by exact_mod_cast np
  have full:=gram_unit X np lp low
  have prod:empirical X*B=1:=by dsimp only [B,empirical,inverseEmp];rw [Matrix.smul_mul,Matrix.mul_smul,Matrix.mul_nonsing_inv _ full,smul_smul,inv_mul_cancel₀ N.ne',one_smul]
  have E j : (F*B) j j=lam j*B j j-1:=by dsimp only [F];rw [Matrix.sub_mul,prod];simp [Matrix.diagonal_mul]
  have W:traceScore lam X-d=∑ j,(F*B) j j:=by simp_rw [E];simp [traceScore,B,sum_sub_distrib]
  have V j : |(F*B) j j| ≤ fsize F/l:=by
    let row:=F j;let c:=fun i=>B i j
    have H:vsize row ≤ fsize F:=by
      unfold vsize fsize;apply sqrt_le_sqrt
      rw [←frob_transpose F]
      exact single_le_sum (s:=Finset.univ) (f:=fun i=>venergy (F i)) (fun k _=>vpos _) (mem_univ j)
    have C:vsize c ≤ 1/l:=col_bound X np lp low j
    apply (dot_bound row c).trans
    exact (mul_le_mul H C (sqrt_nonneg _) (sqrt_nonneg _)).trans_eq (by ring)
  rw [W];apply (abs_sum_le_sum_abs _ _).trans ((sum_le_sum (fun j _=>V j)).trans_eq ?_)
  simp;ring
theorem young_trace (lam : Vec d) (X : Rows n d) {l a : ℝ} (np : 0<n) (lp : 0<l) (low : coercive X l) (ap : 0<a) :
    |traceScore lam X-d| ≤ d/2*(a*frob2 (diagonal lam-empirical X)+l^(-2:ℝ)/a):=by
  have T:=trace_bound lam X np lp low
  let F:=fsize (diagonal lam-empirical X)
  have S:F^2=frob2 (diagonal lam-empirical X):=sq_sqrt (frob_pos _)
  have R:l^(-2:ℝ)=1/l^2:=by rw [rpow_neg lp.le,show (2:ℝ)=(2:ℕ) by norm_num,rpow_natCast,one_div]
  rw [←S,R]
  have V:2*F/l ≤ a*F^2+1/l^2/a:=by
    have H:=sq_nonneg (a*F*l-1)
    field_simp [lp.ne',ap.ne'];nlinarith only [H]
  apply T.trans;change (d:ℝ)*F/l ≤ _
  rw [show (d:ℝ)*F/l=d/2*(2*F/l) by ring]
  exact mul_le_mul_of_nonneg_left V (by positivity)
end
end Recurrent.MultiEpoch.OLS
