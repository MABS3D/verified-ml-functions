import Papers.MultiEpochSGD.Lean.MultiEpochOLSRiskLimit
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter WithLp
open scoped BigOperators Topology Matrix InnerProductSpace
variable {n d : ℕ}

theorem size_euclid (u : HSpace d) : vsize (ofLp u)=‖u‖:=by
  rw [vsize,venergy,←sqrt_sq (norm_nonneg u),EuclideanSpace.real_norm_sq_eq]
theorem fit_energy (X : Rows n d) (w : Vec d) (z : Vec n) {l S : ℝ} (np : 0<n) (lp : 0<l)
    (low : coercive X l) (zb : ∀ i,|z i| ≤ S) :
    venergy (fit X (X *ᵥ w+z)-w) ≤ S^2/l:=by
  let δ:=fit X (X *ᵥ w+z)-w
  let v:=X *ᵥ δ
  have full:=gram_unit X np lp low
  have eq:Xᵀ *ᵥ (v-z)=0:=by
    have H:=normal_matrix X (X *ᵥ w+z) full
    have V:v-z=X *ᵥ fit X (X *ᵥ w+z)-(X *ᵥ w+z):=by dsimp only [v,δ];rw [mulVec_sub,sub_sub]
    rw [V];exact H
  have ortho:δ ⬝ᵥ (Xᵀ *ᵥ (v-z))=0:=by rw [eq,dotProduct_zero]
  rw [dotProduct_transpose_mulVec] at ortho
  change (v-z) ⬝ᵥ v=0 at ortho
  rw [sub_dotProduct] at ortho
  have sqv : venergy v=z ⬝ᵥ v:=by simpa only [venergy,sq,dotProduct,sub_eq_zero] using ortho
  have W:vsize v ≤ vsize z:=by
    have C:(vsize v)^2 ≤ vsize z*vsize v:=by
      rw [show (vsize v)^2=venergy v from sq_sqrt (vpos _),sqv];exact (le_abs_self _).trans (dot_bound z v)
    by_cases h:vsize v=0
    · rw [h];exact sqrt_nonneg _
    · apply le_of_mul_le_mul_right (a:=vsize v) _ ((sqrt_nonneg _).lt_of_ne (Ne.symm h))
      simpa only [sq] using C
  have V:venergy v ≤ venergy z:=by simpa only [vsize,sq_sqrt (vpos _)] using pow_le_pow_left₀ (sqrt_nonneg _) W 2
  have Z:venergy z ≤ n*S^2:=by
    apply (sum_le_sum (s:=Finset.univ) (fun i _=>show (z i)^2 ≤ S^2 by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (zb i) 2)).trans_eq;simp
  have H: (n:ℝ)*l*venergy δ ≤ venergy v:=low δ
  have N:0<(n:ℝ):=by exact_mod_cast np
  apply (le_div_iff₀ lp).mpr;apply le_of_mul_le_mul_left (a:=(n:ℝ)) _ N
  nlinarith only [H.trans (V.trans Z)]

def endPoint (D : ℝ) (X : Rows n d) (y : Vec n) (s : ℕ→Equiv.Perm (Fin n)) (k : ℕ) : HSpace d:=
  Incremental.rawEpoch D (fun i=>toLp 2 (X i)) y s 0 k
def pathRisk (D : ℝ) (lam w : Vec d) (X : Rows n d) (z : Vec n) (s : ℕ→Equiv.Perm (Fin n)) (k : ℕ) :=
  testBias lam (ofLp (endPoint D X (X *ᵥ w+z) s k)-w)
def fitRisk (lam w : Vec d) (X : Rows n d) (z : Vec n) :=testBias lam (fit X (X *ᵥ w+z)-w)
def pathPower (D l : ℝ) (n : ℕ) := min (l/D^2) 1/(2*(n:ℝ)*((n:ℝ)+1)^2)
def labelCap (S l : ℝ):=S*(1+1/l)
def pathCap (D S l : ℝ) (n : ℕ) (w : Vec d) :=
  vsize w+labelCap S l+8*(n:ℝ)^2*(S/D+labelCap S l)
def popCap (lam : Vec d):=∑ j,|lam j|
def envelope (D S : ℝ) (n : ℕ) (lam w : Vec d) :=
  let B:=(2+8*(n:ℝ)^2)*S
  popCap lam*((vsize w+8*(n:ℝ)^2*(S/D)+B)^2+B^2)
theorem path_power_pos {D l : ℝ} (dp : 0<D) (lp : 0<l) {n : ℕ} (np : 0<n) : 0<pathPower D l n:=by
  have N:0<(n:ℝ):=by exact_mod_cast np
  unfold pathPower;exact div_pos (lt_min (div_pos lp (sq_pos_of_pos dp)) zero_lt_one) (by positivity)
theorem bias_abs (lam u : Vec d) : |testBias lam u| ≤ popCap lam/2*(vsize u)^2:=by
  have L (i) : |lam i| ≤ popCap lam:=single_le_sum (s:=Finset.univ) (fun j _=>abs_nonneg (lam j)) (mem_univ i)
  rw [testBias,abs_mul,abs_of_nonneg (by norm_num : (0:ℝ) ≤ 1/2),show (vsize u)^2=venergy u from sq_sqrt (vpos u)]
  have V:|(∑ j,lam j*(u j)^2)| ≤ popCap lam*venergy u:=by
    rw [venergy,mul_sum];apply (abs_sum_le_sum_abs _ _).trans
    apply sum_le_sum;intro j _;rw [abs_mul,abs_of_nonneg (sq_nonneg (u j))];exact mul_le_mul_of_nonneg_right (L j) (sq_nonneg _)
  nlinarith only [V]
theorem path_risk_control (D S l : ℝ) (np : 0<n) (dp : 0<D) (sp : 0 ≤ S) (lp : 0<l)
    (lam w : Vec d) (X : Rows n d) (z : Vec n) (low : coercive X l) (xb : ∀ i,vsize (X i) ≤ D) (zb : ∀ i,|z i| ≤ S)
    (s : ℕ→Equiv.Perm (Fin n)) (k : ℕ) :
    |pathRisk D lam w X z s k-fitRisk lam w X z| ≤ popCap lam/2*
      (pathCap D S l n w/((k:ℝ)+1)^pathPower D l n)*(pathCap D S l n w+2*labelCap S l) ∧
    |pathRisk D lam w X z s k| ≤ envelope D S n lam w*(1+l^(-2:ℝ)):=by
  let y:=X *ᵥ w+z
  let hat:HSpace d:=toLp 2 (fit X y)
  let truth:HSpace d:=toLp 2 w
  let last:=endPoint D X y s k
  let δ:=hat-truth
  let Z:=labelCap S l
  let B:=pathCap D S l n w
  let a:=pathPower D l n
  let h:=((k:ℝ)+1)^a
  have hp:1 ≤ h:=one_le_rpow (by linarith only [Nat.cast_nonneg k (α:=ℝ)]) (path_power_pos dp lp np).le
  have Zp:0 ≤ Z:=by dsimp only [Z,labelCap];positivity
  have V:‖δ‖ ≤ Z:=by
    have F:=fit_energy X w z np lp low zb
    have U:‖δ‖^2=venergy (fit X y-w):=by rw [←size_euclid δ];exact sq_sqrt (vpos _)
    have E:S^2/l ≤ Z^2:=by
      dsimp only [Z,labelCap];field_simp; nlinarith only [sq_nonneg (l*S),sq_nonneg S,mul_nonneg lp.le (sq_nonneg S)]
    apply (sq_le_sq₀ (norm_nonneg _) Zp).mp;rw [U];exact F.trans E
  have curv (v : HSpace d) : (n:ℝ)*(l/D^2)*‖v‖^2 ≤ ∑ i,⟪v,Incremental.normalized D (toLp 2 (X i))⟫_ℝ^2:=by
    simp only [Incremental.normalized,real_inner_smul_right,inner_row,mul_pow,←mul_sum]
    have H:=low (ofLp v)
    have U:‖v‖^2=venergy (ofLp v):=by rw [←size_euclid v];exact sq_sqrt (vpos _)
    rw [U];change (n:ℝ)*(l/D^2)*venergy (ofLp v) ≤ D⁻¹^2*(∑ i,(X i ⬝ᵥ ofLp v)^2)
    rw [show (n:ℝ)*(l/D^2)*venergy (ofLp v)=D⁻¹^2*((n:ℝ)*l*venergy (ofLp v)) by field_simp]
    exact mul_le_mul_of_nonneg_left H (sq_nonneg _)
  have xc i:‖toLp 2 (X i)‖ ≤ D:=by rw [←size_euclid];exact xb i
  have R:=Incremental.fitted_convergence dp (div_pos lp (sq_pos_of_pos dp)) (show 0 ≤ S/D+Z by positivity) np
    (fun i=>toLp 2 (X i)) y s 0 hat (fit_minimizes X y (gram_unit X np lp low)) xc (fun i=>by
      have E:y i=⟪truth,toLp 2 (X i)⟫_ℝ+z i:=by rw [inner_row];rfl
      rw [E];exact (Incremental.residual_bound dp (xc i) (zb i)).trans (add_le_add le_rfl V)) curv
  have hatB:‖hat‖ ≤ vsize w+Z:=by
    have H:=norm_sub_le hat truth
    have I:=norm_add_le (hat-truth) truth
    rw [sub_add_cancel,←size_euclid truth] at I
    change ‖hat‖ ≤ ‖δ‖+vsize w at I;linarith
  have BP:0 ≤ B:=by dsimp only [B,pathCap];have h:=sqrt_nonneg (venergy w);change 0 ≤ vsize w at h;positivity
  have L:‖last-hat‖ ≤ B/h:=by
    apply (R.1 k).trans;apply div_le_div_of_nonneg_right _ (zero_le_one.trans hp)
    rw [zero_sub,norm_neg];exact add_le_add hatB le_rfl
  have U:‖last-hat‖ ≤ B:=L.trans (div_le_self BP hp)
  have W:‖last-truth‖ ≤ B+Z:=by
    have T:=norm_add_le (last-hat) (hat-truth);rw [sub_add_sub_cancel] at T;exact T.trans (add_le_add U V)
  have C:0 ≤ popCap lam:=sum_nonneg (fun _ _=>abs_nonneg _)
  have sz (v w : HSpace d) : vsize (ofLp v-ofLp w)=‖v-w‖:=size_euclid (v-w)
  have I:=risk_lipschitz lam C (fun i=>single_le_sum (s:=Finset.univ) (fun j _=>abs_nonneg (lam j)) (mem_univ i))
    (ofLp last-ofLp truth) (ofLp hat-ofLp truth)
  rw [sub_sub_sub_cancel_right,sz,sz,sz] at I
  constructor
  · apply I.trans;apply mul_le_mul (mul_le_mul_of_nonneg_left L (by positivity)) _ (add_nonneg (norm_nonneg _) (norm_nonneg _)) (by positivity)
    change ‖last-truth‖+‖δ‖ ≤ B+2*Z;linarith
  · have J:=bias_abs lam (ofLp last-ofLp truth);rw [sz] at J
    apply J.trans;apply (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) W 2) (by positivity : 0 ≤ popCap lam/2)).trans
    let B':=(2+8*(n:ℝ)^2)*S
    let A':=vsize w+8*(n:ℝ)^2*(S/D)+B'
    have EQ:B+Z=A'+B'/l:=by dsimp only [B,Z,pathCap,labelCap,A',B'];ring
    rw [EQ];change popCap lam/2*(A'+B'/l)^2 ≤ popCap lam*(A'^2+B'^2)*(1+l^(-2:ℝ))
    have R2:l^(-2:ℝ)=l⁻¹^2:=by rw [rpow_neg lp.le,show (2:ℝ)=(2:ℕ) by norm_num,rpow_natCast,inv_pow]
    rw [R2];have H:(A'+B'/l)^2 ≤ 2*(A'^2+B'^2)*(1+l⁻¹^2):=by
      rw [div_eq_mul_inv];nlinarith only [sq_nonneg (A'-B'*l⁻¹),sq_nonneg (A'*l⁻¹),sq_nonneg B']
    nlinarith only [mul_le_mul_of_nonneg_left H C]
end
end Recurrent.MultiEpoch.OLS
