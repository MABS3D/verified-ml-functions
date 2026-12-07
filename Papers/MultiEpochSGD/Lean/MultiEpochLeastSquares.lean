import Papers.MultiEpochSGD.Lean.MultiEpochHarmonicERM
namespace Recurrent.MultiEpoch.Incremental
noncomputable section
open Real Finset Filter
open scoped BigOperators InnerProductSpace Topology
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {n : ℕ}

def loss (x : Fin n→E) (y : Fin n→ℝ) (w : E) := (∑ i,(⟪w,x i⟫_ℝ-y i)^2)/2
def normal (x : Fin n→E) (y : Fin n→ℝ) (w : E) := ∑ i,(⟪w,x i⟫_ℝ-y i) • x i
theorem loss_expand (x : Fin n→E) (y : Fin n→ℝ) (w v : E) :
    loss x y (w+v)=loss x y w+⟪v,normal x y w⟫_ℝ+(∑ i,⟪v,x i⟫_ℝ^2)/2:=by
  simp only [loss,normal,inner_sum,real_inner_smul_right,inner_add_left]
  rw [show (∑ i,(⟪w,x i⟫_ℝ+⟪v,x i⟫_ℝ-y i)^2)=
    (∑ i,(⟪w,x i⟫_ℝ-y i)^2)+2*(∑ i,(⟪w,x i⟫_ℝ-y i)*⟪v,x i⟫_ℝ)+∑ i,⟪v,x i⟫_ℝ^2 by
      rw [mul_sum,←sum_add_distrib,←sum_add_distrib];apply sum_congr rfl;intro i _;ring]
  ring

theorem normal_iff_minimizes (x : Fin n→E) (y : Fin n→ℝ) (w : E) :
    normal x y w=0 ↔ ∀ z,loss x y w ≤ loss x y z:=by
  constructor
  · intro hn z;have V:=loss_expand x y w (z-w);rw [add_sub_cancel,hn,inner_zero_right,add_zero] at V
    rw [V];apply le_add_of_nonneg_right;exact div_nonneg (sum_nonneg fun _ _=>sq_nonneg _) (by norm_num)
  · intro h
    let p:=normal x y w
    let B:=‖p‖^2
    let A:=∑ i,⟪p,x i⟫_ℝ^2
    have Ap:0 ≤ A:=sum_nonneg fun _ _=>sq_nonneg _
    have den:0<A+1:=by linarith
    let t:ℝ:= -B/(A+1)
    have V:=h (w+t • p);rw [loss_expand] at V
    simp only [real_inner_smul_left,mul_pow,←mul_sum] at V
    change loss x y w ≤ loss x y w+t*⟪p,p⟫_ℝ+t^2*A/2 at V
    rw [real_inner_self_eq_norm_sq] at V
    have F:0 ≤ 2*t*B+t^2*A:=by dsimp only [B] at *;linarith
    change 0 ≤ 2*(-B/(A+1))*B+(-B/(A+1))^2*A at F
    field_simp [den.ne'] at F
    by_contra Z;have Bp:0<B:=sq_pos_of_pos (norm_pos_iff.mpr Z)
    nlinarith only [F,mul_nonneg Ap (sq_nonneg B),sq_pos_of_pos Bp]

def normalized (D : ℝ) (x : E) := D⁻¹ • x
def residual (D : ℝ) (x w : E) (y : ℝ) := ((y-⟪w,x⟫_ℝ)/D^2) • x
def rawRow (x : E) (y η : ℝ) (w : E) := w-(η*(⟪w,x⟫_ℝ-y)) • x
theorem normalized_step (D : ℝ) (x w v : E) (y h : ℝ) :
    rawRow x y (h/D^2) (v+w)-w=linearRow (normalized D x) v h+h • residual D x w y:=by
  simp only [rawRow,linearRow,normalized,residual,inner_add_left,real_inner_smul_right,smul_smul,div_eq_mul_inv]
  module

theorem residual_sum (x : Fin n→E) (y : Fin n→ℝ) (w : E) (D : ℝ) (hn : normal x y w=0) :
    ∑ i,residual D (x i) w (y i)=0:=by
  have E1 (i) : residual D (x i) w (y i)=(-(D^2)⁻¹) • ((⟪w,x i⟫_ℝ-y i) • x i):=by
    rw [residual,smul_smul];congr 1;ring
  simp_rw [E1];rw [←smul_sum,←normal,hn,smul_zero]
theorem normalized_bound {D : ℝ} (dp : 0<D) {x : E} (xb : ‖x‖ ≤ D) : ‖normalized D x‖ ≤ 1:=by
  rw [normalized,norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr dp)]
  calc D⁻¹*‖x‖ ≤ D⁻¹*D:=mul_le_mul_of_nonneg_left xb (inv_nonneg.mpr dp.le)
       _ = 1:=inv_mul_cancel₀ dp.ne'
theorem residual_bound {D S : ℝ} (dp : 0<D) {x w truth : E} {z : ℝ} (xb : ‖x‖ ≤ D) (zb : |z| ≤ S) :
    ‖residual D x w (⟪truth,x⟫_ℝ+z)‖ ≤ S/D+‖w-truth‖:=by
  have V:|⟪truth,x⟫_ℝ+z-⟪w,x⟫_ℝ| ≤ S+‖w-truth‖*D:=by
    rw [show ⟪truth,x⟫_ℝ+z-⟪w,x⟫_ℝ=z-⟪w-truth,x⟫_ℝ by rw [inner_sub_left];ring]
    exact (abs_sub ..).trans (add_le_add zb ((abs_real_inner_le_norm (w-truth) x).trans (mul_le_mul_of_nonneg_left xb (norm_nonneg _))))
  rw [residual,norm_smul,Real.norm_eq_abs,abs_div,abs_of_pos (sq_pos_of_pos dp)]
  have Sp:0 ≤ S:=(abs_nonneg z).trans zb
  apply (mul_le_mul (div_le_div_of_nonneg_right V (sq_nonneg D)) xb (norm_nonneg _) (by positivity)).trans_eq
  field_simp
def rawWalk (x : ℕ→E) (y h : ℕ→ℝ) (w : E) : ℕ→E
  | 0=>w
  | j+1=>rawRow (x j) (y j) (h j) (rawWalk x y h w j)
def rawEpoch (D : ℝ) (x : Fin n→E) (y : Fin n→ℝ) (s : ℕ→Equiv.Perm (Fin n)) (u : E) : ℕ→E
  | 0=>u
  | k+1=>rawWalk (readRow x (s k)) (readRow y (s k)) (fun j=>rate k n j/D^2) (rawEpoch D x y s u k) n

theorem centered_trajectory (D : ℝ) (x : Fin n→E) (y : Fin n→ℝ) (s : ℕ→Equiv.Perm (Fin n)) (start hat : E) (k : ℕ) :
    rawEpoch D x y s start k-hat=epochError (fun i=>normalized D (x i)) (fun i=>residual D (x i) hat (y i)) s (start-hat) k:=by
  induction k with
  | zero=>rfl
  | succ k ih=>
    let X:=readRow x (s k);let Y:=readRow y (s k)
    let w:=rawEpoch D x y s start k
    let H:=rate k n
    have eq (j) (hj : j ≤ n) : rawWalk X Y (fun i=>H i/D^2) w j-hat=
        walk (readRow (fun i=>normalized D (x i)) (s k)) (readRow (fun i=>residual D (x i) hat (y i)) (s k)) H (w-hat) j:=by
      induction j with
      | zero=>rfl
      | succ j ind=>
        have lt:j<n:=by omega
        let v:=rawWalk X Y (fun i=>H i/D^2) w j
        rw [rawWalk,walk,←ind (by omega)]
        change rawRow (X j) (Y j) (H j/D^2) v-hat=_
        have Z:=normalized_step D (X j) hat (v-hat) (Y j) (H j)
        rw [sub_add_cancel] at Z
        simpa only [X,Y,readRow,dif_pos lt] using Z
    change rawWalk X Y _ w n-hat=walk _ _ _ _ n
    rw [←ih];exact eq n le_rfl

/-- Exact iterates of the raw unscaled SGD iteration on arbitrary shuffles. -/
theorem fitted_convergence {D μ G : ℝ} (dp : 0<D) (mp : 0<μ) (gp : 0 ≤ G) (np : 0<n)
    (x : Fin n→E) (y : Fin n→ℝ) (s : ℕ→Equiv.Perm (Fin n)) (start hat : E)
    (ols : ∀ w,loss x y hat ≤ loss x y w) (cap : ∀ i,‖x i‖ ≤ D)
    (res : ∀ i,‖residual D (x i) hat (y i)‖ ≤ G)
    (curv : ∀ u,(n:ℝ)*μ*‖u‖^2 ≤ ∑ i,⟪u,normalized D (x i)⟫_ℝ^2) :
    (∀ k,‖rawEpoch D x y s start k-hat‖ ≤ (‖start-hat‖+8*(n:ℝ)^2*G)/((k:ℝ)+1)^(min μ 1/(2*(n:ℝ)*((n:ℝ)+1)^2))) ∧
    Tendsto (rawEpoch D x y s start) atTop (𝓝 hat):=by
  have R:=empirical_convergence np (fun i=>normalized D (x i)) (fun i=>residual D (x i) hat (y i)) s (start-hat) mp gp
    (fun i=>normalized_bound dp (cap i)) res (residual_sum x y hat D ((normal_iff_minimizes x y hat).mpr ols)) curv
  refine ⟨fun k=>by rw [centered_trajectory];exact R.1 k,?_⟩
  have E1:Tendsto (fun k=>rawEpoch D x y s start k-hat) atTop (𝓝 0):=R.2.2.congr (fun k=>(centered_trajectory D x y s start hat k).symm)
  simpa only [zero_add,sub_add_cancel] using E1.add_const hat
end
end Recurrent.MultiEpoch.Incremental
