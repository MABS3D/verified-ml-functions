import Papers.MultiEpochSGD.Lean.MultiEpochChung
namespace Recurrent.MultiEpoch.Incremental
noncomputable section
open Real Finset Filter
open scoped BigOperators InnerProductSpace Topology
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Variables are normalized by the feature radius. The forcing at an OLS
solution is the signed residual times the feature, divided by D². -/
def linearRow (x u : E) (h : ℝ) : E:=u-(h*⟪u,x⟫_ℝ) • x
def walk (x g : ℕ→E) (h : ℕ→ℝ) (u : E) : ℕ→E
  | 0=>u
  | i+1=>linearRow (x i) (walk x g h u i) (h i)+h i • g i
theorem linear_add (x u v : E) (h : ℝ) : linearRow x (u+v) h=linearRow x u h+linearRow x v h:=by
  simp only [linearRow,inner_add_left,mul_add,add_smul];abel
theorem walk_split (x g : ℕ→E) (h : ℕ→ℝ) (u : E) (i : ℕ) :
    walk x g h u i=walk x (fun _=>0) h u i+walk x g h 0 i:=by
  induction i with
  | zero=>simp [walk]
  | succ i ih=>rw [walk,ih,linear_add,walk,walk,smul_zero,add_zero,add_assoc]
theorem linear_dissipation {x u : E} {h : ℝ} (hh : 0 ≤ h) (h1 : h ≤ 1) (xb : ‖x‖ ≤ 1) :
    ‖linearRow x u h‖^2 ≤ ‖u‖^2-h*⟪u,x⟫_ℝ^2 :=by
  have B:h*‖x‖^2 ≤ 1:=mul_le_one₀ h1 (sq_nonneg _) (by nlinarith only [sq_le_sq₀ (norm_nonneg x) zero_le_one |>.2 xb])
  have W:=mul_le_mul_of_nonneg_left B (mul_nonneg hh (sq_nonneg ⟪u,x⟫_ℝ))
  rw [linearRow,norm_sub_sq_real,real_inner_smul_right,norm_smul,Real.norm_eq_abs,mul_pow,sq_abs]
  nlinarith only [W]
theorem linear_contraction {x u : E} {h : ℝ} (hh : 0 ≤ h) (h1 : h ≤ 1) (xb : ‖x‖ ≤ 1) :
    ‖linearRow x u h‖ ≤ ‖u‖:=(sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
      ((linear_dissipation (u:=u) hh h1 xb).trans (sub_le_self _ (mul_nonneg hh (sq_nonneg _))))

def energySeen (x : ℕ→E) (h : ℕ→ℝ) (u : E) (n : ℕ) :=
  ∑ j∈range n,⟪walk x (fun _=>0) h u j,x j⟫_ℝ^2
theorem energySeen_pos (x : ℕ→E) (h : ℕ→ℝ) (u : E) (n : ℕ) : 0 ≤ energySeen x h u n := sum_nonneg fun _ _=>sq_nonneg _
theorem energySeen_each (x : ℕ→E) (h : ℕ→ℝ) (u : E) {j n : ℕ} (hj : j<n) :
    |⟪walk x (fun _=>0) h u j,x j⟫_ℝ| ≤ √(energySeen x h u n):=by
  rw [←sqrt_sq_eq_abs]
  exact sqrt_le_sqrt (single_le_sum (fun i (_ : i∈range n)=>sq_nonneg ⟪walk x (fun _=>0) h u i,x i⟫_ℝ) (mem_range.mpr hj))
theorem epoch_dissipation (x : ℕ→E) (h : ℕ→ℝ) (u : E) (n : ℕ) (l : ℝ)
    (bounds : ∀ j<n,0 ≤ h j ∧ h j ≤ 1 ∧ ‖x j‖ ≤ 1 ∧ l ≤ h j) :
    ‖walk x (fun _=>0) h u n‖^2 ≤ ‖u‖^2-l*energySeen x h u n:=by
  induction n with
  | zero=>simp [walk,energySeen]
  | succ n ih=>
    obtain ⟨hp,hu,xb,lo⟩:=bounds n (Nat.lt_succ_self _)
    have S:=linear_dissipation (u:=walk x (fun _=>0) h u n) hp hu xb
    have I:=ih (fun j hj=>bounds j (Nat.lt_succ_of_lt hj))
    rw [walk,smul_zero,add_zero,energySeen,sum_range_succ];change _ ≤ ‖u‖^2-l*(energySeen x h u n+_)
    nlinarith only [S,I,mul_le_mul_of_nonneg_right lo (sq_nonneg ⟪walk x (fun _=>0) h u n,x n⟫_ℝ)]
theorem frozen_motion (x : ℕ→E) (h : ℕ→ℝ) (u : E) (n : ℕ)
    (bounds : ∀ j<n,0 ≤ h j ∧ h j ≤ 1 ∧ ‖x j‖ ≤ 1) :
    ∀ j ≤ n,‖walk x (fun _=>0) h u j-u‖ ≤ j*√(energySeen x h u n):=by
  intro j;induction j with
  | zero=>simp [walk]
  | succ j ih=>
    intro hj;have lt:j<n:=by omega
    obtain ⟨hp,hu,xb⟩:=bounds j lt
    let w:=walk x (fun _=>0) h u j
    let R:=√(energySeen x h u n)
    have r:|⟪w,x j⟫_ℝ| ≤ R:=energySeen_each x h u lt
    have B:‖(h j*⟪w,x j⟫_ℝ) • x j‖ ≤ R:=by
      rw [norm_smul,Real.norm_eq_abs,abs_mul,abs_of_nonneg hp]
      exact (mul_le_of_le_one_right (mul_nonneg hp (abs_nonneg _)) xb).trans ((mul_le_of_le_one_left (abs_nonneg _) hu).trans r)
    rw [walk,smul_zero,add_zero];change ‖linearRow (x j) w (h j)-u‖ ≤ _
    rw [linearRow,sub_right_comm]
    have V:‖w-u‖ ≤ (j:ℝ)*R:=ih (by omega)
    apply (norm_sub_le ..).trans;push_cast;linarith
theorem frozen_scores (x : ℕ→E) (h : ℕ→ℝ) (u : E) (n : ℕ)
    (bounds : ∀ j<n,0 ≤ h j ∧ h j ≤ 1 ∧ ‖x j‖ ≤ 1) :
    (∑ j∈range n,⟪u,x j⟫_ℝ^2) ≤ n*((n:ℝ)+1)^2*energySeen x h u n:=by
  let R:=√(energySeen x h u n)
  have rp:0 ≤ R:=sqrt_nonneg _
  have B (j) (hj : j∈range n) : ⟪u,x j⟫_ℝ^2 ≤ ((n:ℝ)+1)^2*energySeen x h u n:=by
    have lt:=mem_range.mp hj
    let w:=walk x (fun _=>0) h u j
    have C:=abs_real_inner_le_norm (u-w) (x j)
    have X:=mul_le_of_le_one_right (norm_nonneg (u-w)) (bounds j lt).2.2
    have W:‖u-w‖ ≤ j*R:=by rw [norm_sub_rev];exact frozen_motion x h u n bounds j lt.le
    have E:⟪u,x j⟫_ℝ=⟪u-w,x j⟫_ℝ+⟪w,x j⟫_ℝ:=by rw [inner_sub_left];ring
    have A:|⟪u,x j⟫_ℝ| ≤ ((n:ℝ)+1)*R:=by
      rw [E];apply (abs_add_le ..).trans
      have V:=energySeen_each x h u lt
      have I:=mul_le_mul_of_nonneg_right (show (j:ℝ) ≤ n by exact_mod_cast lt.le) rp
      change |⟪w,x j⟫_ℝ| ≤ R at V;linarith
    have F:=pow_le_pow_left₀ (abs_nonneg _) A 2
    simpa only [sq_abs,mul_pow,R,sq_sqrt (energySeen_pos x h u n)] using F
  apply (sum_le_sum B).trans_eq;simp;ring

/-- Coercivity uses the frozen empirical Gram form, while energy is lost along
the moving sequence of iterates. No independence of rows is assumed. -/
theorem epoch_linear_bound (x : ℕ→E) (h : ℕ→ℝ) (u : E) {n : ℕ} (np : 0<n)
    {l μ : ℝ} (lp : 0 ≤ l) (_mp : 0 ≤ μ)
    (bounds : ∀ j<n,0 ≤ h j ∧ h j ≤ 1 ∧ ‖x j‖ ≤ 1 ∧ l ≤ h j)
    (curv : (n:ℝ)*μ*‖u‖^2 ≤ ∑ j∈range n,⟪u,x j⟫_ℝ^2) :
    ‖walk x (fun _=>0) h u n‖ ≤ (1-l*μ/(2*((n:ℝ)+1)^2))*‖u‖:=by
  let q:=energySeen x h u n
  let a:=((n:ℝ)+1)^2
  have ap:0<a:=by dsimp only [a];positivity
  have N:0<(n:ℝ):=by exact_mod_cast np
  have Z:=curv.trans (frozen_scores x h u n (fun j hj=>⟨(bounds j hj).1,(bounds j hj).2.1,(bounds j hj).2.2.1⟩))
  have L:μ*‖u‖^2/a ≤ q:=(div_le_iff₀ ap).mpr ((le_of_mul_le_mul_left (a:=(n:ℝ)) (by change (n:ℝ)*(μ*‖u‖^2) ≤ (n:ℝ)*(q*a);nlinarith only [Z]) N))
  have B:=epoch_dissipation x h u n l bounds
  have V:‖walk x (fun _=>0) h u n‖^2 ≤ (1-l*μ/a)*‖u‖^2:=by
    have H:=mul_le_mul_of_nonneg_left L lp
    change _ ≤ ‖u‖^2-l*q at B
    calc _ ≤ _ :=B
         _ ≤ ‖u‖^2-l*(μ*‖u‖^2/a) :=by linarith
         _ = _ :=by ring
  by_cases U:‖u‖=0
  · rw [U] at V ⊢;simp at V ⊢;exact V
  have U':0<‖u‖^2:=sq_pos_of_pos (lt_of_le_of_ne (norm_nonneg u) (Ne.symm U))
  have b:0 ≤ 1-l*μ/a:=nonneg_of_mul_nonneg_left ((sq_nonneg _).trans V) U'
  have r:0 ≤ (1-l*μ/(2*a))*‖u‖:=by
    apply mul_nonneg _ (norm_nonneg _);rw [show l*μ/(2*a)=l*μ/a/2 by field_simp];linarith
  apply (sq_le_sq₀ (norm_nonneg _) r).mp
  apply V.trans
  rw [mul_pow];apply mul_le_mul_of_nonneg_right _ (sq_nonneg _)
  rw [show l*μ/(2*a)=l*μ/a/2 by field_simp];nlinarith only [sq_nonneg (l*μ/a/2)]
end
end Recurrent.MultiEpoch.Incremental
