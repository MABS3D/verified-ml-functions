import Papers.MultiEpochSGD.Lean.MultiEpochIncremental
namespace Recurrent.MultiEpoch.Incremental
noncomputable section
open Real Finset Filter
open scoped BigOperators InnerProductSpace Topology
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem driven_size (x g : ℕ→E) (h : ℕ→ℝ) (G H : ℝ) (n : ℕ)
    (bounds : ∀ i<n,0 ≤ h i ∧ h i ≤ 1 ∧ h i ≤ H ∧ ‖x i‖ ≤ 1 ∧ ‖g i‖ ≤ G) :
    ‖walk x g h 0 n‖ ≤ n*(H*G):=by
  induction n with
  | zero=>simp [walk]
  | succ n ih=>
    obtain ⟨hp,hu,hh,xb,gb⟩:=bounds n (Nat.lt_succ_self _)
    have I:=ih (fun j hj=>bounds j (Nat.lt_succ_of_lt hj))
    have L:=linear_contraction (u:=walk x g h 0 n) hp hu xb
    rw [walk];apply (norm_add_le ..).trans
    rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg hp]
    have V:=mul_le_mul hh gb (norm_nonneg _) (hp.trans hh)
    push_cast;linarith

theorem forcing_remainder (x g : ℕ→E) (h : ℕ→ℝ) {G H δ l : ℝ} (Gp : 0 ≤ G) (Hp : 0 ≤ H) (n : ℕ)
    (bounds : ∀ i<n,0 ≤ h i ∧ h i ≤ 1 ∧ h i ≤ H ∧ ‖x i‖ ≤ 1 ∧ ‖g i‖ ≤ G ∧ |h i-l| ≤ δ) :
    ∀ j ≤ n,‖walk x g h 0 j-∑ i∈range j,l • g i‖ ≤ j*(H*(n*(H*G))+δ*G):=by
  have B j (hj : j<n) : ‖walk x g h 0 j‖ ≤ n*(H*G):=by
    apply (driven_size x g h G H j (fun i hi=>by
      obtain ⟨a,b,c,d,e,_⟩:=bounds i (hi.trans hj);exact ⟨a,b,c,d,e⟩)).trans
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast hj.le) (mul_nonneg Hp Gp)
  intro j;induction j with
  | zero=>simp [walk]
  | succ j ih=>
    intro hj;have lt:j<n:=by omega
    obtain ⟨hp,_,hh,xb,gb,db⟩:=bounds j lt
    let w:=walk x g h 0 j
    let a:=(h j*⟪w,x j⟫_ℝ) • x j
    let b:=(h j-l) • g j
    let prev:=w-∑ i∈range j,l • g i
    have A:‖a‖ ≤ H*(n*(H*G)):=by
      dsimp only [a];rw [norm_smul,Real.norm_eq_abs,abs_mul,abs_of_nonneg hp]
      apply (mul_le_of_le_one_right (mul_nonneg hp (abs_nonneg _)) xb).trans
      apply mul_le_mul hh _ (abs_nonneg _) Hp
      exact (abs_real_inner_le_norm w _).trans ((mul_le_of_le_one_right (norm_nonneg _) xb).trans (B j lt))
    have F:‖b‖ ≤ δ*G:=by
      dsimp only [b];rw [norm_smul,Real.norm_eq_abs]
      exact mul_le_mul db gb (norm_nonneg _) ((abs_nonneg _).trans db)
    have V:‖prev‖ ≤ j*(H*(n*(H*G))+δ*G):=ih (by omega)
    have eq:walk x g h 0 (j+1)-∑ i∈range (j+1),l • g i=prev-a+b:=by
      dsimp only [prev,a,b,w];rw [walk,linearRow,sum_range_succ,sub_smul];abel
    rw [eq];apply (norm_add_le ..).trans
    have Z:=norm_sub_le prev a
    push_cast;linarith

def rate (k n j : ℕ) := 1/((k:ℝ)*n+j+1)
def slowRate (k n : ℕ) := 1/(((k:ℝ)+1)*n)
theorem rate_bounds {k n j : ℕ} (np : 0<n) (jj : j<n) :
    0 ≤ rate k n j ∧ rate k n j ≤ 1 ∧ rate k n j ≤ 1/((k:ℝ)+1) ∧
    slowRate k n ≤ rate k n j ∧ |rate k n j-slowRate k n| ≤ n/((k:ℝ)+1)^2:=by
  let s:=(k:ℝ)+1;let u:=(k:ℝ)*n+j+1;let v:=s*n
  have sp:0<s:=by dsimp only [s];positivity
  have n1:1 ≤ (n:ℝ):=by exact_mod_cast np
  have jn:(j:ℝ)+1 ≤ n:=by exact_mod_cast jj
  have s1:1 ≤ s:=by dsimp only [s];linarith only [Nat.cast_nonneg k (α:=ℝ)]
  have su:s ≤ u:=by dsimp only [s,u];nlinarith only [mul_nonneg (Nat.cast_nonneg k (α:=ℝ)) (sub_nonneg.mpr n1),Nat.cast_nonneg j (α:=ℝ)]
  have uv:u ≤ v:=by dsimp only [u,v,s];nlinarith only [jn]
  have up:=sp.trans_le su;have vp:=up.trans_le uv
  have lo:1/v ≤ 1/u:=one_div_le_one_div_of_le up uv
  change 0 ≤ 1/u ∧ 1/u ≤ 1 ∧ 1/u ≤ 1/s ∧ 1/v ≤ 1/u ∧ |1/u-1/v| ≤ _/s^2
  refine ⟨by positivity,by simpa using one_div_le_one_div_of_le (by norm_num : (0:ℝ)<1) (s1.trans su),
    one_div_le_one_div_of_le sp su,lo,?_⟩
  rw [abs_of_nonneg (sub_nonneg.mpr lo),show 1/u-1/v=(v-u)/(u*v) by field_simp]
  have b:v-u ≤ n:=by dsimp only [s,u,v];nlinarith only [Nat.cast_nonneg j (α:=ℝ)]
  apply (div_le_div_of_nonneg_right b (mul_nonneg up.le vp.le)).trans
  apply div_le_div_of_nonneg_left (Nat.cast_nonneg _) (sq_pos_of_pos sp)
  simpa only [sq] using mul_le_mul su (su.trans uv) sp.le up.le

theorem epoch_forcing (x g : ℕ→E) {G : ℝ} (Gp : 0 ≤ G) {n : ℕ} (np : 0<n) (k : ℕ)
    (bound : ∀ i<n,‖x i‖ ≤ 1 ∧ ‖g i‖ ≤ G) (center : ∑ i∈range n,g i=0) :
    ‖walk x g (rate k n) 0 n‖ ≤ 2*(n:ℝ)^2*G/((k:ℝ)+1)^2:=by
  let H:=1/((k:ℝ)+1);let δ:=(n:ℝ)/((k:ℝ)+1)^2
  have Hp:0 ≤ H:=by dsimp only [H];positivity
  have P:=forcing_remainder x g (rate k n) (δ:=δ) (l:=slowRate k n) Gp Hp n (fun i hi=>by
    obtain ⟨a,b,c,_,e⟩:=rate_bounds (k:=k) np hi;exact ⟨a,b,c,(bound i hi).1,(bound i hi).2,e⟩) n le_rfl
  rw [←smul_sum,center,smul_zero,sub_zero] at P
  apply P.trans_eq;dsimp only [H,δ];have T:0<(k:ℝ)+1:=by positivity
  field_simp [T.ne'];ring
end
end Recurrent.MultiEpoch.Incremental
