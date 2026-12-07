import Papers.MultiEpochSGD.Lean.MultiEpochSublevel
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset
open scoped BigOperators
def epochScale (b : ℝ) (i : ℕ) := b+i+1
def harmonic (b : ℝ) (k : ℕ) := ∑ i∈range k,1/(epochScale b i)
def forcing (b α β : ℝ) (k : ℕ) := ∑ i∈range k,(epochScale b i)^(α-β-1)

theorem power_growth {s α : ℝ} (hs : 0<s) (ha : 0 ≤ α) : (s+1)^α ≤ exp (α/s)*s^α := by
  have B:=mul_le_mul_of_nonneg_right (Real.add_one_le_exp (1/s)) hs.le
  have h : s+1 ≤ exp (1/s)*s := by field_simp at B;linarith
  have H:=rpow_le_rpow (by linarith : 0 ≤ s+1) h ha
  simpa only [Real.mul_rpow (exp_pos _).le hs.le,←Real.exp_mul,one_div,mul_comm s⁻¹ α,←div_eq_mul_inv] using H

theorem K3_38 {b α β A : ℝ} (hb : 0<b) (ha : 0 ≤ α) (hA : 0 ≤ A) (ξ : ℕ→ℝ)
    (step : ∀ t,ξ (t+1) ≤ exp (-α/epochScale b t)*ξ t+A/(epochScale b t)^(β+1)) (k : ℕ) :
    ξ k ≤ exp (-α*harmonic b k)*ξ 0 + exp (α/(b+1))*A*forcing b α β k/(epochScale b k)^α := by
  let C:=exp (α/(b+1))*A
  have C0 : 0 ≤ C:=mul_nonneg (exp_pos _).le hA
  have sp (t) : 0<epochScale b t := by unfold epochScale;positivity
  have next (t) : epochScale b (t+1)=epochScale b t+1 := by unfold epochScale;push_cast;ring
  have hf (t) : 0 ≤ forcing b α β t := sum_nonneg fun i _=>rpow_nonneg (sp i).le _
  induction k with
  | zero=>simp [harmonic,forcing]
  | succ k ih=>
    let s:=epochScale b k
    have hs : 0<s:=sp k
    have pos := rpow_pos_of_pos hs α
    have pos' := rpow_pos_of_pos (show 0<s+1 by linarith) α
    have H:=power_growth hs ha
    have G : exp (-α/s)*(s+1)^α ≤ s^α := by
      have W:=mul_le_mul_of_nonneg_left H (exp_pos (-α/s)).le
      simpa only [←mul_assoc,←exp_add,neg_div,neg_add_cancel,exp_zero,one_mul] using W
    have F : exp (-α/s)*(C*forcing b α β k/s^α) ≤ C*forcing b α β k/(s+1)^α := by
      rw [mul_div_assoc',div_le_div_iff₀ pos pos']
      nlinarith only [mul_le_mul_of_nonneg_right G (mul_nonneg C0 (hf k))]
    have cmp : α/s ≤ α/(b+1) := div_le_div_of_nonneg_left ha (by linarith) (by dsimp [s,epochScale];linarith [Nat.cast_nonneg k (α:=ℝ)])
    have F2 : A/s^(β+1) ≤ C*s^(α-β-1)/(s+1)^α := by
      rw [div_le_div_iff₀ (rpow_pos_of_pos hs _) pos']
      have Y:=H.trans (mul_le_mul_of_nonneg_right (exp_le_exp.mpr cmp) pos.le)
      have V:=mul_le_mul_of_nonneg_left Y hA
      have X:s^(α-β-1)*s^(β+1)=s^α := by rw [←rpow_add hs];congr 1;ring
      dsimp [C];rw [mul_assoc (exp (α/(b+1))*A),X];linarith
    have W:= (step k).trans (add_le_add (mul_le_mul_of_nonneg_left ih (exp_pos _).le) le_rfl)
    change ξ (k+1) ≤ exp (-α*harmonic b (k+1))*ξ 0+C*forcing b α β (k+1)/(epochScale b (k+1))^α
    rw [next,show harmonic b (k+1)=harmonic b k+1/s by unfold harmonic;rw [sum_range_succ],
      show forcing b α β (k+1)=forcing b α β k+s^(α-β-1) by unfold forcing;rw [sum_range_succ]]
    have Y : exp (-α*(harmonic b k+1/s))=exp (-α/s)*exp (-α*harmonic b k) := by rw [←exp_add];congr 1;ring
    rw [Y];change ξ (k+1) ≤ _ + C*(forcing b α β k+s^(α-β-1))/(s+1)^α
    change ξ (k+1) ≤ exp (-α/s)*(exp (-α*harmonic b k)*ξ 0+C*forcing b α β k/s^α)+A/s^(β+1) at W
    have Z:=add_le_add F F2
    exact W.trans (calc
      _ = exp (-α/s)*exp (-α*harmonic b k)*ξ 0+(exp (-α/s)*(C*forcing b α β k/s^α)+A/s^(β+1)) := by ring
      _ ≤ exp (-α/s)*exp (-α*harmonic b k)*ξ 0+(C*forcing b α β k/(s+1)^α+C*s^(α-β-1)/(s+1)^α) := add_le_add le_rfl Z
      _ = _ := by ring)

theorem harmonic_contraction {b α : ℝ} (hb : 0<b) (ha : 0 ≤ α) (k : ℕ) :
    exp (-α*harmonic b k)*(epochScale b k)^α ≤ (b+1)^α := by
  induction k with
  | zero=>simp [harmonic,epochScale]
  | succ k ih=>
    let s:=epochScale b k
    have sp : 0<s:=by dsimp [s,epochScale];positivity
    have E:=mul_le_mul_of_nonneg_left (power_growth sp ha) (exp_pos (-α/s)).le
    rw [←mul_assoc,←exp_add,show -α/s+α/s=0 by ring,exp_zero,one_mul] at E
    have N : epochScale b (k+1)=s+1 := by dsimp [s,epochScale];push_cast;ring
    have H : -α*harmonic b (k+1) = -α*harmonic b k+-α/s := by unfold harmonic;rw [sum_range_succ];dsimp [s];ring
    rw [N,H,exp_add,mul_assoc]
    exact (mul_le_mul_of_nonneg_left E (exp_pos _).le).trans ih

theorem summable_forcing {b α β : ℝ} (hb : 0<b) (h : α<β) {k : ℕ} (hk : 0<k) :
    forcing b α β k ≤ 1+1/(β-α) := by
  let p:=β-α+1
  have hp : 1<p:=by dsimp [p];linarith
  have B:=Recurrent.Anytime.power_tail_interval hp (k:=1) (n:=k) (by decide) (by omega)
  simp only [Nat.cast_one,one_rpow] at B
  have H:=sum_le_sum (s:=range k) (fun i (_ : i∈range k)=>rpow_le_rpow_of_nonpos
    (by positivity : 0<((i+1:ℕ):ℝ)) (show ((i+1:ℕ):ℝ) ≤ epochScale b i by unfold epochScale;push_cast;linarith) (show -p ≤ 0 by linarith))
  rw [←sum_range_add_sum_Ico (f:=fun i=>((i+1:ℕ):ℝ)^(-p)) (show 1 ≤ k by omega)] at H
  simp only [sum_range_one,zero_add,Nat.cast_one,one_rpow] at H
  unfold forcing
  rw [show α-β-1= -p by dsimp [p];ring]
  rw [show p-1=β-α by dsimp [p];ring] at B
  exact H.trans (by linarith only [B])

theorem K3_39 {b α β A : ℝ} (hb : 0<b) (ha : 0 ≤ α) (hab : α<β) (hA : 0 ≤ A) (ξ : ℕ→ℝ) (hξ : 0 ≤ ξ 0)
    (step : ∀ t,ξ (t+1) ≤ exp (-α/epochScale b t)*ξ t+A/(epochScale b t)^(β+1)) {k : ℕ} (hk : 0<k) :
    ξ k ≤ ((b+1)/(b+k))^α*ξ 0 + exp (α/(b+1))*A/(β-α)*((β-α+1)/(b+k)^α) := by
  let s:=b+(k:ℝ)
  have sp:0<s := by dsimp [s];positivity
  have den:=rpow_pos_of_pos sp α
  have D:s^α ≤ (epochScale b k)^α := rpow_le_rpow sp.le (by dsimp [s,epochScale];linarith) ha
  have B:=K3_38 hb ha hA ξ step k
  have G:=harmonic_contraction hb ha k
  have E : exp (-α*harmonic b k) ≤ (b+1)^α/s^α := (le_div_iff₀ den).mpr
    ((mul_le_mul_of_nonneg_left D (exp_pos _).le).trans G)
  have C:=summable_forcing hb hab hk
  let c:=exp (α/(b+1))*A
  have cc:0 ≤ c:=mul_nonneg (exp_pos _).le hA
  have ff:0 ≤ forcing b α β k:=sum_nonneg fun i _=>rpow_nonneg (by dsimp [epochScale];positivity) _
  have P:=div_le_div_of_nonneg_left (mul_nonneg cc ff) den D
  have Q:=div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left C cc) den.le
  refine B.trans ((add_le_add (mul_le_mul_of_nonneg_right E hξ) (P.trans Q)).trans_eq ?_)
  rw [Real.div_rpow (by linarith : 0 ≤ b+1) sp.le]
  change (b+1)^α/s^α*ξ 0+c*(1+1/(β-α))/s^α=(b+1)^α/s^α*ξ 0+c/(β-α)*((β-α+1)/s^α)
  field_simp [den.ne',sub_ne_zero.mpr hab.ne']

end
end Recurrent.MultiEpoch
