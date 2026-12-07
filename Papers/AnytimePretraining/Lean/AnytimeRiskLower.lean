import Papers.AnytimePretraining.Lean.AnytimeCutoff
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem moment_lower (l init η : ℕ→ℝ) {v : ℝ} (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hv : 0 ≤ v) (i t : ℕ) :
    init i*(impulse (decay (l i) η) 0 t)^2 ≤ stepsInf l init η v t i := by
  let a:=decay (l i) η
  induction t with
  | zero=>simp [impulse_self,stepsInf]
  | succ t ih=>
    have hpos:=stepsInf_nonneg l init η v hl hi hv t
    have e:0 ≤ energyInf l (stepsInf l init η v t)+v := add_nonneg (tsum_nonneg (fun j=>mul_nonneg (hl j) (hpos j))) hv
    have q: (a t)^2 ≤ diagD (η t*l i) := by dsimp [a,decay,diagD];nlinarith only [sq_nonneg (η t*l i)]
    rw [stepsInf,impulse_step,if_neg (by omega : 0≠t+1),add_zero]
    have H:=mul_le_mul_of_nonneg_right ih (sq_nonneg (a t))
    have K:=mul_le_mul_of_nonneg_right q (hpos i)
    have V:=mul_nonneg (mul_nonneg (sq_nonneg (η t)) (hl i)) e
    dsimp only [a] at *;nlinarith only [H,K,V]

theorem averaged_risk_lower (l init η : ℕ→ℝ) {v : ℝ} (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i)
    (hv : 0 ≤ v) (i s n : ℕ) (ha : ∀ t,0 ≤ decay (l i) η t ∧ decay (l i) η t ≤ 1) :
    l i*init i*(massMean (decay (l i) η) s n 0)^2/2 ≤
     crossRisk (decay (l i) η) (fun t=>stepsInf l init η v t i) (l i) s n := by
  let a:=decay (l i) η
  let m:=fun t=>stepsInf l init η v t i
  let f:=fun t=>impulse a 0 t
  have cmp (j k) (h : j ≤ k) : init i*f j*f k ≤ m j*impulse a j k := by
    have M:=mul_le_mul_of_nonneg_right (moment_lower l init η hl hi hv i j) (impulse_bounds a ha j k).1
    calc init i*f j*f k = init i*((f j)^2*impulse a j k) := by dsimp only [f];rw [←impulse_cross a 0 h];ring
         _ ≤ _ := by dsimp only [m,f,a] at *;linarith only [M]
  have C (j k) : init i*f j*f k ≤ cross a m j k := by
    rcases le_total j k with h | h
    · simpa only [cross,min_eq_left h,max_eq_right h] using cmp j k h
    · rw [cross,min_eq_right h,max_eq_left h];calc _ = init i*f k*f j := by ring
                                                    _ ≤ _ := cmp k j h
  have bound:=sum_le_sum (s:=Ico s (s+n)) (fun j _=>sum_le_sum (s:=Ico s (s+n)) fun k _=>C j k)
  have gram : init i*(windowMass a s n 0)^2=∑ j∈Ico s (s+n),∑ k∈Ico s (s+n),init i*f j*f k := by
    unfold windowMass;dsimp only [f];simp only [sq,Finset.sum_mul,Finset.mul_sum]
    apply sum_congr rfl;intro j _;apply sum_congr rfl;intro k _;ring
  have H:=mul_le_mul_of_nonneg_left (gram.le.trans bound) (div_nonneg (hl i) (by positivity : 0 ≤ 2*(n:ℝ)^2))
  change l i*init i*(windowMass a s n 0/(n:ℝ))^2/2 ≤ _
  calc _ = l i/(2*(n:ℝ)^2)*(init i*(windowMass a s n 0)^2) := by
         rw [div_pow];by_cases zz : (n:ℝ)=0
         · simp [zz]
         · field_simp
       _ ≤ _ := H

/-- Two equal head eigenvalues, all the signal in the first. The possible overlap at
the last head index in the paper does not put any signal in the tail. -/
def twoLam (x : ℝ) (i : ℕ) := if i<2 then x else 0
def firstMoment (x : ℝ) (i : ℕ) := if i=0 then x⁻¹ else 0

/-- Fixed base learning rate 1/2, noise variance and initial weighted energy both one.
Two positive eigenvalues, depending on N. The constant multiplying 1/N is arbitrary. -/
theorem rank_two_lower (C : ℝ) :
    ∀ᶠ s : ℕ in atTop, let n:=32*s
      let x:=2*cutScale n
      let l:=twoLam x
      let init:=firstMoment x
      let η:=powerRate (1/2) (1/4)
      headTest x (1/2) (1/4) n ∧ (1/2:ℝ)*(∑' j,l j) ≤ 1/2 ∧ energyInf l init=1 ∧
        C/(n:ℝ) < crossRisk (decay (l 0) η) (fun t=>stepsInf l init η 1 t 0) (l 0) s n := by
  have tend : Tendsto (fun s : ℕ=>((32*s:ℕ):ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp (tendsto_atTop_mono (fun i=>(show i ≤ 32*i by omega)) tendsto_id)
  have sm:=((isLittleO_log_rpow_atTop (by norm_num : (0:ℝ)<3/4)).tendsto_div_nhds_zero.comp tend)
  filter_upwards [eventually_gt_atTop 0,no_uniform_head_bias (2*C),sm.eventually_lt_const (by norm_num : (0:ℝ)<1/4)] with s hs H sm'
  let n:=32*s
  let x:=2*cutScale n
  let l:=twoLam x
  let m:=firstMoment x
  let η:=powerRate (1/2) (1/4)
  have np:(1:ℝ)<n:=by exact_mod_cast (show 1<n by dsimp [n];omega)
  have p:0<cutScale n := div_pos (log_pos np) (rpow_pos_of_pos (by linarith) _)
  have xp:0<x:=by dsimp [x];linarith
  have small : cutScale n < 1/4:=sm'
  have l0 : l 0=x:=by simp [l,twoLam]
  have m0 : m 0=x⁻¹:=by simp [m,firstMoment]
  have hl (j) : 0 ≤ l j:=by dsimp [l,twoLam];split_ifs <;> positivity
  have hm (j) : 0 ≤ m j:=by dsimp [m,firstMoment];split_ifs <;> positivity
  have sum : (∑' i,l i)=2*x:=by
    rw [tsum_eq_sum (s:=range 2) (fun i h=>by dsimp [l,twoLam];rw [if_neg (by simpa using h)])]
    simp [Finset.sum_range_succ,l,twoLam];ring
  have eng : energyInf l m=1:=by
    unfold energyInf
    rw [tsum_eq_single 0 (fun j hj=>by simp [m,firstMoment,hj]),l0,m0,mul_inv_cancel₀ xp.ne']
  have same (t) : decay (l 0) η t=decay (cutScale n) (powerRate 1 (1/4)) t:=by rw [l0];dsimp [η,decay,powerRate,x];ring
  have stab:=rate_stable (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num : (0:ℝ) ≤ 1/4) (hl 0) (by rw [l0];dsimp [x];linarith : 1/2*l 0 ≤ 1)
  have low:=averaged_risk_lower l m η hl hm (by norm_num : (0:ℝ) ≤ 1) 0 s n stab
  rw [l0,m0,mul_inv_cancel₀ xp.ne',one_mul] at low
  have fun_eq : decay x η=decay (cutScale n) (powerRate 1 (1/4)):=by funext t;simpa only [l0] using same t
  rw [fun_eq] at low
  refine ⟨?_,?_,eng,?_⟩
  · have cut:=H.1;change log (n:ℝ) ≤ 1*cutScale n*(n:ℝ)^(1-1/4:ℝ) at cut
    change log (n:ℝ) ≤ (1/2)*(2*cutScale n)*(n:ℝ)^(1-1/4:ℝ);linarith
  · change (1/2:ℝ)*(∑' j,l j) ≤ 1/2;rw [sum];dsimp only [x];linarith
  · change _ < crossRisk (decay (l 0) η) _ (l 0) s n
    rw [l0,fun_eq];apply lt_of_lt_of_le _ low
    have B:=H.2.2
    change 2*C/(n:ℝ) < (massMean (decay (cutScale n) (powerRate 1 (1/4))) s n 0)^2 at B
    change C/(n:ℝ) < _/2
    rw [lt_div_iff₀ (by norm_num : (0:ℝ)<2)]
    calc _ = 2*C/(n:ℝ) := by ring
         _ < _ := B
end
end Recurrent.Anytime
