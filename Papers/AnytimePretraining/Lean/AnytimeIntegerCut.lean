import Papers.AnytimePretraining.Lean.AnytimePowerSplit
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

def sourceK (b : ℝ) (n : ℕ) := ⌊(n:ℝ)^(1/b)/log n⌋₊

/-- N-dependent integer used in Corollary 1. Its rounding, burn-in constant, and
the extra logarithmic margin required by a two-sided capacity envelope are explicit. -/
theorem eventual_sourceK {a b τ A c : ℝ} (ha : 1<a) (hb : 0<b) (hτ : 0<τ) (hA : 0<A) (hc : 0<c)
    (s : ℕ→ℕ) (hs : ∀ᶠ n : ℕ in atTop,c*(n:ℝ) ≤ s n) :
    ∀ᶠ n : ℕ in atTop, let k:=sourceK b n
      1<n ∧ 1 ≤ log n ∧ 0<k ∧ (n:ℝ)^(1/b)/(2*log n) ≤ k ∧ (k:ℝ) ≤ (n:ℝ)^(1/b)/log n ∧
      (k:ℝ)^a*log n ≤ τ*A*(s n:ℝ)^(1-gammaOpt a b) := by
  let e:=a/b
  let T:=τ*A*c^e
  have ep : 0<e:=div_pos (by linarith) hb
  have Tp:0<T:=by dsimp only [T];positivity
  have logt:Tendsto (fun n : ℕ=>log (n:ℝ)) atTop atTop:=tendsto_log_atTop.comp tendsto_natCast_atTop_atTop
  have grow:Tendsto (fun n : ℕ=>(log (n:ℝ))^(a-1)) atTop atTop:=(tendsto_rpow_atTop (by linarith)).comp logt
  have sm:=((isLittleO_log_rpow_atTop (one_div_pos.mpr hb)).tendsto_div_nhds_zero.comp tendsto_natCast_atTop_atTop)
  filter_upwards [eventually_gt_atTop 1,logt.eventually_ge_atTop 1,sm.eventually_lt_const (by norm_num : (0:ℝ)<1/2),grow.eventually_ge_atTop (1/T),hs] with n hn L sm' large hlow
  let G:=log (n:ℝ)
  let Y:=(n:ℝ)^(1/b)
  let k:=sourceK b n
  have np:(0:ℝ)<n:=by exact_mod_cast (show 0<n by omega)
  have Gp:0<G:=by dsimp only [G];linarith
  have Yp:0<Y:=rpow_pos_of_pos np _
  have small : G/Y < 1/2 := sm'
  have two : 2 ≤ Y/G := by apply (le_div_iff₀ Gp).mpr;linarith [(div_lt_iff₀ Yp).mp small]
  have F : (k:ℝ) ≤ Y/G:=Nat.floor_le (by positivity)
  have F' : Y/G < (k:ℝ)+1:=Nat.lt_floor_add_one _
  have kp:0<k:=by
    by_contra! h
    have eq:k=0:=by omega
    rw [eq,Nat.cast_zero] at F';linarith
  have low : Y/(2*G) ≤ k:=by
    have eq:Y/(2*G)=(Y/G)/2:=by ring
    rw [eq];linarith
  refine ⟨hn,L,kp,low,F,?_⟩
  have H:=rpow_le_rpow (Nat.cast_nonneg k) F (by linarith : 0 ≤ a)
  have YE : Y^a=(n:ℝ)^e:=by dsimp [Y,e];rw [←rpow_mul np.le];congr 1;ring
  rw [div_rpow Yp.le Gp.le,YE] at H
  have epow: G^a=G*G^(a-1):=by
    calc G^a = G^(1+(a-1)) := by congr 1;ring
         _ = _ := by rw [rpow_add Gp,rpow_one]
  have xn:0 ≤ (n:ℝ)^e:=rpow_nonneg np.le _
  have bound : (n:ℝ)^e/G^a*G ≤ T*(n:ℝ)^e:=by
    rw [epow,div_mul_eq_mul_div,div_le_iff₀ (mul_pos Gp (rpow_pos_of_pos Gp _))]
    have h:1 ≤ T*G^(a-1) := by
      change 1/T ≤ G^(a-1) at large;linarith [(div_le_iff₀ Tp).mp large]
    have z:=mul_le_mul_of_nonneg_right h (mul_nonneg xn Gp.le)
    nlinarith only [z]
  have sb:=rpow_le_rpow (mul_nonneg hc.le np.le) hlow ep.le
  rw [mul_rpow hc.le np.le] at sb
  have pace:=mul_le_mul_of_nonneg_left sb (mul_pos hτ hA).le
  change (k:ℝ)^a*G ≤ τ*A*(s n:ℝ)^(1-gammaOpt a b)
  rw [show 1-gammaOpt a b=e by dsimp [e,gammaOpt];ring]
  exact ((mul_le_mul_of_nonneg_right H Gp.le).trans bound).trans (by dsimp [T];linarith only [pace])

/-- Effect of taking the integer floor on every polynomial tail of order p>1. -/
theorem floor_tail {X G b p k : ℝ} (x : 0<X) (g : 0<G) (hp : 1<p)
    (h : X^(1/b)/(2*G) ≤ k) :
    k^(1-p) ≤ 2^(p-1)*G^(p-1)*X^((1-p)/b) := by
  have xp:=rpow_pos_of_pos x (1/b)
  have base:0<X^(1/b)/(2*G):=by positivity
  have H:=rpow_le_rpow_of_nonpos base h (by linarith : 1-p ≤ 0)
  rw [div_rpow xp.le (by positivity : 0 ≤ 2*G),mul_rpow (by norm_num : (0:ℝ) ≤ 2) g.le,←rpow_mul x.le] at H
  refine H.trans_eq ?_
  rw [show (1/b)*(1-p)=(1-p)/b by ring,show 1-p=-(p-1) by ring,rpow_neg (by norm_num : (0:ℝ) ≤ 2),rpow_neg g.le]
  simp only [div_eq_mul_inv,mul_inv_rev,inv_inv];ring
end
end Recurrent.Anytime
