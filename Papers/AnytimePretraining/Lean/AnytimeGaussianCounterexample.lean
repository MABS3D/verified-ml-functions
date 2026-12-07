import Papers.AnytimePretraining.Lean.AnytimeProjectionRisk
import Papers.AnytimePretraining.Lean.AnytimeRiskLower
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal ENNReal Topology
def unitNoise : Noise (gaussianReal 0 1) where
  sqInt:=memLp_id_gaussianReal' _ (by simp)
  centered:=by simp
  variance:=1
  second:=Recurrent.MultiEpoch.gaussian_second

def rankTwoSignal (x : ℝ) (i : ℕ) := if i=0 then (Real.sqrt x)⁻¹ else 0
/-- Actual online SGD on R² with X ~ N(0,x I₂) and independent standard normal label noise.
N varies together with the covariance to test a uniform, finite-horizon constant. -/
theorem rank_two_gaussian_counterexample (C : ℝ) :
    ∀ᶠ s : ℕ in atTop, let n:=32*s
      let x:=2*cutScale n
      headTest x (1/2) (1/4) n ∧ (1/2:ℝ)*(2*x) ≤ 1/2 ∧
        C/(n:ℝ) < projectionRisk (twoLam x) (rankTwoSignal x) (powerRate (1/2) (1/4)) (gaussianReal 0 1) 1 s n 2 := by
  filter_upwards [rank_two_lower C,eventually_gt_atTop 0] with s H hs
  let n:=32*s
  let x:=2*cutScale n
  let l:=twoLam x
  let β:=rankTwoSignal x
  let I:=firstMoment x
  let η:=powerRate (1/2) (1/4)
  have hn:1<n:=by dsimp [n];omega
  have np:(1:ℝ)<n:=by exact_mod_cast hn
  have xp:0<x:=by dsimp only [x,cutScale];exact mul_pos (by norm_num) (div_pos (log_pos np) (rpow_pos_of_pos (by linarith) _))
  have hl (i):0 ≤ l i:=by dsimp [l,twoLam];split_ifs <;> positivity
  have hi (i):0 ≤ I i:=by dsimp [I,firstMoment];split_ifs <;> positivity
  have bs : (fun i=>β i^2)=I:=by
    funext i;by_cases h:i=0 <;> simp [β,I,rankTwoSignal,firstMoment,h,inv_pow,sq_sqrt xp.le]
  have lt2:trunc 2 l=l:=by funext i;by_cases h:i<2 <;> simp [trunc,h,l,twoLam]
  have mt2:trunc 2 I=I:=by
    funext i;by_cases h:i<2
    · simp [trunc,h]
    · simp [trunc,h,I,firstMoment,show i≠0 by omega]
  have et2:trunc 2 (fun i=>l i*I i)=fun i=>l i*I i:=by
    funext i;by_cases h:i<2 <;> simp [trunc,h,l,twoLam]
  have tr:Summable l := lt2 ▸ trunc_summable l 2
  have en:Summable (fun i=>l i*I i) := et2 ▸ trunc_summable (fun i=>l i*I i) 2
  have cap:(1/2:ℝ)*(∑' i,l i) ≤ 1/2:=H.2.1
  have eng:energyInf l I=1:=H.2.2.1
  have enβ : Summable (fun i=>l i*(β i)^2) := by change Summable (fun i=>l i*((fun j=>β j^2) i));rw [bs];exact en
  have eq:=projection_risk_eq l β unitNoise (by norm_num : (0:ℝ)<1/2) (by norm_num : (0:ℝ)<1/4) (by norm_num) hl tr enβ cap (by rw [bs];exact eng.le) hs hn 2
  rw [lt2,bs,mt2] at eq
  let R:=fun i=>crossRisk (decay (l i) η) (fun t=>stepsInf l I η 1 t i) (l i) s n
  have sr:Summable R := (unequal_countable l I (by norm_num : (0:ℝ)<1/2) (by norm_num : (0:ℝ)<1/4) (by norm_num) (by norm_num) hl hi tr en cap eng.le hs hn).1
  have pos (i):0 ≤ R i := (coordinate_envelopes l I (by norm_num : (0:ℝ)<1/2) (by norm_num : (0:ℝ)<1/4) (by norm_num) (by norm_num) hl hi tr en cap eng.le hs (show 0<n by omega) i).1
  have rr:R 0 ≤ ∑' i,R i:=by simpa using sr.sum_le_tsum ({0}:Finset ℕ) (fun j _=>pos j)
  have trace:(∑' i,l i)=2*x:=by
    rw [tsum_eq_sum (s:=range 2) (fun i hi=>by dsimp [l,twoLam];rw [if_neg (by simpa using hi)])]
    simp [Finset.sum_range_succ,l,twoLam];ring
  rw [trace] at cap
  exact ⟨H.1,cap,(H.2.2.2.trans_le rr).trans_eq eq.symm⟩
end
end Recurrent.Anytime.Gaussian
