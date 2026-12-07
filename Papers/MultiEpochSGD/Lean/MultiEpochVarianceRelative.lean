import Papers.MultiEpochSGD.Lean.MultiEpochVarianceTheorem
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

def actualVariance (P : Measure Ω) (x : Ω→Vec d) (lam : Vec d) (η v : ℝ) (k n : ℕ) :=
  wordAvg (shuffleMass n) k (fun t=>∫ z,conditionalVariance (fun i=>x (z i)) (axisFactor lam) η v (scheduleOf t) ∂(batchLaw P n))
def paperVariance (lam : Vec d) (η v : ℝ) (k n : ℕ) :=
  ∑ l,(crossEach (lam l) v η k n+withinEach (lam l) v η k n)

theorem cross_pos {l η v : ℝ} (hl : 0 ≤ l) (he : 0 ≤ η) (hv : 0 ≤ v) (stable : η*l ≤ 1) (k n : ℕ) (hk : 1 ≤ k) :
    0 ≤ crossEach l v η k n := by
  let q:=1-η*l
  have q0:0 ≤ q:=sub_nonneg.mpr stable
  have q1:q ≤ 1:=sub_le_self _ (mul_nonneg he hl)
  have ex:n ≤ k*n:=by simpa only [one_mul] using Nat.mul_le_mul_right n hk
  have a:=sub_nonneg.mpr (pow_le_one₀ q0 q1 (n:=k*n))
  have b:=sub_nonneg.mpr (pow_le_pow_of_le_one q0 q1 ex)
  change 0 ≤ v/n*(1-q^(k*n))*(q^n-q^(k*n))/(1+q^n)
  positivity

theorem variance_lower {lam : Vec d} {η v a : ℝ} (hl : ∀ i,0<lam i) (he : 0<η) (hv : 0 ≤ v)
    (hu : ∀ i,η*lam i ≤ 1) (k n : ℕ) (hk : 1 ≤ k) (time : a ≤ ((k:ℝ)*n)*η) (l : Fin d) :
    η*(v*lam l*(1-exp (-2*a*lam l))/4) ≤ paperVariance lam η v k n := by
  have within (i : Fin d):0 ≤ withinEach (lam i) v η k n:=by
    let u:=η*lam i
    have q0:0 ≤ 1-u:=sub_nonneg.mpr (hu i)
    have q1:1-u ≤ 1:=sub_le_self _ (mul_nonneg he.le (hl i).le)
    have a1:=sub_nonneg.mpr (pow_le_one₀ q0 q1 (n:=2*k*n))
    have den:0<2-u:=by dsimp only [u];linarith [hu i]
    have li:0 ≤ lam i:=(hl i).le
    unfold withinEach;change 0 ≤ η*v/2*lam i*(1-(1-u)^(2*k*n))/(2-u);positivity
  have single:=single_le_sum (s:=univ) (f:=fun i=>crossEach (lam i) v η k n+withinEach (lam i) v η k n)
    (fun i _=>add_nonneg (cross_pos (hl i).le he.le hv (hu i) k n hk) (within i)) (mem_univ l)
  have zl:=cross_pos (hl l).le he.le hv (hu l) k n hk
  refine le_trans ?_ ((le_add_of_nonneg_left zl).trans single)
  have E:=step_exp (hu l) (2*k*n)
  have time' := mul_le_mul_of_nonneg_right time (hl l).le
  have E' : (1-η*lam l)^(2*k*n) ≤ exp (-2*a*lam l) := by
    refine E.trans (exp_le_exp.mpr ?_);push_cast;nlinarith only [time']
  have den:0<2-η*lam l:=by linarith [hu l]
  have low:η*v/2*lam l*(1-(1-η*lam l)^(2*k*n))/2 ≤ withinEach (lam l) v η k n:=by
    unfold withinEach;apply div_le_div_of_nonneg_left _ den (by nlinarith only [mul_nonneg he.le (hl l).le])
    have q0:=sub_nonneg.mpr (hu l)
    have q1:=sub_le_self (1:ℝ) (mul_nonneg he.le (hl l).le)
    exact mul_nonneg (mul_nonneg (by positivity) (hl l).le) (sub_nonneg.mpr (pow_le_one₀ q0 q1))
  refine le_trans ?_ low
  have M:=mul_le_mul_of_nonneg_left (sub_le_sub_left E' 1) (mul_nonneg (mul_nonneg he.le hv) (hl l).le)
  linarith only [M]

theorem scale_error {η : ℝ} (k n : ℕ) (hk : 1 ≤ k) :
    η^2*(k:ℝ)^3*n*sqrt n ≤ (η*k*((k:ℝ)*n)^(3/4:ℝ))^2 := by
  let t:ℝ:=(k:ℝ)*n
  have tt:0 ≤ t:=by dsimp only [t];positivity
  have er:(t^(3/4:ℝ))^2=t*sqrt t:=by
    rw [←rpow_mul_natCast tt];norm_num
    rw [show (3/2:ℝ)=1+1/2 by ring,rpow_add' tt (by norm_num),rpow_one,sqrt_eq_rpow]
  have h : (n:ℝ) ≤ t:=by
    have K:(1:ℝ) ≤ k:=by exact_mod_cast hk
    simpa only [one_mul] using mul_le_mul_of_nonneg_right K (Nat.cast_nonneg n : (0:ℝ) ≤ n)
  change _ ≤ (η*k*t^(3/4:ℝ))^2
  rw [mul_pow,er]
  have L:=mul_le_mul_of_nonneg_left (sqrt_le_sqrt h) (show 0 ≤ η^2*(k:ℝ)^3*n by positivity)
  dsimp only [t] at *;nlinarith only [L]

/-- Passing to the regime of G.1 for the noise component alone. The assumptions
are eventual, and dataset sizes and epoch counts may both vary. -/
theorem variance_ratio (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (lam : Vec d) (hl : ∀ i,0<lam i)
    (cov : intMat P (fun z=>rowH (x z))=diagonal lam) (D v a : ℝ) (hv : 0<v) (ha : 0<a)
    (bound : ∀ w,venergy (x w) ≤ D^2) (l : Fin d) (K N : ℕ→ℕ) (η : ℕ→ℝ)
    (adm : ∀ᶠ t in atTop,0<K t ∧ 0<N t ∧ 0<η t ∧ η t*D^2 ≤ 1 ∧ a ≤ (K t:ℝ)*(N t:ℝ)*η t)
    (scale : Tendsto (fun t=>(η t)*(K t)*((K t:ℝ)*(N t))^(3/4:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun t=>actualVariance P x lam (η t) v (K t) (N t)/paperVariance lam (η t) v (K t) (N t)) atTop (𝓝 1) := by
  let b:=v*lam l*(1-exp (-2*a*lam l))/4
  have bp:0<b:=by
    have L:exp (-2*a*lam l)<1:=exp_lt_one_iff.mpr (by nlinarith only [mul_pos ha (hl l)])
    dsimp only [b];exact div_pos (mul_pos (mul_pos hv (hl l)) (sub_pos.mpr L)) (by norm_num)
  let c:=v*D^4*(∑ i,lam i)
  have cp:0 ≤ c:=by dsimp only [c];exact mul_nonneg (mul_nonneg hv.le (by positivity)) (sum_nonneg fun i _=>(hl i).le)
  let z:=fun t=>(η t)*(K t)*((K t:ℝ)*(N t))^(3/4:ℝ)
  let R:=fun t=>actualVariance P x lam (η t) v (K t) (N t)
  let M:=fun t=>paperVariance lam (η t) v (K t) (N t)
  have lamBound (i) : lam i ≤ D^2:=by
    have H:=congrFun (congrFun cov i) i
    have eq:(∫ w,(x w i)^2 ∂P)=lam i:=by simpa only [intMat,rowH,Matrix.vecMulVec,Matrix.of_apply,diagonal_apply_eq,sq] using H
    rw [←eq];have L:=integral_mono ((bounded_feature m bound i).square.int P) (integrable_const (D^2)) (fun w=>
      (single_le_sum (s:=univ) (f:=fun j=>(x w j)^2) (fun j _=>sq_nonneg _) (mem_univ i)).trans (bound w))
    simpa using L
  have err : ∀ᶠ t in atTop,|R t/M t-1| ≤ (c/b)*(z t)^2 := by
    filter_upwards [adm] with t ht
    obtain ⟨hk,hn,he,hu,low⟩:=ht
    have L:η t*b ≤ M t:=variance_lower hl he hv.le (fun i=>(mul_le_mul_of_nonneg_left (lamBound i) he.le).trans hu) (K t) (N t) hk low l
    have mp:0<M t:=(mul_pos he bp).trans_le L
    have cap:=variance_G2 P x m lam hl cov (η t) D v he hv.le hu bound (N t) (K t) hn
    have S:=mul_le_mul_of_nonneg_left (scale_error (η:=η t) (K t) (N t) hk) (mul_nonneg cp he.le)
    have E:|R t-M t| ≤ (c*η t)*(z t)^2:=by
      refine le_trans cap ?_;dsimp only [c,z] at *;nlinarith only [S]
    rw [div_sub_one mp.ne',abs_div,abs_of_pos mp,div_le_iff₀ mp]
    have L':=mul_le_mul_of_nonneg_left L (show 0 ≤ c/b*(z t)^2 by positivity)
    refine E.trans (le_trans ?_ L')
    apply le_of_eq;field_simp
  have lim : Tendsto (fun t=>(c/b)*(z t)^2) atTop (𝓝 0) := by
    simpa only [zero_pow (by decide : 2≠0),mul_zero] using (scale.pow 2).const_mul (c/b)
  apply (tendsto_iff_norm_sub_tendsto_zero).mpr
  exact squeeze_zero' (Eventually.of_forall fun _=>abs_nonneg _) err lim
end
end Recurrent.MultiEpoch
