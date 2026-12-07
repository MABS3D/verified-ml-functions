import Papers.MultiEpochSGD.Lean.MultiEpochVarianceReplacement
import Papers.MultiEpochSGD.Lean.MultiEpochProxyRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem averaged_error {I : Type*} [Fintype I] (p : I→ℝ) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1)
    (k : ℕ) (f g : (Fin k→I)→ℝ) (c : ℝ) (h : ∀ z,|f z-g z| ≤ c) :
    |wordAvg p k f-wordAvg p k g| ≤ c := by
  unfold wordAvg;rw [←sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have step (z : Fin k→I):|wordMass p z*f z-wordMass p z*g z| ≤ wordMass p z*c := by
    rw [←mul_sub,abs_mul,abs_of_nonneg (word_nonneg p hp z)]
    exact mul_le_mul_of_nonneg_left (h z) (word_nonneg p hp z)
  have E:=sum_le_sum (s:=univ) (fun z _=>step z)
  rw [←sum_mul,word_mass_one p tot,one_mul] at E;exact E

theorem mean_step_diagonal (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (hx : ∀ j,BVar (fun o=>x o j)) (lam : Vec d) (cov : intMat P (fun z=>rowH (x z))=diagonal lam) (η : ℝ) :
    intMat P (fun z=>rowA η (x z))=diagonal (fun l=>1-η*lam l) := by
  rw [int_row_mean P hx,cov];ext i j;by_cases eq:i=j
  · subst j;simp [Matrix.diagonal]
  · simp [Matrix.diagonal,eq]

/-- A dimension-independent replacement for G.2. The expectation is taken over
the true bounded design and independent uniform reshuffles of its original rows.
The term compared with it is the paper's sum of within-epoch and across-epoch terms. -/
theorem variance_G2 (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (lam : Vec d) (hl : ∀ j,0<lam j)
    (cov : intMat P (fun z=>rowH (x z))=diagonal lam) (η D v : ℝ) (he : 0<η) (hv : 0 ≤ v)
    (stable : η*D^2 ≤ 1) (bound : ∀ w,venergy (x w) ≤ D^2) (n k : ℕ) (hn : 0<n) :
    let actual:=wordAvg (shuffleMass n) k (fun t=>∫ z,conditionalVariance (fun i=>x (z i)) (axisFactor lam)
      η v (scheduleOf t) ∂(batchLaw P n))
    |actual-(∑ l,(crossEach (lam l) v η k n+withinEach (lam l) v η k n))| ≤
      v*η^3*D^4*(∑ l,lam l)*(k:ℝ)^3*n*sqrt n := by
  let q:=fun l=>1-η*lam l
  let X:=fun (z : Fin n→Ω) i=>x (z i)
  let c:=v*η^2/2
  let raw:=fun (t : Fin k→Shuffle n) (z : Fin n→Ω)=>noiseGram (axisFactor lam) (X z)
    (fun i j=>(diagonal q)^(suffixSchedule (scheduleOf t) i j).flatten.length)
  let f:=fun (t : Fin k→Shuffle n)=>∫ z,conditionalVariance (X z) (axisFactor lam) η v (scheduleOf t) ∂(batchLaw P n)
  let g:=fun (t : Fin k→Shuffle n)=>∫ z,c*raw t z ∂(batchLaw P n)
  let cap:=v*η^3*D^4*(∑ l,lam l)*(k:ℝ)^3*n*sqrt n
  have hx:=bounded_feature m bound
  have row (l) : (∫ z,(x z l)^2 ∂P)=lam l:=by
    have H:=congrFun (congrFun cov l) l
    simpa only [intMat,rowH,Matrix.vecMulVec,Matrix.of_apply,diagonal_apply_eq,sq] using H
  have lbounded (l):lam l ≤ D^2:=by
    rw [←row l]
    have L:=integral_mono ((hx l).square.int P) (integrable_const (D^2)) (fun w=>
      (single_le_sum (s:=univ) (f:=fun i=>(x w i)^2) (fun i _=>sq_nonneg _) (mem_univ l)).trans (bound w))
    simpa only [integral_const,probReal_univ,one_smul] using L
  have point (t) : |f t-g t| ≤ cap:=by
    have H:=variance_replacement P x m (axisFactor lam) η D v he.le hv (stable.trans (by norm_num)) bound
      (scheduleOf t) (schedule_nodup t) (schedule_all t)
    dsimp only at H
    rw [mean_step_diagonal P x hx lam cov η,axis_trace lam (fun l=>(hl l).le)] at H
    simpa only [show (scheduleOf t).length=k by simp [scheduleOf]] using H
  have H:=averaged_error (shuffleMass n) (fun _=>by unfold shuffleMass;positivity) (shuffle_mass_one n) k f g cap point
  have exactproxy:wordAvg (shuffleMass n) k g=∑ l,(crossEach (lam l) v η k n+withinEach (lam l) v η k n):=by
    have idg (t) : g t=c*∫ z,raw t z ∂(batchLaw P n):=integral_const_mul _ _
    simp_rw [show g=(fun t=>c*∫ z,raw t z ∂(batchLaw P n)) from funext idg,word_scale]
    have idraw:=averaged_proxy P x hx lam q (fun l=>(hl l).le) row n k hn
    change wordAvg _ k (fun t=>∫ z,raw t z ∂(batchLaw P n))=_ at idraw
    rw [idraw,mul_sum]
    apply sum_congr rfl;intro l _
    exact variance_closed (hl l) he ((mul_le_mul_of_nonneg_left (lbounded l) he.le).trans stable) k n hn
  rw [exactproxy] at H;exact H
end
end Recurrent.MultiEpoch
