import Papers.MultiEpochSGD.Lean.MultiEpochShuffleMoments
import Papers.MultiEpochSGD.Lean.MultiEpochVarianceBound
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d n k : ℕ}

def axisFactor (lam : Vec d) (i : Fin d) : Vec d := Pi.single i (sqrt (lam i))
theorem axis_trace (lam : Vec d) (hl : ∀ i,0 ≤ lam i) : (∑ i,venergy (axisFactor lam i))=∑ i,lam i := by
  apply sum_congr rfl;intro i _
  simp [axisFactor,venergy,Pi.single_apply,ite_pow,sq_sqrt (hl i)]

theorem diag_response (lam q : Vec d) (i : Fin d) (x : Vec d) (a : ℕ) :
    axisFactor lam i ⬝ᵥ ((diagonal q)^a *ᵥ x)=sqrt (lam i)*(q i)^a*x i := by
  simp [axisFactor,diagonal_pow,mulVec_diagonal,mul_assoc]

theorem row_proxy_dataset (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (hx : ∀ j,BVar (fun o=>x o j)) (lam q : Vec d) (hl : ∀ j,0 ≤ lam j)
    (moment : ∀ j,(∫ o,(x o j)^2 ∂P)=lam j) (age : Fin n→Fin k→ℕ) :
    (∫ z,noiseGram (axisFactor lam) (fun i=>x (z i)) (fun i j=>(diagonal q)^(age i j)) ∂(batchLaw P n))=
      ∑ l,∑ i,(lam l)^2*(∑ j,(q l)^(age i j))^2 := by
  let W:=fun l i=>∑ j,(q l)^(age i j)
  have ex (z : Fin n→Ω) (l i) :
      (∑ j,axisFactor lam l ⬝ᵥ ((diagonal q)^(age i j) *ᵥ x (z i)))^2=
        (lam l*(W l i)^2)*(x (z i) l)^2 := by
    simp_rw [diag_response];rw [←sum_mul,←mul_sum,mul_pow,mul_pow,sq_sqrt (hl l)]
  have intsq (l : Fin d) (i : Fin n) : (∫ z,(x (z i) l)^2 ∂(batchLaw P n))=lam l := by
    let mp:=measurePreserving_eval (fun _ : Fin n=>P) i
    have e:(∫ w,(x w l)^2 ∂P)=∫ z,(x (z i) l)^2 ∂(batchLaw P n):=by
      conv_lhs=>rw [←mp.map_eq]
      exact integral_map mp.measurable.aemeasurable (hx l).square.meas.aestronglyMeasurable
    exact e.symm.trans (moment l)
  have rv (l i) : BVar (fun z : Fin n→Ω=>(lam l*(W l i)^2)*(x (z i) l)^2) :=
    (BVar.constant _).mul ((hx l).square.comp (measurable_pi_apply i))
  unfold noiseGram;simp_rw [ex]
  rw [integral_finsetSum _ (fun l _=>(BVar.sum fun i=>rv l i).int _)]
  apply sum_congr rfl;intro l _
  rw [integral_finsetSum _ (fun i _=>(rv l i).int _)]
  apply sum_congr rfl;intro i _;rw [integral_const_mul,intsq];dsimp only [W];ring

theorem word_sum {I J : Type*} [Fintype I] [Fintype J] (p : I→ℝ) (k : ℕ) (f : J→(Fin k→I)→ℝ) :
    wordAvg p k (fun z=>∑ j,f j z)=∑ j,wordAvg p k (f j) := by
  unfold wordAvg;simp only [mul_sum];rw [sum_comm]

/-- Integrating the population-power proxy over the feature law and all independent
reshuffles yields the collision term for each eigenmode. -/
theorem averaged_proxy (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (hx : ∀ j,BVar (fun o=>x o j)) (lam q : Vec d) (hl : ∀ j,0 ≤ lam j)
    (moment : ∀ j,(∫ o,(x o j)^2 ∂P)=lam j) (n k : ℕ) (hn : 0<n) :
    wordAvg (shuffleMass n) k (fun t=>
      ∫ z,noiseGram (axisFactor lam) (fun i=>x (z i))
        (fun i j=>(diagonal q)^(suffixSchedule (scheduleOf t) i j).flatten.length) ∂(batchLaw P n))=
      ∑ l,(lam l)^2*shuffleVariance (fun e=>((q l)^n)^e) (fun j=>(q l)^j) k n := by
  simp_rw [row_proxy_dataset P x hx lam q hl moment]
  change wordAvg _ k (fun t=>∑ l,∑ i,(lam l)^2*(suffixWeights (q l) (scheduleOf t) i)^2)=_
  rw [word_sum];apply sum_congr rfl;intro l _
  rw [word_sum]
  let a:=shuffleVariance (fun e=>((q l)^n)^e) (fun j=>(q l)^j) k n
  have nz:(n:ℝ)≠0:=by exact_mod_cast hn.ne'
  have row (i : Fin n) : wordAvg (shuffleMass n) k (fun t=>(lam l)^2*(suffixWeights (q l) (scheduleOf t) i)^2)=(lam l)^2*(a/n) := by
    rw [word_scale];congr 1;apply (eq_div_iff nz).mpr
    rw [mul_comm];exact shuffle_weight_gram i (q l) k
  simp_rw [row];simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
  change (n:ℝ)*((lam l)^2*(a/n))=(lam l)^2*a;field_simp

theorem variance_closed {lam η v : ℝ} (hl : 0<lam) (he : 0<η) (hu : η*lam ≤ 1) (k n : ℕ) (hn : 0<n) :
    let q:=1-η*lam
    v*η^2/2*(lam^2*shuffleVariance (fun e=>(q^n)^e) (fun j=>q^j) k n)=
      crossEach lam v η k n+withinEach lam v η k n := by
  have H:=scalar_terms hl he hu 0 v k n hn
  simp only [biasEach,mul_zero,zero_pow (by decide : 2≠0),zero_add] at H
  dsimp only;linear_combination H
end
end Recurrent.MultiEpoch
