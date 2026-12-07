import Papers.MultiEpochSGD.Lean.MultiEpochFullRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {d k n : ℕ}

theorem bias_rv {A : Ω→Sq d} (a : BMat A) (lam u : Vec d) : BVar (fun w=>testBias lam (A w *ᵥ u)) :=
  (BVar.constant (1/2:ℝ)).mul (BVar.sum fun i=>(BVar.constant (lam i)).mul (BVar.sum fun j=>(a i j).mul (BVar.constant (u j))).square)

def actualBias (P : Measure Ω) (x : Ω→Vec d) (lam u : Vec d) (η : ℝ) (k n : ℕ) :=
  wordAvg (shuffleMass n) k (fun p=>∫ z,testBias lam (chron (fun j=>rowA η (x (z j))) (scheduleOf p).flatten *ᵥ u) ∂(batchLaw P n))

def averagedRisk (P : Measure Ω) (Q : Measure Γ) (x : Ω→Vec d) (Z : Fin n→Γ→ℝ)
    (lam u : Vec d) (η : ℝ) (k : ℕ) :=
  wordAvg (shuffleMass n) k (fun p=>∫ z,∫ o,testBias lam ((scheduleOf p).flatten.foldl
    (fun t j=>act (sampleStep (x (z j)) (Z j o) η) t) u) ∂Q ∂(batchLaw P n))

theorem actual_split (P : Measure Ω) [IsProbabilityMeasure P] (Q : Measure Γ) [IsProbabilityMeasure Q]
    (x : Ω→Vec d) (Z : Fin n→Γ→ℝ) (lam u : Vec d) (η v : ℝ) (k : ℕ)
    (hx : ∀ i,BVar (fun z=>x z i)) (hl : ∀ i,0 ≤ lam i)
    (lp : ∀ i,MemLp (Z i) 2 Q) (mean : ∀ i,(∫ w,Z i w ∂Q)=0)
    (cov : ∀ i j,(∫ w,Z i w*Z j w ∂Q)=if i=j then v else 0) :
    averagedRisk P Q x Z lam u η k=actualBias P x lam u η k n+actualVariance P x lam η v k n := by
  let X:=fun (z : Fin n→Ω) (i : Fin n)=>x (z i)
  let A:=fun (z : Fin n→Ω) (i : Fin n)=>rowA η (X z i)
  have a (i) : BMat (fun z=>A z i):=(bounded_rowA hx η).comp (measurable_pi_apply i)
  let b:=fun (p : Fin k→Shuffle n) (z : Fin n→Ω)=>testBias lam (chron (A z) (scheduleOf p).flatten *ᵥ u)
  let w:=fun (p : Fin k→Shuffle n) (z : Fin n→Ω)=>conditionalVariance (X z) (axisFactor lam) η v (scheduleOf p)
  have bb (p) : BVar (b p):=bias_rv (chron_observable a _) lam u
  have ww (p) : BVar (w p):=by
    let s:=scheduleOf p
    have H (z):w p z=v*η^2/2*noiseGram (axisFactor lam) (X z) (fun i j=>chron (A z) (suffixSchedule s i j).flatten):=
      actual_noise_gram _ _ _ _ s (schedule_nodup p) (schedule_all p)
    rw [show w p=_ from funext H]
    exact (BVar.constant _).mul (noiseGram_rv (axisFactor lam) (fun i j=>(hx j).comp (measurable_pi_apply i))
      (fun i j=>chron_observable a _))
  unfold averagedRisk actualBias actualVariance
  rw [←word_add];apply congrArg (wordAvg _ k);funext p
  change _=(∫ z,b p z ∂(batchLaw P n))+(∫ z,w p z ∂(batchLaw P n))
  rw [←integral_add ((bb p).int _) ((ww p).int _)];apply integral_congr_ae;filter_upwards with z
  exact fixed_excess Q (X z) lam u η v (scheduleOf p) Z hl lp mean cov

theorem chron_ofFn {I : Type*} (A : I→Sq d) (p : Fin n→I) :
    chron A (List.ofFn p)=epochProd A n p := by
  induction n with
  | zero=>rfl
  | succ n ih=>rw [List.ofFn_succ,chron,ih];rfl

theorem onepass_shuffle_bias (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam u : Vec d) (η : ℝ) (n : ℕ) :
    actualBias P x lam u η 1 n=sampleBias P x lam u η n := by
  let f:=fun (z : Fin n→Ω)=>testBias lam (biasRun x η n z u)
  have one (p : Fin 1→Shuffle n) (z : Fin n→Ω) :
      testBias lam (chron (fun j=>rowA η (x (z j))) (scheduleOf p).flatten *ᵥ u)=f (z ∘ p 0) := by
    have S:(scheduleOf p).flatten=permSteps (p 0):=by simp [scheduleOf,List.ofFn_succ]
    rw [S,permSteps,chron_ofFn];dsimp only [f];rw [bias_product]
    have eq {m : ℕ} (q : Fin m→Fin n) : epochProd (fun j=>rowA η (x (z j))) m q=epochProd (fun w=>rowA η (x w)) m (z ∘ q):=by
      induction m with
      | zero=>rfl
      | succ m ih=>simp only [epochProd,Function.comp_apply];rw [ih];rfl
    rw [eq]
  unfold actualBias;simp_rw [one,batch_reindex P _ f]
  exact word_const _ (shuffle_mass_one _) 1 _
end
end Recurrent.MultiEpoch
