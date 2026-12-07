import Papers.AnytimePretraining.Lean.AnytimeOnlineCross
import Papers.AnytimePretraining.Lean.AnytimeCountableRisk
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
def average (s n : ℕ) (p : Path E) : E := (n:ℝ)⁻¹ • ∑ t∈Ico s (s+n),p t
def predictionRisk (P : Measure E) (N : Measure ℝ) (w : E) :=
    (∫ z : E×ℝ,(proj w z.1-z.2)^2 ∂(P.prod N))/2
theorem test_risk (P : Measure E) [IsGaussian P] {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N) (w : E) :
    predictionRisk P N w=(cov P w w+noise.variance)/2 := by
  let f:=fun z : E×ℝ=>(proj w z.1-z.2)^2
  have inside (x : E) : Integrable (fun z=>f (x,z)) N ∧ (∫ z,f (x,z) ∂N)=(proj w x)^2+noise.variance := by
    simpa [f,noise.centered,noise.second,sub_eq_add_neg] using affine_square N id noise.sqInt (-1) (proj w x)
  have I : Integrable f (P.prod N) := by
    have fm:Measurable f:=by dsimp [f,proj];fun_prop
    apply (integrable_prod_iff fm.aestronglyMeasurable).mpr;constructor
    · exact Eventually.of_forall fun x=>(inside x).1
    · have eq (x : E) (z : ℝ):‖f (x,z)‖=f (x,z):=Real.norm_of_nonneg (sq_nonneg _)
      simp_rw [eq,(inside _).2];exact (proj_pow P w 2).add (integrable_const _)
  unfold predictionRisk;change (∫ z,f z ∂(P.prod N))/2=_
  rw [integral_prod f I];simp_rw [(inside _).2]
  rw [integral_add (proj_pow P w 2) (integrable_const _)]
  simp [cov,sq]

namespace Spectrum
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
include center
theorem window_mode (w : E) (η : ℕ→ℝ) (s n t : ℕ) (ht : s+n-1 ≤ t)
    (hs : ∀ t,Summable (fun i=>D.lam i*stepsInf D.lam (fun j=>proj (D.basis j) w^2) η noise.variance t i))
    (i : ℕ) :
    let law:=pathLaw (P.prod N) η w t
    let avg:=fun p=>proj (D.basis i) (average s n p)
    Integrable (fun p=>avg p^2) law ∧
    D.lam i/2*(∫ p,avg p^2 ∂law)=crossRisk (decay (D.lam i) η)
        (fun h=>stepsInf D.lam (fun j=>proj (D.basis j) w^2) η noise.variance h i) (D.lam i) s n := by
  let R:=pathLaw (P.prod N) η w t
  let S:=Ico s (s+n)
  let X:=coord (D.basis i)
  have time (j) (hj : j∈S) : j ≤ t := by have H:=(mem_Ico.mp hj).2;omega
  have lp (j) (hj : j∈S) : MemLp (X j) 2 R := (D.path_moments center noise w η hs t j (time j hj) i).1
  have square (p : Path E) : (proj (D.basis i) (average s n p))^2=
      (n:ℝ)⁻¹^2*(∑ j∈S,∑ k∈S,X j p*X k p) := by
    simp only [average,proj,inner_smul_right,inner_sum,mul_pow]
    congr 1;rw [sq,sum_mul];apply sum_congr rfl;intro j _;rw [mul_sum];rfl
  have pair (j) (hj : j∈S) (k) (hk : k∈S) : Integrable (fun p=>X j p*X k p) R := (lp j hj).integrable_mul (lp k hk)
  have allpairs (j) (hj : j∈S) : Integrable (fun p=>∑ k∈S,X j p*X k p) R := integrable_finsetSum S (pair j hj)
  have I:=integrable_finsetSum S allpairs
  dsimp only;simp_rw [square]
  refine ⟨I.const_mul _,?_⟩
  rw [integral_const_mul,integral_finsetSum _ allpairs]
  let M:=fun h=>stepsInf D.lam (fun j=>proj (D.basis j) w^2) η noise.variance h i
  have ic (j) (hj : j∈S) : (∫ p,∑ k∈S,X j p*X k p ∂R)=∑ k∈S,cross (decay (D.lam i) η) M j k := by
    rw [integral_finsetSum _ (pair j hj)];apply sum_congr rfl;intro k hk
    exact D.path_cross center noise w η hs i t j (time j hj) k (time k hk)
  rw [sum_congr rfl ic]
  unfold crossRisk;dsimp only [S,M];ring

/-- Population loss evaluated on a fresh Gaussian input after averaging actual
coupled online SGD states. It uses no moment recurrence or cross-covariance as an assumption. -/
theorem online_prediction_bound (w : E) {τ γ : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (trace : Summable D.lam) (cap : τ*(∑' i,D.lam i) ≤ 1/2) (energy : cov P w w ≤ noise.variance)
    {n : ℕ} (hn : 1<n) :
    let init:=fun i=>proj (D.basis i) w^2
    let η:=powerRate τ γ
    let L:=pathLaw (P.prod N) η w (2*n-1)
    let R:=fun i=>crossRisk (decay (D.lam i) η) (fun t=>stepsInf D.lam init η noise.variance t i) (D.lam i) n n
    let B:=fun i=>coordBound (D.lam i) (init i) τ γ (7*noise.variance) n
    (∫ p,predictionRisk P N (average n n p) ∂L)-noise.variance/2=∑' i,R i ∧
    (∫ p,predictionRisk P N (average n n p) ∂L)-noise.variance/2 ≤ ∑' i,B i := by
  let η:=powerRate τ γ
  let init:=fun i=>proj (D.basis i) w^2
  let L:=pathLaw (P.prod N) η w (2*n-1)
  let R:=fun i=>crossRisk (decay (D.lam i) η) (fun t=>stepsInf D.lam init η noise.variance t i) (D.lam i) n n
  let avg:=average (E:=E) n n
  have hi (i):0 ≤ init i:=sq_nonneg _
  have hI : Summable (fun i=>D.lam i*init i):=(D.spec_sum w).summable
  have ein : energyInf D.lam init ≤ noise.variance:=((D.spec_sum w).tsum_eq.le).trans energy
  have rates (j) : 0 ≤ η j ∧ η j ≤ τ := by
    refine ⟨mul_nonneg hτ.le (rpow_nonneg (Nat.cast_nonneg _) _),?_⟩
    simpa [η,powerRate] using rate_anti hτ.le hg.le (Nat.zero_le j)
  have s (t) := (uniform_moment_infinite D.lam init η τ noise.variance D.nonneg hi noise.nonneg hτ.le trace hI cap rates t).1
  have B:=countable_risk D.lam init hτ hg hh noise.nonneg D.nonneg hi trace hI cap ein hn
  have window (i) := D.window_mode center noise w η n n (2*n-1) (by omega) s i
  let m:=fun i=>∫ p,(proj (D.basis i) (avg p))^2 ∂L
  have eq (i):D.lam i*m i=2*R i:=by have H: D.lam i/2*m i=R i:=(window i).2; linarith
  have sm : Summable (fun i=>D.lam i*m i):=by simp_rw [eq];exact B.1.mul_left 2
  have E:=D.expected_energy L avg (fun i=>(window i).1) sm
  have sum : energyInf D.lam m=2*∑' i,R i:=by unfold energyInf;simp_rw [eq];rw [tsum_mul_left]
  have V : (∫ p,predictionRisk P N (avg p) ∂L)-noise.variance/2=∑' i,R i := by
    simp_rw [test_risk P noise]
    rw [integral_div,integral_add E.1 (integrable_const _),show (∫ p,cov P (avg p) (avg p) ∂L)=energyInf D.lam m from E.2,sum]
    simp;ring
  exact ⟨V,V.le.trans B.2.2⟩
end Spectrum
end
end Recurrent.Anytime.Gaussian
