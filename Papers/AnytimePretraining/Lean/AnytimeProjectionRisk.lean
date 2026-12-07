import Papers.AnytimePretraining.Lean.AnytimeEuclideanLaw
import Papers.AnytimePretraining.Lean.AnytimeSourceCorollary
import Papers.AnytimePretraining.Lean.AnytimeDimensionRisk
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal ENNReal Topology

/-- True parameter has coordinates beta. The error starts at minus the teacher.
The minus sign has no effect on its squared coordinates. -/
def initialError (β : ℕ→ℝ) (d : ℕ) : Vec d := WithLp.toLp 2 (fun i : Fin d=>-β i)
def projectionRisk (l β η : ℕ→ℝ) (N : Measure ℝ) (v : ℝ) (s n d : ℕ) :=
  Spectrum.onlineExcess (diagonalLaw (fun i : Fin d=>l i)) N (initialError β d) η v s n

theorem finite_axes (l β : ℕ→ℝ) (hl : ∀ i,0 ≤ l i) (d : ℕ) :
    let D:=diagonalSpectrum (fun j : Fin d=>l j) (fun j=>hl j)
    D.lam=trunc d l ∧ (fun i=>proj (D.basis i) (initialError β d)^2)=trunc d (fun i=>β i^2) := by
  dsimp only
  constructor
  · funext i;by_cases h : i<d <;> simp [diagonalSpectrum,Spectrum.ofFinite,Spectrum.pad,trunc,h]
  · funext i;by_cases h : i<d <;> simp [diagonalSpectrum,Spectrum.ofFinite,Spectrum.pad,trunc,h,initialError,proj,EuclideanSpace.basisFun_apply,PiLp.inner_apply]

theorem trunc_summable (x : ℕ→ℝ) (d : ℕ) : Summable (trunc d x) := by
  apply summable_of_hasFiniteSupport
  apply (range d).finite_toSet.subset;intro i hi
  by_contra hn
  apply hi;exact if_neg (by simpa using hn)

theorem projection_risk_eq (l β : ℕ→ℝ) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
    {τ γ : ℝ} (ht : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2) (hl : ∀ i,0 ≤ l i) (tr : Summable l)
    (en : Summable (fun i=>l i*(β i)^2)) (cap : τ*(∑' i,l i) ≤ 1/2) (init : energyInf l (fun i=>β i^2) ≤ noise.variance)
    {s n : ℕ} (hs : 0<s) (hn : 1<n) (d : ℕ) :
    projectionRisk l β (powerRate τ γ) N noise.variance s n d =
    spectralRisk (trunc d l) (trunc d (fun i=>β i^2)) (powerRate τ γ) noise.variance s n := by
  let vals:=fun j : Fin d=>l j
  let D:=diagonalSpectrum vals (fun j=>hl j)
  let w:=initialError β d
  let I:=fun i=>β i^2
  obtain ⟨axis,mom⟩:=finite_axes l β hl d
  change D.lam=trunc d l at axis
  change (fun i=>proj (D.basis i) w^2)=trunc d I at mom
  have st:Summable D.lam:=axis.symm ▸ trunc_summable l d
  have tracele:(∑' i,D.lam i) ≤ ∑' i,l i:=st.tsum_le_tsum (fun i=>by rw [axis];exact trunc_le hl d i) tr
  have cc:τ*(∑' i,D.lam i) ≤ 1/2:=(mul_le_mul_of_nonneg_left tracele ht.le).trans cap
  have sums:=D.spec_sum w
  have ineq:cov (diagonalLaw vals) w w ≤ noise.variance:=by
    rw [←sums.tsum_eq]
    refine (sums.summable.tsum_le_tsum (g:=fun j=>l j*I j) (fun j=>?_ ) en).trans init
    change D.lam j*((fun i=>proj (D.basis i) w^2) j) ≤ _
    rw [axis,mom]
    exact mul_le_mul (trunc_le hl d j) (trunc_le (fun i=>sq_nonneg (β i)) d j)
      (trunc_pos (fun i=>sq_nonneg (β i)) d j) (hl j)
  have eq:=(D.online_unequal_bound (diagonal_center vals) noise w ht hg hh st cc ineq hs hn).1
  change _ = spectralRisk D.lam (fun i=>proj (D.basis i) w^2) _ _ _ _ at eq
  rw [axis,mom] at eq
  exact eq

theorem projected_gaussian_limit (l β : ℕ→ℝ) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
    {τ γ : ℝ} (ht : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2) (hl : ∀ i,0 ≤ l i) (tr : Summable l)
    (en : Summable (fun i=>l i*(β i)^2)) (cap : τ*(∑' i,l i) ≤ 1/2) (init : energyInf l (fun i=>β i^2) ≤ noise.variance)
    {s n : ℕ} (hs : 0<s) (hn : 1<n) :
    Tendsto (projectionRisk l β (powerRate τ γ) N noise.variance s n) atTop
      (𝓝 (spectralRisk l (fun i=>β i^2) (powerRate τ γ) noise.variance s n)) := by
  have H:=finite_dimensional_limit l (fun i=>β i^2) ht hg hh noise.nonneg hl (fun i=>sq_nonneg _) tr en cap init hs hn
  exact H.congr fun d=>(projection_risk_eq l β noise ht hg hh hl tr en cap init hs hn d).symm
end
end Recurrent.Anytime.Gaussian
