import Papers.MultiEpochSGD.Lean.MultiEpochShuffle
import Mathlib.MeasureTheory.Integral.Bochner.Basic
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset MeasureTheory
open scoped BigOperators
/-- Second moment of a linear combination, without assuming independent summands. -/
theorem combination_risk {Ω I : Type*} [MeasurableSpace Ω] [Fintype I] (P : Measure Ω)
    [IsProbabilityMeasure P] (Z : I→Ω→ℝ) (w : I→ℝ) (b : ℝ)
    (hi : ∀ i,Integrable (Z i) P) (hij : ∀ i j,Integrable (fun x=>Z i x*Z j x) P)
    (hmean : ∀ i,∫ x,Z i x ∂P=0) :
    (∫ x,(b+∑ i,w i*Z i x)^2 ∂P)=b^2+∑ i,∑ j,(w i*w j)*(∫ x,Z i x*Z j x ∂P) := by
  let f (x : Ω):=∑ i,w i*Z i x
  have intf : Integrable f P:=integrable_finsetSum _ (fun i _=>(hi i).const_mul _)
  have ex (x : Ω) : f x*f x=∑ i,∑ j,(w i*w j)*(Z i x*Z j x) := by
    dsimp [f];rw [sum_mul];apply sum_congr rfl;intro i _;rw [mul_sum];apply sum_congr rfl;intro j _;ring
  have intg : Integrable (fun x=>f x*f x) P := by
    simp_rw [ex];exact integrable_finsetSum _ (fun i _=>integrable_finsetSum _ (fun j _=>(hij i j).const_mul _))
  have g : (∫ x,f x*f x ∂P)=∑ i,∑ j,(w i*w j)*(∫ x,Z i x*Z j x ∂P) := by
    simp_rw [ex];rw [integral_finsetSum _ (fun i _=>integrable_finsetSum _ (fun j _=>(hij i j).const_mul _))]
    apply sum_congr rfl;intro i _;rw [integral_finsetSum _ (fun j _=>(hij i j).const_mul _)]
    simp only [integral_const_mul]
  have m : (∫ x,f x ∂P)=0 := by
    unfold f;rw [integral_finsetSum _ (fun i _=>(hi i).const_mul _)];simp [integral_const_mul,hmean]
  have xx (x : Ω) : (b+f x)^2=b^2+(2*b)*f x+f x*f x := by ring
  change (∫ x,(b+f x)^2 ∂P)=_
  have intc : Integrable (fun _ : Ω=>b^2) P := integrable_const _
  have intm : Integrable (fun x=>2*b*f x) P := intf.const_mul _
  have intcm : Integrable (fun x=>b^2+2*b*f x) P := intc.add intm
  simp_rw [xx];rw [integral_add intcm intg,integral_add intc intm,integral_const_mul,m,g]
  simp

/-- At fixed scalar Hessian, averaging the exact linear trajectory with the label
covariances of uniform independent shuffles gives this Gram matrix. -/
theorem shuffled_second {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    {k n : ℕ} (Z : Fin k × Fin n→Ω→ℝ) (g h : ℕ→ℝ) (b η v : ℝ)
    (hi : ∀ i,Integrable (Z i) P) (hij : ∀ i j,Integrable (fun x=>Z i x*Z j x) P)
    (hmean : ∀ i,∫ x,Z i x ∂P=0)
    (cov : ∀ i j, (∫ x,Z i x*Z j x ∂P)=v*collision n i.1 j.1 i.2 j.2) :
    (∫ x,(b+∑ i : Fin k × Fin n,(η*g i.1*h i.2)*Z i x)^2 ∂P)
    =b^2+η^2*v*shuffleVariance g h k n := by
  rw [combination_risk P Z _ b hi hij hmean];simp_rw [cov]
  congr 1
  simp only [Fintype.sum_prod_type]
  unfold shuffleVariance
  simp only [←Fin.sum_univ_eq_sum_range]
  rw [mul_sum];apply sum_congr rfl;intro e _
  rw [sum_comm,mul_sum];apply sum_congr rfl;intro f _
  simp only [mul_sum];apply sum_congr rfl;intro i _
  apply sum_congr rfl;intro j _;ring

theorem scalar_terms {l η : ℝ} (hl : 0<l) (he : 0<η) (hu : η*l ≤ 1) (θ v : ℝ) (k n : ℕ) (hn : 0<n) :
    let q:=1-η*l
    l/2*((q^(k*n)*θ)^2+η^2*(l*v)*shuffleVariance (fun e=>(q^n)^e) (fun i=>q^i) k n)
      = biasEach l θ η k n+crossEach l v η k n+withinEach l v η k n := by
  let q:=1-η*l
  have q0 : 0 ≤ q := by dsimp [q];linarith
  have q1 : q<1 := by dsimp [q];nlinarith only [mul_pos he hl]
  dsimp only
  rw [scalar_geometric q0 q1 k n hn]
  unfold biasEach crossEach withinEach
  change l/2*((q^(k*n)*θ)^2+η^2*(l*v)*((1-(q^(k*n))^2)/(1-q^2)+
    (2*(1-q^(k*n))*(q^n-q^(k*n))/(1+q^n))/((n:ℝ)*(1-q)^2)))=_
  change _=l*θ^2*q^(2*k*n)/2+v/n*(1-q^(k*n))*(q^n-q^(k*n))/(1+q^n)+η*v/2*l*(1-q^(2*k*n))/(2-η*l)
  have X : 2*k*n=(k*n)*2 := by ring
  simp only [X,pow_mul q (k*n) 2]
  have qd : 1-q=η*l := by dsimp [q];ring
  have qe : 1-q^2=(η*l)*(2-η*l) := by dsimp [q];ring
  rw [qd,qe]
  have N : (n:ℝ)≠0:=by exact_mod_cast hn.ne'
  have A : 1+q^n≠0:=(by positivity : 0<1+q^n).ne'
  field_simp [N,A,he.ne',hl.ne',show 2-η*l≠0 by linarith]
  ring
end
end Recurrent.MultiEpoch
