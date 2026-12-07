import Papers.MultiEpochSGD.Lean.MultiEpochBoundedOnePass
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset MeasureTheory
open scoped BigOperators

theorem outer_action {d : ℕ} (x u : Vec d) : (Matrix.vecMulVec x x).mulVec u=(x ⬝ᵥ u) • x := by
  ext j
  change (∑ i,x j*x i*u i)=(∑ i,x i*u i)*x j
  rw [sum_mul];apply sum_congr rfl;intro i _;ring

/-- Error-space step. The published affine recurrence with only xi*x in the shift
holds for w minus the teacher. The ordinary parameter update uses the whole label. -/
theorem centered_sample_step {d : ℕ} (x w truth : Vec d) (z η : ℝ) :
    act (sampleStep x (x ⬝ᵥ truth+z) η) w-truth=act (sampleStep x z η) (w-truth) := by
  let A:Sq d:=1-η • Matrix.vecMulVec x x
  have B:A.mulVec truth=truth-(η*(x ⬝ᵥ truth)) • x:=by
    dsimp only [A];rw [sub_mulVec,one_mulVec,smul_mulVec,outer_action,smul_smul]
  change A.mulVec w+(fun j=>η*(x ⬝ᵥ truth+z)*x j)-truth =
    A.mulVec (w-truth)+(fun j=>η*z*x j)
  rw [mulVec_sub,B];ext j;simp;ring

/-- Each column stores the response to the noise of one original data row.
A repeated visit updates the same column, including when its Hessian fails to commute
with an intervening Hessian. -/
structure Coeff (d n : ℕ) where
  bias : Vec d
  gain : Fin n→Vec d
def coeffStart {d n : ℕ} (e : Vec d) : Coeff d n := ⟨e,fun _=>0⟩
def coeffStep {d n : ℕ} (x : Fin n→Vec d) (η : ℝ) (c : Coeff d n) (j : Fin n) : Coeff d n :=
  let A:=((sampleStep (x j) 0 η).mat)
  ⟨A.mulVec c.bias,fun i=>A.mulVec (c.gain i)+(if i=j then η • x j else 0)⟩
def coeffValue {d n : ℕ} (c : Coeff d n) (z : Fin n→ℝ) : Vec d :=
  c.bias+∑ i,z i • c.gain i

theorem coeff_step_value {d n : ℕ} (x : Fin n→Vec d) (η : ℝ) (c : Coeff d n) (j : Fin n) (z : Fin n→ℝ) :
    coeffValue (coeffStep x η c j) z=act (sampleStep (x j) (z j) η) (coeffValue c z) := by
  let A:Sq d := (sampleStep (x j) 0 η).mat
  let L:=Matrix.mulVecLin A
  have V (y : Vec d):L y=A.mulVec y:=rfl
  change A.mulVec c.bias+∑ i,z i • (A.mulVec (c.gain i)+(if i=j then η • x j else 0)) =
    L (c.bias+∑ i,z i • c.gain i)+(fun k=>η*z j*x j k)
  simp_rw [smul_add];rw [Finset.sum_add_distrib,map_add,map_sum];simp only [V,mulVec_smul]
  have F (i) : z i • (if i=j then η • x j else 0)=(if i=j then (z j*η) • x j else 0):=by
    by_cases h:i=j <;> simp [h,smul_smul]
  simp_rw [F];simp;ext k;simp;ring

/-- The order may contain any number of fixed permutations or even an arbitrary stream of row identifiers. -/
theorem coeff_path {d n : ℕ} (x : Fin n→Vec d) (η : ℝ) (e : Vec d) (order : List (Fin n)) (z : Fin n→ℝ) :
    coeffValue (order.foldl (coeffStep x η) (coeffStart e)) z=
       order.foldl (fun w j=>act (sampleStep (x j) (z j) η) w) e := by
  have all (c : Coeff d n) :
      coeffValue (order.foldl (coeffStep x η) c) z=
        order.foldl (fun w j=>act (sampleStep (x j) (z j) η) w) (coeffValue c z) := by
    induction order generalizing c with
    | nil=>rfl
    | cons j js ih=>simp only [List.foldl_cons,ih,coeff_step_value]
  simpa [coeffValue,coeffStart] using all (coeffStart e)

theorem coeff_proj {d n : ℕ} (u : Vec d) (c : Coeff d n) (z : Fin n→ℝ) :
    u ⬝ᵥ coeffValue c z = u ⬝ᵥ c.bias+∑ i,(u ⬝ᵥ c.gain i)*z i := by
  rw [coeffValue,dotProduct_add]
  simp only [dotProduct,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,Finset.sum_mul]
  rw [Finset.sum_comm];apply congrArg (_+·);apply sum_congr rfl;intro i _;apply sum_congr rfl;intro k _;ring

/-- Conditional on design and reshuffles, no Gaussian assumption on label noise is
needed. The full response is calculated before taking second moments. -/
theorem conditional_probe {d n : ℕ} {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (x : Fin n→Vec d) (η : ℝ) (e u : Vec d) (order : List (Fin n)) (Z : Fin n→Ω→ℝ) (v : Fin n→ℝ)
    (lp : ∀ i,MemLp (Z i) 2 P) (mean : ∀ i,(∫ w,Z i w ∂P)=0)
    (cov : ∀ i j,(∫ w,Z i w*Z j w ∂P)=if i=j then v i else 0) :
    let c:=order.foldl (coeffStep x η) (coeffStart e)
    let w:=fun o=>order.foldl (fun t j=>act (sampleStep (x j) (Z j o) η) t) e
    (∫ o,(u ⬝ᵥ (w o))^2 ∂P)=(u ⬝ᵥ c.bias)^2+∑ i,v i*(u ⬝ᵥ c.gain i)^2 := by
  let c:=order.foldl (coeffStep x η) (coeffStart e)
  let w:=fun o=>order.foldl (fun t j=>act (sampleStep (x j) (Z j o) η) t) e
  have idf (o) : u ⬝ᵥ (w o)=u ⬝ᵥ c.bias+∑ i,(u ⬝ᵥ c.gain i)*Z i o := by
    change u ⬝ᵥ (order.foldl _ e)=_
    rw [←coeff_path x η e order (fun i=>Z i o),coeff_proj]
  change (∫ o,(u ⬝ᵥ (w o))^2 ∂P)=(u ⬝ᵥ c.bias)^2+∑ i,v i*(u ⬝ᵥ c.gain i)^2
  simp_rw [idf]
  rw [combination_risk P Z _ _ (fun i=>(lp i).integrable (by norm_num)) (fun i j=>(lp i).integrable_mul (lp j)) mean]
  simp_rw [cov]
  simp [mul_ite,sq];apply sum_congr rfl;intro i _;ring
end
end Recurrent.MultiEpoch
