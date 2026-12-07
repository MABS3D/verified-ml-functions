import Papers.MultiEpochSGD.Lean.MultiEpochIntegralProduct
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem BMat.transpose {A : Ω→Sq d} (a : BMat A) : BMat (fun w=>(A w).transpose) := fun i j=>a j i

def gramMap (P : Measure Ω) (A : Ω→Sq d) (G : Sq d) :=
  intMat P (fun z=>(A z).transpose*G*A z)
def gramRec (P : Measure Ω) (A : Ω→Sq d) (H : Sq d) : ℕ→Sq d
  | 0=>H
  | n+1=>gramMap P A (gramRec P A H n)

/-- Exact transfer of an arbitrary test quadratic, under the actual IID dataset law. -/
theorem iid_gram (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) (H : Sq d) (n : ℕ) :
    intMat (batchLaw P n) (fun z=>(epochProd A n z).transpose*H*epochProd A n z)=gramRec P A H n := by
  induction n with
  | zero=>ext i j;simp [intMat,epochProd,gramRec]
  | succ n ih=>
    let g:=fun t=>(epochProd A n t).transpose*H*epochProd A n t
    have hg:BMat g:=((a.epoch n).transpose.mul (BMat.constant H)).mul (a.epoch n)
    let f:=fun t=>(epochProd A (n+1) t).transpose*H*epochProd A (n+1) t
    have hf:BMat f:=((a.epoch (n+1)).transpose.mul (BMat.constant H)).mul (a.epoch (n+1))
    have eq (s : Ω) (t : Fin n→Ω) : f (Fin.cons s t)=(A s).transpose*g t*A s := by
      simp only [f,g,epochProd,Fin.cons_zero,Fin.cons_succ,transpose_mul,mul_assoc]
    have inner (s : Ω) : intMat (batchLaw P n) (fun t=>f (Fin.cons s t))=(A s).transpose*gramRec P A H n*A s := by
      simp_rw [eq]
      rw [int_right_mul (batchLaw P n) (A s) ((BMat.constant (A s).transpose).mul hg),
        int_left_mul (batchLaw P n) (A s).transpose hg,ih]
    ext i j
    change (∫ t,f t i j ∂(batchLaw P (n+1)))=_
    rw [integrate_tail P n (hf i j)]
    apply integral_congr_ae;exact Eventually.of_forall (fun s=>congrFun (congrFun (inner s) i) j)

theorem frob_trace (M : Sq d) : frob2 M=(M.transpose*M).trace := by
  simp [frob2,venergy,Matrix.trace,Matrix.diag,Matrix.mul_apply,sq]

theorem iid_energy_exact (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) (n : ℕ) :
    (∫ t,frob2 (epochProd A n t-(intMat P A)^n) ∂(batchLaw P n))=
      (gramRec P A 1 n).trace-frob2 ((intMat P A)^n) := by
  let T:=epochProd A n
  let law:=batchLaw P n
  have E:=int_centered_energy law (a.epoch n)
  rw [iid_product_mean P a n] at E
  refine E.trans ?_
  have eq (t) : frob2 (T t)=∑ j,((T t).transpose*T t) j j:=frob_trace _
  have g : BMat (fun t=>(T t).transpose*T t):=(a.epoch n).transpose.mul (a.epoch n)
  have I : (∫ t,frob2 (T t) ∂law)=(intMat law (fun t=>(T t).transpose*T t)).trace := by
    simp_rw [eq];exact integral_finsetSum _ (fun j _=>(g j j).int law)
  have H:=iid_gram P a (1:Sq d) n
  simp only [mul_one] at H
  change (∫ t,frob2 (T t) ∂law)-_=_
  rw [I,H]
end
end Recurrent.MultiEpoch
