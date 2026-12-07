import Papers.MultiEpochSGD.Lean.MultiEpochDampedError
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

def testBias (lam u : Vec d) := (1/2:ℝ)*∑ i,lam i*(u i)^2
def biasRun (x : Ω→Vec d) (η : ℝ) : (t : ℕ)→(Fin t→Ω)→Vec d→Vec d
  | 0,_,u=>u
  | t+1,z,u=>biasRun x η t (fun i=>z i.succ) (act (sampleStep (x (z 0)) 0 η) u)
omit [MeasurableSpace Ω] in
theorem bias_product (x : Ω→Vec d) (η : ℝ) (t : ℕ) (z : Fin t→Ω) (u : Vec d) :
    biasRun x η t z u=(epochProd (fun w=>rowA η (x w)) t z).mulVec u := by
  induction t generalizing u with
  | zero=>simp [biasRun,epochProd]
  | succ t ih=>
    rw [biasRun,ih,epochProd,←mulVec_mulVec];congr 1
    ext j;simp [act,sampleStep,rowA,rowH]

theorem int_action (P : Measure Ω) [IsFiniteMeasure P] {A : Ω→Sq d} (a : BMat A) (u : Vec d) (i : Fin d) :
    (∫ w,(A w *ᵥ u) i ∂P)=(intMat P A *ᵥ u) i := by
  change (∫ w,∑ j,A w i j*u j ∂P)=∑ j,(∫ w,A w i j ∂P)*u j
  rw [integral_finsetSum _ (fun j _=>((a i j).int P).mul_const _)];simp only [integral_mul_const]

theorem centered_bias_exact (P : Measure Ω) [IsProbabilityMeasure P] {A : Ω→Sq d} (a : BMat A) (lam u : Vec d) :
    (∫ w,testBias lam (A w *ᵥ u) ∂P)-testBias lam (intMat P A *ᵥ u)=
      ∫ w,testBias lam ((A w-intMat P A) *ᵥ u) ∂P := by
  let R:=intMat P A
  let y:=fun w=>((A w-R) *ᵥ u)
  have by' (i): BVar (fun w=>y w i):=BVar.sum fun j=>((a.sub (BMat.constant R) i j).mul (BVar.constant (u j)))
  have orig (i):BVar (fun w=>(A w *ᵥ u) i):=BVar.sum fun j=>(a i j).mul (BVar.constant (u j))
  have cen (i) : (∫ w,y w i ∂P)=0:=by
    rw [show (∫ w,y w i ∂P)=(intMat P (fun w=>A w-R) *ᵥ u) i from int_action P (a.sub (BMat.constant R)) u i,
      int_mean_sub P a,zero_mulVec];rfl
  have E (i) : (∫ w,((A w *ᵥ u) i)^2 ∂P)=(∫ w,(y w i)^2 ∂P)+((R *ᵥ u) i)^2:=by
    have eq (w):(A w *ᵥ u) i=y w i+(R *ᵥ u) i:=by dsimp only [y];rw [sub_mulVec];simp
    simp_rw [eq,int_square_shift P (by' i),cen,mul_zero,add_zero]
  let Z:=fun w i=>(A w *ᵥ u) i
  change (∫ w,(1/2:ℝ)*∑ i,lam i*(Z w i)^2 ∂P)-(1/2:ℝ)*(∑ i,lam i*((R *ᵥ u) i)^2)=
    ∫ w,(1/2:ℝ)*∑ i,lam i*(y w i)^2 ∂P
  rw [integral_const_mul,integral_const_mul,integral_finsetSum _ (fun i _=>((orig i).square.int P).const_mul _),
    integral_finsetSum _ (fun i _=>((by' i).square.int P).const_mul _)]
  simp_rw [integral_const_mul,E,mul_add,sum_add_distrib];ring

theorem point_bias_bound (lam : Vec d) (h : ∀ i,lam i ≤ L) (u : Vec d) (A : Sq d) (lp : 0 ≤ L) :
    testBias lam (A *ᵥ u) ≤ (L/2*venergy u)*frob2 A := by
  unfold testBias;have E:=sum_le_sum (s:=univ) (fun i _=>mul_le_mul_of_nonneg_right (h i) (sq_nonneg ((A *ᵥ u) i)))
  rw [←mul_sum] at E
  have V:=mul_le_mul_of_nonneg_left (frob_vec_energy A u) lp
  change _ ≤ L*venergy (A *ᵥ u) at E
  nlinarith only [E,V]

/-- G.3 for one fresh epoch, with a precise nonasymptotic bound. The squared deviation
of the matrix product enters without a first-order cross term, since E[P]=R^N. -/
theorem onepass_bias_gap (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ : ℝ) (he : 0 ≤ η) (hm : 0 ≤ μ) (hc : η*D^2 ≤ 1) (μD : μ ≤ D^2)
    (lb : ∀ i,μ ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2) (u : Vec d) (t : ℕ) :
    let R:=intMat P (fun z=>rowA η (x z))
    let β:=1-η*μ*(2-η*D^2)
    let gap:=(∫ z,testBias lam (biasRun x η (t+1) z u) ∂(batchLaw P (t+1)))-testBias lam ((R^(t+1)) *ᵥ u)
    0 ≤ gap ∧ gap ≤ (D^2/2*venergy u)*((t+1:ℝ)*(η^2*D^4)*d*β^t) := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  let T:=epochProd A (t+1)
  let law:=batchLaw P (t+1)
  let U:=fun z=>T z-R^(t+1)
  have a:=bounded_rowA hx η
  have b:BMat T:=a.epoch _
  have ru:BMat U:=b.sub (BMat.constant (R^(t+1)))
  have eq:=centered_bias_exact law b lam u
  rw [iid_product_mean P a (t+1)] at eq
  have y (i) : BVar (fun z=>(U z *ᵥ u) i):=BVar.sum fun j=>(ru i j).mul (BVar.constant (u j))
  have obs:BVar (fun z=>testBias lam (U z *ᵥ u)) :=
    (BVar.constant (1/2:ℝ)).mul (BVar.sum fun i=>(BVar.constant (lam i)).mul (y i).square)
  dsimp only
  simp_rw [bias_product]
  change 0 ≤ (∫ z,testBias lam (T z *ᵥ u) ∂law)-testBias lam ((R^(t+1)) *ᵥ u) ∧ _
  rw [eq]
  constructor
  · exact integral_nonneg (fun z=>mul_nonneg (by norm_num) (sum_nonneg (fun i _=>mul_nonneg (hm.trans (lb i)) (sq_nonneg _))))
  · have H:=integral_mono (obs.int law) ((ru.energy.int law).const_mul (D^2/2*venergy u))
        (fun z=>point_bias_bound lam ub u (U z) (sq_nonneg D))
    rw [integral_const_mul] at H
    exact H.trans (mul_le_mul_of_nonneg_left (bounded_damped_error P x lam hx cov η D μ he hm hc μD lb ub bound t)
      (mul_nonneg (by positivity) (vpos _)))
end
end Recurrent.MultiEpoch
