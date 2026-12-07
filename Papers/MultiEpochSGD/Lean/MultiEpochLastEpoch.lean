import Papers.MultiEpochSGD.Lean.MultiEpochActualLimit
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {d n : ℕ}

theorem size_smul (a : ℝ) (u : Vec d) : vsize (a • u)=|a| * vsize u := by
  simp only [vsize,venergy,Pi.smul_apply,smul_eq_mul,mul_pow,←mul_sum,sqrt_mul (sq_nonneg a),sqrt_sq_eq_abs]

theorem rank_op (x : Vec d) : OpBound (rowH x) (venergy x) := by
  intro u;have A:=sqrt_le_sqrt (frob_vec_energy (rowH x) u)
  rwa [sqrt_mul (frob_pos _),frob_rank_one,sqrt_sq (vpos _)] at A

theorem step_floor (x u : Vec d) {η D : ℝ} (he : 0 ≤ η) (cap : venergy x ≤ D^2) :
    (1-η*D^2)*vsize u ≤ vsize (rowA η x *ᵥ u) := by
  let v:=(η • rowH x) *ᵥ u
  have E:rowA η x *ᵥ u+v=u:=by rw [rowA,sub_mulVec,one_mulVec];exact sub_add_cancel _ _
  have B:=vsize_triangle (rowA η x *ᵥ u) v;rw [E] at B
  have V:vsize v ≤ η*(D^2*vsize u):=by
    dsimp only [v];rw [smul_mulVec,size_smul,abs_of_nonneg he]
    exact mul_le_mul_of_nonneg_left ((rank_op x).increase cap _) he
  nlinarith only [B,V]

theorem chron_floor {I : Type*} (A : I→Sq d) (q : ℝ) (q0 : 0 ≤ q)
    (floor : ∀ i u,q*vsize u ≤ vsize (A i *ᵥ u)) (s : List I) (u : Vec d) :
    q^s.length*vsize u ≤ vsize (chron A s *ᵥ u) := by
  induction s generalizing u with
  | nil=>simp [chron]
  | cons h t ih=>
    rw [chron,←mulVec_mulVec,List.length_cons,pow_succ,mul_assoc]
    exact (mul_le_mul_of_nonneg_left (floor h u) (pow_nonneg q0 _)).trans (ih _)

theorem coeff_size (x : Fin n→Vec d) (η D : ℝ) (he : 0 ≤ η) (cap : ∀ i,venergy (x i) ≤ D^2)
    (stable : η*D^2 ≤ 2) (s : List (Fin n)) (c : Coeff d n) (i : Fin n) :
    vsize ((s.foldl (coeffStep x η) c).gain i) ≤ vsize (c.gain i)+s.length*(η*|D|) := by
  have step (j) (y : Coeff d n) : vsize ((coeffStep x η y j).gain i) ≤ vsize (y.gain i)+η*|D|:=by
    change vsize (rowA η (x j) *ᵥ y.gain i+(if i=j then η • x j else 0)) ≤ _
    have H:=sqrt_le_sqrt (row_contractive (x j) he ((mul_le_mul_of_nonneg_left (cap j) he).trans stable) (y.gain i))
    refine (vsize_triangle _ _).trans (add_le_add H ?_)
    split_ifs
    · rw [size_smul,abs_of_nonneg he];exact mul_le_mul_of_nonneg_left ((sqrt_le_sqrt (cap j)).trans_eq (sqrt_sq_eq_abs D)) he
    · simp [vsize,venergy,mul_nonneg he (abs_nonneg D)]
  induction s generalizing c with
  | nil=>simp
  | cons j t ih=>
    rw [List.foldl_cons,List.length_cons];apply (ih _).trans
    push_cast;linarith only [step j c]

theorem test_bias_floor (lam : Vec d) {μ : ℝ} (h : ∀ i,μ ≤ lam i) (u : Vec d) :
    μ/2*venergy u ≤ testBias lam u := by
  have H:=sum_le_sum (s:=univ) (fun i _=>mul_le_mul_of_nonneg_right (h i) (sq_nonneg (u i)))
  rw [←mul_sum] at H;unfold testBias venergy;nlinarith only [H]

theorem test_bias_add_lower (lam : Vec d) (h : ∀ i,0 ≤ lam i) (u v : Vec d) :
    (1/2:ℝ)*testBias lam v-testBias lam u ≤ testBias lam (u+v) := by
  have each (i): (1/2:ℝ)*(lam i*(v i)^2)-lam i*(u i)^2 ≤ lam i*((u+v) i)^2:=by
    simp only [Pi.add_apply];nlinarith only [mul_nonneg (h i) (sq_nonneg (2*u i+v i))]
  have H:=sum_le_sum (s:=univ) (fun i _=>each i)
  rw [sum_sub_distrib,←mul_sum] at H;unfold testBias;nlinarith only [H]

def gains (x : Fin n→Vec d) (η : ℝ) (s : List (Fin n)) :=
  (s.foldl (coeffStep x η) (coeffStart (0:Vec d))).gain

theorem variance_by_row (x : Fin n→Vec d) (lam : Vec d) (η v : ℝ) (s : List (List (Fin n))) (lp : ∀ i,0 ≤ lam i) :
    conditionalVariance x (axisFactor lam) η v s=v*∑ i,testBias lam (gains x η s.flatten i) := by
  have eq (a : Vec d) (l) : (axisFactor lam l ⬝ᵥ a)^2=lam l*(a l)^2:=by simp [axisFactor,mul_pow,sq_sqrt (lp l)]
  change v/2*(∑ l,∑ i,(axisFactor lam l ⬝ᵥ gains x η s.flatten i)^2)=_
  simp_rw [eq,testBias];rw [sum_comm];simp_rw [←mul_sum];ring
end
end Recurrent.MultiEpoch
