import Papers.MultiEpochSGD.Lean.MultiEpochBlockTail
import Papers.MultiEpochSGD.Lean.MultiEpochFullRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {d : ℕ}

def OpBound (A : Sq d) (c : ℝ) := ∀ u,vsize (A *ᵥ u) ≤ c*vsize u

theorem vsize_triangle (x y : Vec d) : vsize (x+y) ≤ vsize x+vsize y := by
  have E : venergy (x+y)=venergy x+2*(x ⬝ᵥ y)+venergy y:=by
    simp only [venergy,dotProduct,Pi.add_apply,Finset.mul_sum,←sum_add_distrib]
    apply sum_congr rfl;intro i _;ring
  have C: x ⬝ᵥ y ≤ vsize x*vsize y:=(le_abs_self _).trans (dot_bound x y)
  apply (sq_le_sq₀ (sqrt_nonneg _) (add_nonneg (sqrt_nonneg _) (sqrt_nonneg _))).mp
  have X : (vsize x)^2=venergy x:=sq_sqrt (vpos _)
  have Y : (vsize y)^2=venergy y:=sq_sqrt (vpos _)
  rw [sq_sqrt (vpos _),E]
  change _ ≤ (vsize x+vsize y)^2
  nlinarith only [X,Y,C]

theorem OpBound.prod {A B : Sq d} {c b : ℝ} (a : OpBound A c) (bb : OpBound B b) (hc : 0 ≤ c) :
    OpBound (A*B) (c*b) := by
  intro u;rw [←mulVec_mulVec,mul_assoc]
  exact (a _).trans (mul_le_mul_of_nonneg_left (bb _) hc)

theorem OpBound.plus {A B : Sq d} {c b : ℝ} (a : OpBound A c) (bb : OpBound B b) :
    OpBound (A+B) (c+b) := by
  intro u;rw [add_mulVec,add_mul];exact (vsize_triangle _ _).trans (add_le_add (a u) (bb u))

theorem OpBound.power {A : Sq d} {c : ℝ} (a : OpBound A c) (hc : 0 ≤ c) (t : ℕ) :
    OpBound (A^t) (c^t) := by
  induction t with
  | zero=>intro u;simp
  | succ t ih=>rw [pow_succ,pow_succ];exact ih.prod a (pow_nonneg hc t)

theorem OpBound.increase {A : Sq d} {c b : ℝ} (a : OpBound A c) (h : c ≤ b) : OpBound A b :=
  fun u=>(a u).trans (mul_le_mul_of_nonneg_right h (sqrt_nonneg _))

theorem entry_op {M : Sq d} {e : ℝ} (he : 0 ≤ e) (h : ∀ i j,|M i j| ≤ e) :
    OpBound M (d*e) := by
  have s (i j) : (M i j)^2 ≤ e^2:=by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h i j) 2
  have F : frob2 M ≤ ((d:ℝ)*e)^2:=by
    refine (sum_le_sum (s:=univ) (fun j _=>sum_le_sum (s:=univ) (fun i _=>s i j))).trans_eq ?_
    simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul];ring
  intro u;apply (sqrt_le_sqrt (frob_vec_energy M u)).trans
  rw [sqrt_mul (frob_pos _)];apply mul_le_mul_of_nonneg_right _ (sqrt_nonneg _)
  exact (sqrt_le_sqrt F).trans_eq (sqrt_sq (by positivity))

theorem diagonal_op (q : Vec d) {b : ℝ} (hb : 0 ≤ b) (h : ∀ i,|q i| ≤ b) : OpBound (diagonal q) b := by
  intro u;apply (sq_le_sq₀ (sqrt_nonneg _) (mul_nonneg hb (sqrt_nonneg _))).mp
  rw [sq_sqrt (vpos _),mul_pow,sq_sqrt (vpos _),venergy,venergy,mul_sum]
  apply sum_le_sum;intro i _;rw [mulVec_diagonal,mul_pow]
  exact mul_le_mul_of_nonneg_right (by simpa using pow_le_pow_left₀ (abs_nonneg _) (h i) 2) (sq_nonneg _)

/-- Perturbing every chronological subproduct relative to its population
decay controls the whole product, including repeated original samples. -/
theorem relative_product {I : Type*} (A : I→Sq d) (R : Sq d) (α h : ℝ) (ha : 0 ≤ α) (hh : 0 ≤ h)
    (r : OpBound R α) (bs : List (List I))
    (ok : ∀ t∈bs,OpBound (chron A t-R^t.length) (α^t.length*h)) :
    OpBound (chron A bs.flatten-R^bs.flatten.length) (α^bs.flatten.length*((1+h)^bs.length-1)) := by
  induction bs with
  | nil=>intro u;simp [chron,vsize,venergy]
  | cons head tail ih=>
    let a:=chron A head;let b:=chron A tail.flatten
    let x:=R^head.length;let y:=R^tail.flatten.length
    let s:=α^head.length;let t:=α^tail.flatten.length
    let m:=tail.length
    have H:OpBound (a-x) (s*h):=ok head (by simp)
    have T:OpBound (b-y) (t*((1+h)^m-1)):=ih (fun l hl=>ok l (List.mem_cons_of_mem _ hl))
    have S:OpBound a (s*(1+h)):=by
      have E:=H.plus (r.power ha head.length)
      change OpBound (a-x+x) (s*h+α^head.length) at E
      simpa only [sub_add_cancel,show s*h+α^head.length=s*(1+h) by dsimp only [s];ring] using E
    have cm:1 ≤ (1+h)^m:=one_le_pow₀ (by linarith)
    have tb:=T.prod S (mul_nonneg (pow_nonneg ha _) (sub_nonneg.mpr cm))
    have tx:OpBound y t:=r.power ha _
    have G:=tb.plus (tx.prod H (pow_nonneg ha _))
    rw [show (b-y)*a+y*(a-x)=b*a-y*x by noncomm_ring] at G
    simp only [List.flatten_cons,List.length_append,chron_append,List.length_cons]
    rw [Nat.add_comm head.length tail.flatten.length,pow_add,pow_add]
    refine G.increase (le_of_eq ?_);dsimp only [s,t,m];rw [pow_succ (1+h)];ring

theorem risk_lipschitz (lam : Vec d) {L : ℝ} (hL : 0 ≤ L) (hl : ∀ i,|lam i| ≤ L) (u v : Vec d) :
    |testBias lam u-testBias lam v| ≤ L/2*vsize (u-v)*(vsize u+vsize v) := by
  have E : testBias lam u-testBias lam v=(1/2:ℝ)*((u-v) ⬝ᵥ (diagonal lam *ᵥ (u+v))):=by
    rw [testBias,testBias,←mul_sub,←sum_sub_distrib];congr 1;unfold dotProduct
    apply sum_congr rfl;intro i _;rw [mulVec_diagonal];simp only [Pi.sub_apply,Pi.add_apply];ring
  rw [E,abs_mul,abs_of_nonneg (by norm_num : (0:ℝ) ≤ 1/2)]
  have C: vsize (diagonal lam *ᵥ (u+v)) ≤ L*(vsize u+vsize v):=
    (diagonal_op lam hL hl _).trans (mul_le_mul_of_nonneg_left (vsize_triangle u v) hL)
  refine (mul_le_mul_of_nonneg_left ((dot_bound _ _).trans (mul_le_mul_of_nonneg_left C (sqrt_nonneg _))) (by norm_num : (0:ℝ) ≤ 1/2)).trans_eq ?_
  ring
end
end Recurrent.MultiEpoch
