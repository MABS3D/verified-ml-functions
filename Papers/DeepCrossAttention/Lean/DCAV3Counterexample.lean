import Papers.DeepCrossAttention.Lean.DCAGatedClasses
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.Matrix.Notation

/-! Test of the last inclusion of Theorem 4.1 for the literal shared-gate
architecture in sec. 3, T=1, d=3, rank at most one. -/
namespace Recurrent.DCA.V3
noncomputable section
open scoped BigOperators
open Submodule Module
abbrev V := Vec 3
abbrev Cov := V →ₗ[ℝ] ℝ
def diag (b : V) : V →ₗ[ℝ] V := (Matrix.diagonal b).mulVecLin
def e₁ : V := Pi.single 0 1
def e₂ : V := Pi.single 1 1
def target (x : V) : V := (x 1) • e₁ + max (x 0) 0 • x
def first (b : V) (a u : Cov) (x : V) : ℝ := u (diag b x + max (a x) 0 • x)
def output (D C v : V) (w : Cov) (y : V → ℝ) (x : V) : V :=
  diag D x + max (w x) 0 • x + y x • diag C v + (max (w (y x • v)) 0 * y x) • v

private theorem complementary_covector (a b : V) :
    ∃ (L : Cov) (p : V), L a = 0 ∧ L b = 0 ∧ L p = 1 := by
  classical
  let f : Fin 2 → V := ![a,b]
  let S := Submodule.span ℝ (Set.range f)
  have hc : Module.finrank ℝ S ≤ 2 := by
    change (Set.range f).finrank ℝ ≤ 2
    simpa using (finrank_range_le_card (R:=ℝ) f)
  have htop : S ≠ ⊤ := by
    intro ht
    rw [ht] at hc
    norm_num [V,Vec,finrank_pi_fintype] at hc
  obtain ⟨p,hp⟩ : ∃ p : V, p ∉ S := by
    by_contra! h
    exact htop (top_unique fun x _ => h x)
  obtain ⟨l,hl⟩ := Projective.exists_dual_eq_one ℝ (x:=S.mkQ p) (by simpa using hp)
  have ha : a ∈ S := Submodule.subset_span ⟨0,rfl⟩
  have hb : b ∈ S := Submodule.subset_span ⟨1,rfl⟩
  refine ⟨l.comp S.mkQ,p,?_,?_,hl⟩
  · change l (Submodule.Quotient.mk a) = 0
    rw [(Submodule.Quotient.mk_eq_zero S).2 ha, map_zero]
  · change l (Submodule.Quotient.mk b) = 0
    rw [(Submodule.Quotient.mk_eq_zero S).2 hb, map_zero]

private theorem pos_neg (r : ℝ) : max r 0-max (-r) 0=r := by
  rcases le_total 0 r with h|h
  · simp [max_eq_left h,max_eq_right (neg_nonpos.mpr h)]
  · simp [max_eq_right h,max_eq_left (neg_nonneg.mpr h)]

/-- The extra source lives on a line and its static read lives on a second
line. A covector killing both forces the final shared gate to be x ↦ x₁. -/
theorem gate_forced (D C v : V) (w : Cov) (y : V → ℝ)
    (h : ∀ x, output D C v w y x = target x) : ∀ x, w x = x 0 := by
  obtain ⟨L,p,hv,hc,hp⟩ := complementary_covector v (diag C v)
  have eqn (x : V) := congrArg L (h x)
  simp only [output,target,map_add,map_smul,smul_eq_mul,hc,hv,mul_zero,add_zero] at eqn
  have dbl (s : ℝ) : max (2*s) 0 = 2*max s 0 := by rw [mul_max_of_nonneg _ _ (by norm_num),mul_zero]
  have cancel (x : V) : max (w x) 0 * L x = max (x 0) 0 * L x := by
    have hh := eqn ((2:ℝ) • x)
    simp only [map_smul,Pi.smul_apply,smul_eq_mul,dbl] at hh
    nlinarith only [eqn x,hh]
  have outside (x : V) (hx : L x ≠ 0) : w x = x 0 := by
    have h₁ := mul_right_cancel₀ hx (cancel x)
    have h₂ := mul_right_cancel₀ (show L (-x) ≠ 0 by simpa using hx) (cancel (-x))
    simp only [map_neg,Pi.neg_apply] at h₂
    linarith only [pos_neg (w x),pos_neg (x 0),h₁,h₂]
  intro x
  by_cases hx : L x = 0
  · have hh := outside (x+p) (by simp [hx,hp])
    have hpp := outside p (by simp [hp])
    simp only [map_add,Pi.add_apply] at hh
    linarith
  · exact outside x hx

/-- On the positive input ray the first-layer scalar is a polynomial of
degree at most two. The shared final ReLU cannot map it to the identity
on the entire line in an off-diagonal coordinate. -/
theorem ray_obstruction (b A B : ℝ) (z : ℝ → ℝ)
    (h : ∀ t, b*z t + max (z t) 0*z t = t)
    (hq : ∀ t, 0 ≤ t → z t = A*t + B*t^2) : False := by
  have hb : 0 < b := by
    by_contra! hn
    let t := -(b^2)-1
    have ht := h t
    by_cases hz : 0 ≤ z t
    · rw [max_eq_left hz] at ht
      dsimp [t] at ht ⊢
      nlinarith [sq_nonneg (2*z t+b),sq_nonneg b]
    · rw [max_eq_right (le_of_not_ge hz),zero_mul,add_zero] at ht
      have hh := mul_nonneg_of_nonpos_of_nonpos hn (le_of_not_ge hz)
      dsimp [t] at ht
      nlinarith [sq_nonneg b]
  have eqn (t : ℝ) (ht : 0 < t) : b*(A*t+B*t^2)+(A*t+B*t^2)^2=t := by
    have hz : 0 ≤ z t := by
      by_contra! hn
      have hh := h t
      rw [max_eq_right hn.le,zero_mul,add_zero] at hh
      linarith [mul_nonpos_of_nonneg_of_nonpos hb.le hn.le]
    have hh := h t
    rw [max_eq_left hz,hq t ht.le] at hh
    nlinarith only [hh]
  have h1 := eqn 1 (by norm_num)
  have h2 := eqn 2 (by norm_num)
  have h3 := eqn 3 (by norm_num)
  have h4 := eqn 4 (by norm_num)
  have hb0 : B^2=0 := by linear_combination h4/24 - h3/6 + h2/4 - h1/6
  have : B=0 := by nlinarith
  subst B
  have ha0 : A^2=0 := by linear_combination h2/2-h1
  have : A=0 := by nlinarith
  subst A
  norm_num at h1
theorem diag_at (B x : V) (i : Fin 3) : diag B x i = B i * x i := by
  change (∑ j, Matrix.diagonal B i j * x j) = _
  simp [Matrix.diagonal_apply]

theorem e₂_zero : e₂ 0 = 0 := by simp [e₂]
theorem e₂_one : e₂ 1 = 1 := by simp [e₂]
theorem e₁_zero : e₁ 0 = 1 := by simp [e₁]

/-- Every rank-one factored sublayer, all static biases, and both shared ReLU
read vectors are quantified. The target is a member of the printed RHS
(D=0, M=e₁e₂ᵀ, w=e₁), with rank(M)=1<3. -/
theorem one_layer_impossible (b D C v : V) (a u w : Cov) :
    ¬ ∀ x, output D C v w (first b a u) x = target x := by
  intro h
  have hw := gate_forced D C v w _ h
  let z (t : ℝ) := first b a u (t • e₂) * v 0
  have eqn (t : ℝ) : C 0*z t + max (z t) 0*z t=t := by
    have hh := congrFun (h (t • e₂)) 0
    simp only [output,target,hw,diag_at,Pi.add_apply,Pi.smul_apply,smul_eq_mul,e₂_zero,e₂_one,
      e₁_zero,mul_zero,add_zero,zero_add,mul_one] at hh
    dsimp [z]
    linear_combination hh
  apply ray_obstruction (C 0) (u (diag b e₂)*v 0) (max (a e₂) 0 * u e₂ * v 0) z eqn
  intro t ht
  simp only [z,first,map_add,map_smul,smul_eq_mul]
  rw [show max (t * a e₂) 0 = t * max (a e₂) 0 by rw [mul_max_of_nonneg _ _ ht,mul_zero]]
  ring

theorem factor_one {M : Sq 3} (hr : M.rank ≤ 1) :
    ∃ (v : V) (u : Cov), ∀ z, M.mulVecLin z = u z • v := by
  classical
  by_cases hz : M.rank = 0
  · have hbot : M.mulVecLin.range = ⊥ := Submodule.finrank_eq_zero.mp hz
    have hm := LinearMap.range_eq_bot.mp hbot
    exact ⟨0,0,by simp [hm]⟩
  have hn : M.rank=1 := by omega
  let f := M.mulVecLin
  let b := Module.finBasis ℝ f.range
  let i : Fin (Module.finrank ℝ f.range) := ⟨0,by change 0 < M.rank; omega⟩
  let u : Cov := (b.coord i).comp f.rangeRestrict
  refine ⟨(b i : V),u,?_⟩
  intro z
  have he := b.sum_repr (f.rangeRestrict z)
  rw [Finset.sum_eq_single i] at he
  · exact (congrArg Subtype.val he).symm
  · intro j _ hj
    exact (hj (Fin.ext (by have := j.isLt; change j.val < M.rank at this; dsimp [i]; omega))).elim
  · simp

def cov (w : V) : Cov where
  toFun := dot w
  map_add' x y := by simp [dot,mul_add,Finset.sum_add_distrib]
  map_smul' t x := by
    change (∑ i, w i * (t*x i)) = t*(∑ i, w i * x i)
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- Literal §3 reads, one before the linear sublayer and one on the two
stored sources. Order here is newest first, initial input last. -/
def literal (M : Sq 3) (b D C a w x : V) : V :=
  let firstRead := grn3 ![b] ![x] a
  let middle := M.mulVecLin firstRead
  grn3 ![C,D] ![middle,x] w

theorem single_read (b a x : V) :
    grn3 ![b] ![x] a = diag b x + max (cov a x) 0 • x := by
  funext i
  simp [grn3,diag_at,cov,add_mul]

theorem literal_eq {M : Sq 3} (v : V) (u : Cov) (hf : ∀z, M.mulVecLin z=u z • v)
    (b D C a w x : V) :
    literal M b D C a w x = output D C v (cov w) (first b (cov a) u) x := by
  change grn3 ![C,D] ![M.mulVecLin (grn3 ![b] ![x] a),x] w = _
  rw [single_read,hf]
  change grn3 ![C,D] ![first b (cov a) u x • v,x] w = _
  funext i
  simp only [grn3,Fin.sum_univ_two,Matrix.cons_val_zero,Matrix.cons_val_one,
    output,Pi.add_apply,Pi.smul_apply,smul_eq_mul,diag_at]
  change (C i + max (dot w (first b (cov a) u x • v)) 0) * (first b (cov a) u x*v i) +
    (D i + max (dot w x) 0) * x i = _
  change _ = D i*x i+max (dot w x) 0*x i+first b (cov a) u x*(C i*v i) +
    (max (dot w (first b (cov a) u x • v)) 0 * first b (cov a) u x)*v i
  ring

theorem published_v3_counterexample (M : Sq 3) (hr : M.rank ≤ 1) (b D C a w : V) :
    ¬ ∀ x, literal M b D C a w x = target x := by
  obtain ⟨v,u,hf⟩ := factor_one hr
  intro h
  apply one_layer_impossible b D C v (cov a) u (cov w)
  intro x
  rw [← literal_eq v u hf]
  exact h x

def literalClass : Set (V → V) :=
  {f | ∃ (M : Sq 3) (b D C a w : V), M.rank ≤ 1 ∧ ∀ x, literal M b D C a w x = f x}
def statedFamily : Set (V → V) :=
  {f | ∃ (D : V) (M : Sq 3) (w : V), M.rank ≤ 1 ∧ f = reluWitness (Matrix.diagonal D) M w}

private theorem outer_apply (a b x : V) (i : Fin 3) :
    mv (Matrix.vecMulVec a b) x i = a i * dot b x := by
  unfold mv dot
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => mul_assoc _ _ _

theorem target_mem_stated : target ∈ statedFamily := by
  refine ⟨0,Matrix.vecMulVec e₁ e₂,e₁,Matrix.rank_vecMulVec_le ..,?_⟩
  funext x i
  have h0 : dot e₁ x = x 0 := by simp [dot,e₁,Fin.sum_univ_three]
  have h1 : dot e₂ x = x 1 := by simp [dot,e₂,Fin.sum_univ_three]
  simp [target,reluWitness,outer_apply,h0,h1,mul_comm]

/-- The asserted inclusion fails with r*=1<d=3, using both the literal forward
and the printed offset-plus-rank-one witness expression. -/
theorem stated_inclusion_false : ¬ statedFamily ⊆ literalClass := by
  intro hi
  obtain ⟨M,b,D,C,a,w,hm,he⟩ := hi target_mem_stated
  exact published_v3_counterexample M hm b D C a w he
end
end Recurrent.DCA.V3
