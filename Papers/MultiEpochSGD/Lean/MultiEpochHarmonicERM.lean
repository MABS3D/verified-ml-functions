import Papers.MultiEpochSGD.Lean.MultiEpochEpochForcing
namespace Recurrent.MultiEpoch.Incremental
noncomputable section
open Real Finset Filter
open scoped BigOperators InnerProductSpace Topology
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Comparison for a harmonic contraction and a summable quadratic perturbation.
The constants apply to every prefix and every possible sequence of orderings. -/
theorem scalar_comparison (e : ℕ→ℝ) {a C : ℝ} (ap : 0<a) (au : a ≤ 1/4) (cp : 0 ≤ C)
    (ep : ∀ k,0 ≤ e k) (rec : ∀ k,e (k+1) ≤ (1-a/((k:ℝ)+1))*e k+C/((k:ℝ)+1)^2) :
    (∀ k,e k ≤ (e 0+4*C)/((k:ℝ)+1)^a) ∧ (∀ k,e k ≤ e 0+4*C) ∧ Tendsto e atTop (𝓝 0):=by
  let s:=fun k : ℕ=>(k:ℝ)+1
  let y:=fun k : ℕ=>e k+4*C/s k
  have sp (k) : 0<s k:=by dsimp only [s];positivity
  have s1 (k) : 1 ≤ s k:=by dsimp only [s];linarith only [Nat.cast_nonneg k (α:=ℝ)]
  have suc (k) : s (k+1)=s k+1:=by dsimp only [s];push_cast;ring
  have ey k : e k ≤ y k:=le_add_of_nonneg_right (div_nonneg (by positivity) (sp k).le)
  have bound (k) : y k*(s k)^a ≤ e 0+4*C:=by
    induction k with
    | zero=>simp [y,s]
    | succ k ih=>
      let v:=s k
      have vp:0<v:=sp k
      have v1:1 ≤ v:=s1 k
      have vp1:0<v+1:=by linarith
      have d:C/v^2+4*C/(v+1) ≤ (1-a/v)*(4*C/v):=by
        have h1:4*a*C ≤ C:=by nlinarith only [mul_le_mul_of_nonneg_right au cp]
        have h2:4*a*C*v ≤ C*v:=mul_le_mul_of_nonneg_right h1 vp.le
        have h3:=mul_le_mul_of_nonneg_left v1 cp
        field_simp [vp.ne',vp1.ne'];nlinarith only [h1,h2,h3]
      have h:y (k+1) ≤ (1-a/v)*y k:=by
        change e (k+1)+4*C/s (k+1) ≤ _*(e k+4*C/v)
        rw [suc k];have H:=rec k
        change e (k+1) ≤ (1-a/v)*e k+C/v^2 at H
        change e (k+1)+4*C/(v+1) ≤ _
        nlinarith only [H,d]
      have y0:= (ep k).trans (ey k)
      have V:=Real.add_one_le_exp (-a/v)
      have he:1-a/v ≤ exp (-a/v):=by simpa only [neg_div,sub_eq_add_neg,add_comm] using V
      have H:=h.trans (mul_le_mul_of_nonneg_right he y0)
      have P:=power_growth vp ap.le
      have Q:=mul_le_mul_of_nonneg_left P (exp_pos (-a/v)).le
      rw [←mul_assoc,←exp_add,show -a/v+a/v=0 by ring,exp_zero,one_mul] at Q
      have I:=mul_le_mul_of_nonneg_right H (rpow_nonneg vp1.le a)
      have J:=mul_le_mul_of_nonneg_right Q y0
      rw [suc];change y (k+1)*(v+1)^a ≤ _
      change y k*v^a ≤ _ at ih
      nlinarith only [I,J,ih]
  have A k : e k ≤ (e 0+4*C)/(s k)^a:=(le_div_iff₀ (rpow_pos_of_pos (sp k) _)).mpr
    ((mul_le_mul_of_nonneg_right (ey k) (rpow_nonneg (sp k).le a)).trans (bound k))
  refine ⟨A,fun k=>(A k).trans (div_le_self (by linarith only [ep 0,cp]) (one_le_rpow (s1 k) ap.le)),?_⟩
  have top:Tendsto s atTop atTop:=by apply tendsto_atTop_mono' atTop (Eventually.of_forall (fun (k : ℕ)=>show (k:ℝ) ≤ s k by dsimp only [s];linarith)) tendsto_natCast_atTop_atTop
  have lim:=((tendsto_rpow_neg_atTop ap).comp top).const_mul (e 0+4*C)
  apply squeeze_zero ep A
  simpa only [Function.comp_apply,Real.rpow_neg (sp _).le,div_eq_mul_inv,mul_zero] using lim

def readRow {n : ℕ} (f : Fin n→E) (s : Equiv.Perm (Fin n)) (i : ℕ) :=
  if hi:i<n then f (s ⟨i,hi⟩) else 0
omit [InnerProductSpace ℝ E] in
theorem sum_read {n : ℕ} (f : Fin n→E) (s : Equiv.Perm (Fin n)) :
    ∑ i∈range n,readRow f s i=∑ i,f i:=by
  rw [←Fin.sum_univ_eq_sum_range];simp only [readRow,Fin.is_lt,dif_pos,Fin.eta];exact Equiv.sum_comp s f
theorem sum_inner_read {n : ℕ} (f : Fin n→E) (s : Equiv.Perm (Fin n)) (u : E) :
    ∑ i∈range n,⟪u,readRow f s i⟫_ℝ^2=∑ i,⟪u,f i⟫_ℝ^2:=by
  rw [←Fin.sum_univ_eq_sum_range];simp only [readRow,Fin.is_lt,dif_pos,Fin.eta];exact Equiv.sum_comp s (fun i=>⟪u,f i⟫_ℝ^2)

def epochError {n : ℕ} (x g : Fin n→E) (order : ℕ→Equiv.Perm (Fin n)) (u : E) : ℕ→E
  | 0=>u
  | k+1=>walk (readRow x (order k)) (readRow g (order k)) (rate k n) (epochError x g order u k) n

theorem empirical_convergence {n : ℕ} (np : 0<n) (x g : Fin n→E) (order : ℕ→Equiv.Perm (Fin n)) (u : E)
    {μ G : ℝ} (mp : 0<μ) (gp : 0 ≤ G) (xb : ∀ i,‖x i‖ ≤ 1) (gb : ∀ i,‖g i‖ ≤ G)
    (center : ∑ i,g i=0) (coercive : ∀ v : E,(n:ℝ)*μ*‖v‖^2 ≤ ∑ i,⟪v,x i⟫_ℝ^2) :
    (∀ k,‖epochError x g order u k‖ ≤ (‖u‖+8*(n:ℝ)^2*G)/((k:ℝ)+1)^(min μ 1/(2*(n:ℝ)*((n:ℝ)+1)^2))) ∧
    (∀ k,‖epochError x g order u k‖ ≤ ‖u‖+8*(n:ℝ)^2*G) ∧
    Tendsto (epochError x g order u) atTop (𝓝 0) :=by
  let m:=min μ 1
  let a:=m/(2*(n:ℝ)*((n:ℝ)+1)^2)
  let C:=2*(n:ℝ)^2*G
  let e:=fun k=>‖epochError x g order u k‖
  have N:0<(n:ℝ):=by exact_mod_cast np
  have n1:1 ≤ (n:ℝ):=by exact_mod_cast np
  have P:0<m:=lt_min mp zero_lt_one
  have M:m ≤ 1:=min_le_right ..
  have ap:0<a:=by dsimp only [a];positivity
  have au:a ≤ 1/4:=by
    dsimp only [a];rw [div_le_iff₀ (by positivity)]
    have V:1 ≤ ((n:ℝ)+1)^2:=one_le_pow₀ (by linarith)
    have W:4 ≤ ((n:ℝ)+1)^2:=by nlinarith only [sq_nonneg ((n:ℝ)-1),n1]
    have H:=mul_le_mul_of_nonneg_right n1 (sq_nonneg ((n:ℝ)+1))
    nlinarith only [W,H,M]
  have recurrence : ∀ k : ℕ, e (k+1) ≤ (1-a/((k:ℝ)+1))*e k+C/((k:ℝ)+1)^2 := by
    intro k
    let x' := readRow x (order k)
    let g' := readRow g (order k)
    let w:=epochError x g order u k
    have B i (hi : i<n) : ‖x' i‖ ≤ 1 ∧ ‖g' i‖ ≤ G:=by simp only [x',g',readRow,dif_pos hi];exact ⟨xb _,gb _⟩
    have L:=epoch_linear_bound x' (rate k n) w np (l:=slowRate k n) (μ:=m) (by unfold slowRate;positivity) P.le
      (fun j hj=>by obtain ⟨b,c,_,l,_⟩:=rate_bounds (k:=k) np hj;exact ⟨b,c,(B j hj).1,l⟩) (by
        rw [show (∑ j∈range n,⟪w,x' j⟫_ℝ^2)=∑ j,⟪w,x j⟫_ℝ^2 from sum_inner_read x (order k) w]
        exact (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (min_le_left ..) N.le) (sq_nonneg _)).trans (coercive w))
    have F:=epoch_forcing x' g' gp np k B ((sum_read g (order k)).trans center)
    change ‖walk x' g' (rate k n) w n‖ ≤ _
    rw [walk_split];apply (norm_add_le ..).trans
    have eq:slowRate k n*m/(2*((n:ℝ)+1)^2)=a/((k:ℝ)+1):=by dsimp only [slowRate,a];field_simp
    rw [eq] at L
    exact add_le_add L F
  have R:=scalar_comparison e ap au (show 0 ≤ C by dsimp only [C];positivity) (fun _=>norm_nonneg _) recurrence
  have num:e 0+4*C=‖u‖+8*(n:ℝ)^2*G:=by change ‖u‖+4*(2*(n:ℝ)^2*G)=_;ring
  refine ⟨fun k=>?_,fun k=>?_,tendsto_zero_iff_norm_tendsto_zero.mpr R.2.2⟩
  · simpa only [num] using R.1 k
  · simpa only [num] using R.2.1 k
end
end Recurrent.MultiEpoch.Incremental
