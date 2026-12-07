import Papers.MultiEpochSGD.Lean.MultiEpochCategoricalComparison
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem four_ranges {d h l : ℕ} (hl : h ≤ l) (ld : l+l ≤ d) (f : ℕ→ℝ) (U S : ℝ)
    (head : ∀ i<h,-U ≤ f i) (tail : ∀ i,h ≤ i→i<d→0 ≤ f i)
    (block : ∀ i,l ≤ i→i<l+l→S ≤ f i) :
    -(h:ℝ)*U+(l:ℝ)*S ≤ ∑ i∈range d,f i :=by
  have H:=sum_le_sum (s:=range h) (fun i hi=>head i (mem_range.mp hi))
  have L:=sum_le_sum (s:=Ico l (l+l)) (fun i hi=>block i (mem_Ico.mp hi).1 (mem_Ico.mp hi).2)
  have V:=sum_le_sum_of_subset_of_nonneg (f:=f) (s:=Ico l (l+l)) (t:=Ico h d)
    (fun i hi=>mem_Ico.mpr ⟨hl.trans (mem_Ico.mp hi).1,((mem_Ico.mp hi).2).trans_le ld⟩)
    (fun i hi _=>tail _ (mem_Ico.mp hi).1 (mem_Ico.mp hi).2)
  simp only [sum_const,Nat.card_Ico,Nat.add_sub_cancel_left,card_range,nsmul_eq_mul,mul_neg] at H L
  rw [←sum_range_add_sum_Ico (f:=f) (by omega : h ≤ d),neg_mul];exact add_le_add H (L.trans V)

theorem cat_shorter {p z w : ℕ→ℝ} {d h l k n s : ℕ} {e U W a b : ℝ}
    (hl : h ≤ l) (ld : l+l ≤ d) (kp : 0<k) (ep : 0<e) (e1 : e ≤ 1) (ap : 0<a) (_wp : 0<W)
    (hp : ∀ i<d,p i∈Set.Icc (0:ℝ) 1) (hz : ∀ i<d,z i∈Set.Icc (0:ℝ) 1) (hw : ∀ i<d,0 ≤ w i)
    (short : (s:ℝ) ≤ (1-e)*((k:ℝ)*n))
    (head : ∀ i<h,w i*survives (p i) (z i) k n ≤ U)
    (tail : ∀ i,h ≤ i→i<d→(k:ℝ)*z i ≤ e/4)
    (block : ∀ i,l ≤ i→i<l+l→W ≤ w i ∧ a ≤ (k:ℝ)*n*(p i*z i) ∧ (k:ℝ)*n*(p i*z i) ≤ b)
    (strict : (h:ℝ)*U<(l:ℝ)*(W*(exp (-b)*(e/4*a)))) :
    catRisk p z w d k n<catRisk p z w d 1 s :=by
  let f:=fun i=>w i*(1-p i*z i)^s-w i*survives (p i) (z i) k n
  let S:=W*(exp (-b)*(e/4*a))
  have F (i) (hi : i<d) (lo : h ≤ i) := cat_separation (hp i hi) (hz i hi) ep e1 k n s kp (tail i lo hi) short
  have Z (i) (hi : i<d) : 0 ≤ (k:ℝ)*n*(p i*z i):=mul_nonneg (by positivity) (mul_nonneg (hp i hi).1 (hz i hi).1)
  have Hd (i) (hi : i<h) : -U ≤ f i:=by
    have id:i<d:=by omega
    have b0:0 ≤ 1-p i*z i:=sub_nonneg.mpr (((mul_le_mul_of_nonneg_left (hz i id).2 (hp i id).1).trans_eq (mul_one _)).trans (hp i id).2)
    dsimp only [f];linarith only [head i hi,mul_nonneg (hw i id) (pow_nonneg b0 s)]
  have Tl (i) (lo : h ≤ i) (hi : i<d) : 0 ≤ f i:=by
    have H:=F i hi lo
    have P:=mul_nonneg (exp_pos (-((k:ℝ)*n*(p i*z i)))).le (mul_nonneg (by positivity : 0 ≤ e/4) (Z i hi))
    dsimp only [f];rw [←mul_sub];exact mul_nonneg (hw _ hi) (P.trans H)
  have Bl (i) (lo : l ≤ i) (hi : i<l+l) : S ≤ f i:=by
    have id:=hi.trans_le ld
    obtain ⟨wL,low,high⟩:=block i lo hi
    have V:=mul_le_mul (exp_le_exp.mpr (neg_le_neg high)) (mul_le_mul_of_nonneg_left low (by positivity : 0 ≤ e/4))
      (by positivity : 0 ≤ e/4*a) (exp_pos _).le
    dsimp only [f,S];rw [←mul_sub];exact mul_le_mul wL (V.trans (F i id (hl.trans lo))) (by positivity) (hw i id)
  have Q:=four_ranges hl ld f U S Hd Tl Bl
  rw [cat_one,catRisk]
  apply sub_pos.mp;rw [←sum_sub_distrib];exact (by dsimp only [S] at Q;linarith only [Q,strict] : 0<∑ i∈range d,f i)

/-- Sufficient spectral conditions for the first fresh crossing divided by KN to tend to one.
The dimension may vary with N. No limiting value of d divided by the characteristic
index is necessary. -/
theorem categorical_inverse_limit (K d : ℕ→ℕ) (p z w : ℕ→ℕ→ℝ) (M scale : ℕ→ℝ) (b c C lo hi : ℝ)
    (bp : 0<b) (cp : 0<c) (Cp : 0<C) (lp : 0<lo) (top : Tendsto M atTop atTop)
    (sp : ∀ᶠ n in atTop,0<scale n) (kp : ∀ᶠ n in atTop,0<K n)
    (room : ∀ᶠ n in atTop,2*b*M n ≤ d n)
    (prob : ∀ᶠ n in atTop,∀ i<d n,p n i∈Set.Icc (0:ℝ) 1 ∧ z n i∈Set.Icc (0:ℝ) 1 ∧ 0 ≤ w n i)
    (head : ∀ᶠ n in atTop,∀ i<d n,w n i*survives (p n i) (z n i) (K n) n ≤ C*scale n)
    (tail : ∀ θ>0,∀ ε>0,∀ᶠ n in atTop,∀ i<d n,θ*M n ≤ ((i+1:ℕ):ℝ)→(K n:ℝ)*z n i ≤ ε)
    (block : ∀ᶠ n in atTop,∀ i<d n,b/2*M n ≤ ((i+1:ℕ):ℝ)→((i+1:ℕ):ℝ) ≤ 2*b*M n→
      c*scale n ≤ w n i ∧ lo ≤ (K n:ℝ)*n*(p n i*z n i) ∧ (K n:ℝ)*n*(p n i*z n i) ≤ hi) :
    let m:=fun n=>firstMatch (catRisk (p n) (z n) (w n) (d n) 1) (catRisk (p n) (z n) (w n) (d n) (K n) n)
    Tendsto (fun n=>(m n:ℝ)/((K n:ℝ)*n)) atTop (𝓝 1) :=by
  let m:=fun n=>firstMatch (catRisk (p n) (z n) (w n) (d n) 1) (catRisk (p n) (z n) (w n) (d n) (K n) n)
  apply (tendsto_order.mpr ⟨?_,?_⟩)
  · intro v hv
    let e:=min (1-v) 1
    have ep:0<e:=lt_min (sub_pos.mpr hv) zero_lt_one
    have e1:e ≤ 1:=min_le_right ..;have ev:v ≤ 1-e:=by linarith only [min_le_left (1-v) (1:ℝ)]
    let g:=c*(exp (-hi)*(e/4*lo))
    have gp:0<g:=by dsimp only [g];positivity
    let θ:=min (b/2) (b*g/(4*C))
    have θp:0<θ:=lt_min (by positivity) (by positivity)
    have θb:θ ≤ b/2:=min_le_left ..
    have θc:θ*C ≤ b*g/4:=by
      have H:θ ≤ b*g/(4*C):=min_le_right ..
      rw [le_div_iff₀ (by positivity)] at H;linarith
    filter_upwards [sp,kp,room,prob,head,tail θ θp (e/4) (by positivity),block,
      top.eventually_gt_atTop (2/b),eventually_gt_atTop 0] with n sc k dim P Hd Tl Bl big nn
    let nd:=d n;let T:ℝ:=(K n:ℝ)*n
    let h:=⌊θ*M n⌋₊;let l:=⌊b*M n⌋₊
    have M0:0<M n:=(by positivity : 0<2/b).trans big
    have T0:0<T:=mul_pos (by exact_mod_cast k) (by exact_mod_cast nn)
    have hr:(h:ℝ) ≤ θ*M n:=Nat.floor_le (mul_nonneg θp.le M0.le)
    have lr:(l:ℝ) ≤ b*M n:=Nat.floor_le (mul_nonneg bp.le M0.le)
    have ll:b/2*M n ≤ (l:ℝ):=by
      have H:b*M n<(l:ℝ)+1:=Nat.lt_floor_add_one _
      have V:2<b*M n:=by rw [div_lt_iff₀ bp] at big;linarith
      linarith
    have hl:h ≤ l:=by exact_mod_cast hr.trans ((mul_le_mul_of_nonneg_right θb M0.le).trans ll)
    have ld:l+l ≤ d n:=by exact_mod_cast (show (l:ℝ)+(l:ℝ) ≤ (d n:ℝ) by linarith only [lr,dim])
    have pe (i) (u:i<d n):= (P i u).1
    have ze (i) (u:i<d n):= (P i u).2.1
    have we (i) (u:i<d n):= (P i u).2.2
    have H:=cat_fresh (p n) (z n) (w n) (d n) (K n) n pe ze we
    have matchH:catRisk (p n) (z n) (w n) (d n) 1 (m n) ≤ catRisk (p n) (z n) (w n) (d n) (K n) n:=(match_spec ⟨_,H⟩).1
    change v<(m n:ℝ)/T
    apply ev.trans_lt;rw [lt_div_iff₀ T0];by_contra! short
    have Q:=cat_shorter (s:=m n) hl ld k ep e1 lp (mul_pos cp sc) pe ze we short
      (fun i u=>Hd i (by omega)) (fun i hI iD=>Tl i iD ((Nat.lt_floor_add_one (θ*M n)).le.trans (by exact_mod_cast (by omega : h+1 ≤ i+1))))
      (fun i lI iL=>Bl i (by omega) (ll.trans (by exact_mod_cast (by omega : l ≤ i+1)))
        ((by exact_mod_cast (by omega : i+1 ≤ l+l) : ((i+1:ℕ):ℝ) ≤ (l:ℝ)+l).trans (by linarith only [lr]))) (by
        have A:=mul_le_mul_of_nonneg_right hr (mul_nonneg Cp.le sc.le)
        have B:=mul_le_mul_of_nonneg_right θc (mul_nonneg M0.le sc.le)
        have D:=mul_le_mul_of_nonneg_right ll (mul_nonneg gp.le sc.le)
        have V:=mul_pos (mul_pos bp gp) (mul_pos M0 sc)
        dsimp only [g] at B D V
        nlinarith only [A,B,D,V])
    exact (not_lt_of_ge matchH) Q
  · intro v hv
    filter_upwards [kp,prob,eventually_gt_atTop 0] with n k P nn
    have Q:=cat_cross_le (p n) (z n) (w n) (d n) (K n) n (fun i u=>(P i u).1) (fun i u=>(P i u).2.1) (fun i u=>(P i u).2.2)
    apply lt_of_le_of_lt ?_ hv
    rw [div_le_one (mul_pos (by exact_mod_cast k) (by exact_mod_cast nn))]
    exact_mod_cast Q
end
end Recurrent.MultiEpoch
