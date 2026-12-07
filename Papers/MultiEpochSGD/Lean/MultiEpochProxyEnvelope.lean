import Papers.MultiEpochSGD.Lean.MultiEpochVarianceFloor
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {d n k : ℕ}

theorem proxy_upper (lam u : Vec d) (μ L η v : ℝ) (hm : 0 ≤ μ) (lo : ∀ i,μ ≤ lam i)
    (hi : ∀ i,lam i ≤ L) (he : 0 ≤ η) (hv : 0 ≤ v) (stable : η*L ≤ 1) (hk : 0<k) (hn : 0<n) :
    let T:ℝ:=(k:ℝ)*n
    meanBias lam u η (k*n)+paperVariance lam η v k n ≤
      testBias lam u*exp (-2*μ*η*T)+v*d/(2*n)+η*v/(2*(2-η*L))*(∑ i,lam i) := by
  let T:ℝ:=(k:ℝ)*n
  have lp:=fun i=>hm.trans (lo i)
  have hc:=fun i=>(mul_le_mul_of_nonneg_left (hi i) he).trans stable
  have np:0<(n:ℝ):=by exact_mod_cast hn
  have ul:0<2-η*L:=by linarith
  have ef (i) : (1-η*lam i)^(2*(k*n)) ≤ exp (-2*μ*η*T):=by
    apply (step_exp (hc i) _).trans;apply exp_le_exp.mpr
    dsimp only [T];push_cast;nlinarith only [mul_le_mul_of_nonneg_right (lo i) (show 0 ≤ η*k*n by positivity)]
  have bi (i) : biasEach (lam i) (u i) η 1 (k*n) ≤ (1/2:ℝ)*(lam i*(u i)^2)*exp (-2*μ*η*T):=by
    unfold biasEach;rw [show 2*1*(k*n)=2*(k*n) by ring]
    nlinarith only [mul_le_mul_of_nonneg_left (ef i) (mul_nonneg (lp i) (sq_nonneg (u i)))]
  have sv (i) : crossEach (lam i) v η k n+withinEach (lam i) v η k n ≤ v/(2*n)+η*v/(2*(2-η*L))*lam i:=by
    let l:=lam i;let q:=1-η*l;let a:=q^n;let b:=q^(k*n)
    have Li:0 ≤ l:=lp i;have q0:0 ≤ q:=sub_nonneg.mpr (hc i)
    have q1:q ≤ 1:=sub_le_self _ (mul_nonneg he Li)
    have a0:0 ≤ a:=pow_nonneg q0 _;have a1:a ≤ 1:=pow_le_one₀ q0 q1
    have b0:0 ≤ b:=pow_nonneg q0 _;have b1:b ≤ 1:=pow_le_one₀ q0 q1
    have ab:b ≤ a:=pow_le_pow_of_le_one q0 q1 (by simpa only [one_mul] using Nat.mul_le_mul_right n (show 1 ≤ k from hk))
    have c:crossEach l v η k n ≤ v/(2*n):=by
      change v/n*(1-b)*(a-b)/(1+a) ≤ _
      rw [div_le_iff₀ (by positivity)]
      have G:=mul_le_mul (sub_le_self 1 b0) (sub_le_self a b0) (sub_nonneg.mpr ab) zero_le_one
      have X:=mul_le_mul_of_nonneg_left G (div_nonneg hv np.le)
      have V:=mul_le_mul_of_nonneg_left a1 (div_nonneg hv np.le)
      field_simp [np.ne'] at X V ⊢
      nlinarith only [X,V]
    apply add_le_add c
    have den:2-η*L ≤ 2-η*l:=sub_le_sub_left (mul_le_mul_of_nonneg_left (hi i) he) _
    have dp:0<2-η*l:=ul.trans_le den
    unfold withinEach
    change η*v/2*l*(1-q^(2*k*n))/(2-η*l) ≤ _
    have R:=div_le_div_of_nonneg_left (show 0 ≤ η*v/2*l by positivity) ul den
    have Q:=mul_le_mul_of_nonneg_left (sub_le_self 1 (pow_nonneg q0 (2*k*n))) (show 0 ≤ η*v/2*l by positivity)
    refine (div_le_div_of_nonneg_right (Q.trans_eq (mul_one _)) dp.le).trans (R.trans_eq ?_)
    dsimp only [l];field_simp [ul.ne']
  have B:=sum_le_sum (s:=univ) (fun i _=>bi i)
  have V:=sum_le_sum (s:=univ) (fun i _=>sv i)
  rw [←sum_mul,←mul_sum] at B
  change _ ≤ testBias lam u*exp (-2*μ*η*T)+v*d/(2*n)+_
  refine (add_le_add B V).trans_eq ?_
  simp only [sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,←mul_sum,testBias];ring

theorem scalar_log_floor {T b C s : ℝ} (tp : 0<T) (bp : 0<b) (cp : 0<C) :
    C*log T+C*log (b/C) ≤ b*T*exp (-s)+C*s*(1-exp (-s)) := by
  let y:=log (b/C)+log T-s
  have E:exp y=b/C*T*exp (-s):=by
    dsimp only [y];rw [sub_eq_add_neg,exp_add,exp_add,exp_log (div_pos bp cp),exp_log tp]
  have H:=add_one_le_exp y;rw [E] at H
  have S:s*exp (-s) ≤ 1:=by
    have v:=mul_le_mul_of_nonneg_right (le_trans (le_add_of_nonneg_right zero_le_one) (add_one_le_exp s)) (exp_nonneg (-s))
    simpa only [←exp_add,add_neg_cancel,exp_zero] using v
  have G:=mul_le_mul_of_nonneg_left H cp.le
  have Q:=mul_le_mul_of_nonneg_left S cp.le
  dsimp only [y] at G;field_simp [cp.ne'] at G
  nlinarith only [G,Q]

theorem scalar_saturation_floor {b v n t : ℝ} (bp : 0<b) (vp : 0<v) (np : 0<n) :
    (b*n*v)/(b*n+v) ≤ n*b*t^2+v*(1-t)^2 := by
  rw [div_le_iff₀ (by positivity)]
  nlinarith only [sq_nonneg ((b*n+v)*t-v)]

theorem positive_bias_floor (lam u : Vec d) (μ η : ℝ) (hm : 0<μ) (he : 0 ≤ η)
    (lo : ∀ i,μ ≤ lam i) (j : Fin d) (last : lam j=μ) (hs : η*μ ≤ 1/2) (sqtime : ((k:ℝ)*n)*η^2 ≤ 1) :
    let b:=μ*(u j)^2/2*exp (-4*μ^2)
    b*exp (-2*μ*η*((k:ℝ)*n)) ≤ meanBias lam u η (k*n) := by
  have H:=power_floor (mul_nonneg he hm.le) hs (k*n) (L:=1) (by exact_mod_cast sqtime)
  have B:=mean_bias_minimum (u:=u) (fun i=>hm.le.trans (lo i)) j η (k*n)
  rw [last] at B
  have V:=mul_le_mul_of_nonneg_left H (show 0 ≤ μ*(u j)^2/2 by positivity)
  have G:=V.trans B;push_cast at G;simpa only [mul_one,mul_assoc] using G
end
end Recurrent.MultiEpoch
