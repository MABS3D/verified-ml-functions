import Papers.MultiEpochSGD.Lean.MultiEpochProxyEnvelope
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {d k n : ℕ}

theorem proxy_log_lower (lam u : Vec d) (μ η v : ℝ) (hm : 0<μ) (he : 0 ≤ η) (hv : 0<v)
    (lo : ∀ i,μ ≤ lam i) (j : Fin d) (last : lam j=μ) (signal : u j≠0)
    (hs : η*μ ≤ 1/2) (sqtime : ((k:ℝ)*n)*η^2 ≤ 1) (stable : ∀ i,η*lam i ≤ 1) (hk : 0<k) (hn : 0<n) :
    let T:ℝ:=(k:ℝ)*n
    let b:=μ*(u j)^2/2*exp (-4*μ^2)
    let C:=v*(∑ i,lam i)/(8*μ)
    C*log T+C*log (b/C) ≤ T*(meanBias lam u η (k*n)+paperVariance lam η v k n) := by
  let T:ℝ:=(k:ℝ)*n
  let b:=μ*(u j)^2/2*exp (-4*μ^2)
  let C:=v*(∑ i,lam i)/(8*μ)
  let s:=2*μ*η*T
  have tr:0<(∑ i,lam i):=(hm.trans_le (lo j)).trans_le (single_le_sum (s:=univ) (fun i _=>hm.le.trans (lo i)) (mem_univ j))
  have bp:0<b:=by dsimp only [b];positivity
  have cp:0<C:=by dsimp only [C];positivity
  have tp:0<T:=by dsimp only [T];exact mul_pos (by exact_mod_cast hk) (by exact_mod_cast hn)
  have B:=positive_bias_floor lam u μ η hm he lo j last hs sqtime
  have V:=variance_trace_floor lam μ η v hm.le lo he hv.le stable k n hk
  have eq: -2*μ*η*T= -s:=by dsimp only [s];ring
  change b*exp (-2*μ*η*T) ≤ _ at B
  rw [eq] at B;rw [Nat.cast_mul] at V
  change η*v/4*(∑ i,lam i)*(1-exp (-2*μ*η*T)) ≤ _ at V
  rw [eq] at V
  have CS:C*s=T*(η*v/4*(∑ i,lam i)):=by dsimp only [C,s];field_simp;ring
  apply (scalar_log_floor (s:=s) tp bp cp).trans
  rw [CS];nlinarith only [mul_le_mul_of_nonneg_left B tp.le,mul_le_mul_of_nonneg_left V tp.le]

theorem proxy_saturation_lower (lam u : Vec d) (μ η v : ℝ) (hm : 0<μ) (he : 0 ≤ η) (hv : 0<v)
    (lo : ∀ i,μ ≤ lam i) (j : Fin d) (last : lam j=μ) (signal : u j≠0)
    (hs : η*μ ≤ 1/2) (sqtime : ((k:ℝ)*n)*η^2 ≤ 1) (stable : ∀ i,η*lam i ≤ 1) (hn : 0<n) :
    let b:=μ*(u j)^2/2*exp (-4*μ^2)
    let S:=v*d/2
    b*n*S/(b*n+S) ≤ n*(meanBias lam u η (k*n)+paperVariance lam η v k n) := by
  let b:=μ*(u j)^2/2*exp (-4*μ^2)
  let S:=v*d/2
  let T:ℝ:=(k:ℝ)*n;let t:=exp (-μ*η*T)
  have bp:0<b:=by dsimp only [b];positivity
  have sp:0<S:=by
    have dp:0<(d:ℝ):=by exact_mod_cast (Nat.zero_lt_of_lt j.isLt)
    dsimp only [S];positivity
  have np:0<(n:ℝ):=by exact_mod_cast hn
  have t0:0 ≤ 1-t:=by
    dsimp only [t];apply sub_nonneg.mpr (exp_le_one_iff.mpr ?_)
    dsimp only [T];nlinarith only [mul_nonneg (mul_nonneg hm.le he) (mul_nonneg (Nat.cast_nonneg k (α:=ℝ)) (Nat.cast_nonneg n (α:=ℝ)))]
  have B:=positive_bias_floor lam u μ η hm he lo j last hs sqtime
  have expEq:t^2=exp (-2*μ*η*T):=by dsimp only [t];rw [←exp_nat_mul];congr 1;push_cast;ring
  change b*exp (-2*μ*η*T) ≤ _ at B;rw [←expEq] at B
  have each (i): (1-t)^2 ≤ (1-(1-η*lam i)^(k*n))^2:=by
    apply pow_le_pow_left₀ t0 _ 2;apply sub_le_sub_left
    apply (step_exp (stable i) (k*n)).trans;apply exp_le_exp.mpr
    dsimp only [T];push_cast;nlinarith only [mul_le_mul_of_nonneg_right (lo i) (show 0 ≤ η*k*n by positivity)]
  have sum:=sum_le_sum (s:=univ) (fun i _=>each i)
  simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at sum
  have V: S*(1-t)^2 ≤ (n:ℝ)*paperVariance lam η v k n:=by
    have H:=(mul_le_mul_of_nonneg_left sum (show 0 ≤ v/(2*n) by positivity)).trans
      (variance_floor lam (fun i=>hm.le.trans (lo i)) he hv.le stable k n hn)
    have G:=mul_le_mul_of_nonneg_left H np.le
    refine le_trans (le_of_eq ?_) G;dsimp only [S];field_simp
  apply (scalar_saturation_floor (t:=t) bp sp np).trans
  nlinarith only [mul_le_mul_of_nonneg_left B np.le,V]
end
end Recurrent.MultiEpoch
