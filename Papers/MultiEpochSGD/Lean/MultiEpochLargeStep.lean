import Papers.MultiEpochSGD.Lean.MultiEpochLastComparison
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d n : ℕ}

theorem fresh_geometric_floor {η L : ℝ} (he : 0<η) (lp : 0<L) (stable : η*L ≤ 1) (n : ℕ) :
    η/(2*L)*(1-exp (-2*η*L*n)) ≤ η^2*(∑ i∈range n,((1-η*L)^2)^i) := by
  let q:=1-η*L;let S:=∑ i∈range n,(q^2)^i
  have E:S*(1-q^2)=1-q^(2*n):=by
    have H:=geom_sum_mul (q^2) n
    change S*(q^2-1)=(q^2)^n-1 at H
    rw [pow_mul];linarith
  have S0:0 ≤ S:=sum_nonneg fun i _=>pow_nonneg (sq_nonneg _) _
  have cap:1-q^2 ≤ 2*η*L:=by dsimp only [q];nlinarith only [sq_nonneg (η*L)]
  have G:=step_exp stable (2*n)
  have ex:q^(2*n) ≤ exp (-2*η*L*n):=G.trans_eq (by congr 1;push_cast;ring)
  have low:1-exp (-2*η*L*n) ≤ S*(2*η*L):=(sub_le_sub_left ex 1).trans (E ▸ mul_le_mul_of_nonneg_left cap S0)
  change _ ≤ η^2*S
  rw [div_mul_eq_mul_div,div_le_iff₀ (by positivity)]
  nlinarith only [mul_le_mul_of_nonneg_left low he.le]

theorem fixed_last_bound (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ v : ℝ) (he : 0<η) (hm : 0<μ) (md : μ ≤ D^2) (hv : 0 ≤ v) (stable : η*D^2 ≤ 1)
    (bound : ∀ w,venergy (x w) ≤ D^2) (lower : ∀ i,μ ≤ lam i) (upper : ∀ i,lam i ≤ D^2)
    (s : List (List (Fin n))) (nd : ∀ t∈s,t.Nodup) (allRows : ∀ t∈s,∀ i : Fin n,i∈t) (p : Shuffle n) :
    let M:=s.flatten.length*(η*|D|)
    let c:=v*μ*(∑ i,lam i)/(8*D^2)
    c*η*(1-exp (-2*η*D^2*n))-v*n*(D^2/2*M^2)*d*exp (-μ*η*n) ≤
      ∫ z,conditionalVariance (fun j=>x (z j)) (axisFactor lam) η v (s++[permSteps p]) ∂(batchLaw P n) := by
  let M:ℝ:=s.flatten.length*(η*|D|)
  let c:=v*μ*(∑ i,lam i)/(8*D^2)
  let a:=v*n*(D^2/2*M^2)
  let X:=fun (z : Fin n→Ω) (i : Fin n)=>x (z i)
  let last:=fun z=>conditionalVariance (X z) (axisFactor lam) η v [permSteps p]
  let Z:=fun (z : Fin n→Ω)=>frob2 (chron (fun j=>rowA η (X z j)) (permSteps p))
  let full:=fun z=>conditionalVariance (X z) (axisFactor lam) η v (s++[permSteps p])
  let law:=batchLaw P n
  have A:=bounded_rowA hx η
  have a0:0 ≤ a:=by dsimp only [a];positivity
  have l0:∀ i,0 ≤ lam i:=fun i=>hm.le.trans (lower i)
  have raw:BVar last:=variance_observable x hx lam η v [permSteps p] (by simpa using permSteps_nodup p) (by simpa using permSteps_mem p)
  have whole:BVar full:=variance_observable x hx lam η v _ (by
    intro t ht;rcases List.mem_append.mp ht with h|h
    · exact nd _ h
    · rw [List.mem_singleton.mp h];exact permSteps_nodup p) (by
    intro t ht;rcases List.mem_append.mp ht with h|h
    · exact allRows _ h
    · rw [List.mem_singleton.mp h];exact permSteps_mem p)
  have z:BVar Z:=(chron_observable (fun j=>A.comp (measurable_pi_apply j)) (permSteps p)).energy
  have H:=integral_mono (((raw.int law).div_const 2).sub ((z.int law).const_mul a)) (whole.int law) (fun o=>
    conditional_last_lower (X o) lam η D v he.le hv (stable.trans (by norm_num)) (fun j=>bound (o j)) l0 upper s p)
  change (∫ o,last o/2-a*Z o ∂law) ≤ ∫ o,full o ∂law at H
  rw [integral_sub ((raw.int law).div_const 2) ((z.int law).const_mul a),integral_div,integral_const_mul] at H
  have F:=one_shuffle_floor P x lam hx cov η D μ v he.le hm.le hv stable bound lower p
  have V:=fresh_geometric_floor he (hm.trans_le md) stable n
  have G:=mul_le_mul_of_nonneg_left V (show 0 ≤ v*μ/2*(∑ i,lam i) by positivity [sum_nonneg (s:=univ) (fun i _=>l0 i)])
  have lo : c*η*(1-exp (-2*η*D^2*n)) ≤ (∫ o,last o ∂law)/2:=by
    change _ ≤ ∫ o,last o ∂law at F
    have mid : v*μ/2*(∑ i,lam i)*(η/(2*D^2)*(1-exp (-2*η*D^2*n))) ≤ ∫ o,last o ∂law:=
      G.trans ((le_of_eq (by ring)).trans F)
    refine (le_of_eq ?_).trans (div_le_div_of_nonneg_right mid (by norm_num : (0:ℝ) ≤ 2))
    dsimp only [c];ring
  have dec : (∫ o,Z o ∂law) ≤ d*exp (-μ*η*n):=shuffled_decay P x lam hx cov η D μ he.le hm.le md stable bound lower p
  change c*η*(1-exp (-2*η*D^2*n))-a*d*exp (-μ*η*n) ≤ ∫ o,full o ∂law
  nlinarith only [lo,H,mul_le_mul_of_nonneg_left dec a0]

theorem true_variance_floor (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (η D μ v : ℝ) (he : 0<η) (hm : 0<μ) (md : μ ≤ D^2) (hv : 0 ≤ v) (stable : η*D^2 ≤ 1)
    (bound : ∀ w,venergy (x w) ≤ D^2) (lower : ∀ i,μ ≤ lam i) (upper : ∀ i,lam i ≤ D^2) (k n : ℕ) :
    let M:=((k:ℝ)*n)*(η*|D|)
    let c:=v*μ*(∑ i,lam i)/(8*D^2)
    c*η*(1-exp (-2*η*D^2*n))-v*n*(D^2/2*M^2)*d*exp (-μ*η*n) ≤ actualVariance P x lam η v (k+1) n := by
  let M:=((k:ℝ)*n)*(η*|D|)
  let c:=v*μ*(∑ i,lam i)/(8*D^2)
  let b:=c*η*(1-exp (-2*η*D^2*n))-v*n*(D^2/2*M^2)*d*exp (-μ*η*n)
  let f:=fun (p : Fin (k+1)→Shuffle n)=>∫ z,conditionalVariance (fun i=>x (z i)) (axisFactor lam) η v (scheduleOf p) ∂(batchLaw P n)
  have each (p : Fin (k+1)→Shuffle n):b ≤ f p:=by
    let l:=p (Fin.last k);let t:=fun j : Fin k=>p j.castSucc
    have E:scheduleOf p=scheduleOf t++[permSteps l]:=by simp only [scheduleOf,List.ofFn_succ',List.concat_eq_append];rfl
    have F:(scheduleOf t).flatten.length=k*n:=by rw [equal_flat_length _ n (schedule_len t)];simp [scheduleOf]
    have H:=fixed_last_bound P x lam hx cov η D μ v he hm md hv stable bound lower upper (scheduleOf t) (schedule_nodup t) (schedule_all t) l
    dsimp only at H;rw [F,Nat.cast_mul] at H
    dsimp only [f];rw [E];exact H
  have A:=word_mono (shuffleMass n) (fun _=>by unfold shuffleMass;positivity) each
  rw [word_const _ (shuffle_mass_one _)] at A;exact A
end
end Recurrent.MultiEpoch
