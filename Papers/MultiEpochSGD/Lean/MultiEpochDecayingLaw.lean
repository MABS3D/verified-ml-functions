import Papers.MultiEpochSGD.Lean.MultiEpochShuffleERM
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators Topology Matrix ENNReal
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {n d : ℕ}

theorem finite_ols_identity (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam w : Vec d)
    (Q : Measure Γ) [IsProbabilityMeasure Q] (z : Γ→ℝ) (hz : BVar z) {v : ℝ} (b0 : (∫ o,z o ∂Q)=0)
    (v2 : (∫ o,(z o)^2 ∂Q)=v) (np : 0<n) (L : CoerciveFloor P x 2 n) :
    (n:ℝ)*olsRisk P x Q z lam w n=v/2*(∫ o,traceScore lam (design x o) ∂batchLaw P n):=by
  unfold olsRisk;rw [←integral_const_mul,←integral_const_mul]
  apply integral_congr_ae;filter_upwards [L.positive] with o good
  rw [conditional_risk (design x o) (gram_unit (design x o) np good (L.lower o)) lam w Q z hz b0 v2]
  unfold traceScore;change _=v/2*(∑ j,lam j*((n:ℝ)*_))
  simp_rw [mul_left_comm (lam _) (n:ℝ)];rw [←mul_sum];ring
theorem ball_in_cube {D : ℝ} {u : Vec d} (h : vsize u ≤ D) : u∈cube D d:=by
  intro i _
  have B:|u i| ≤ vsize u:=by rw [←sqrt_sq_eq_abs];exact sqrt_le_sqrt (single_le_sum (s:=Finset.univ) (f:=fun i=>(u i)^2) (fun _ _=>sq_nonneg _) (mem_univ i))
  exact abs_le.mp (B.trans h)

/-- Theorem K.2. The inner limit is that of actual SGD under the uniform
product of epoch permutations, on the same IID feature/label pairs every epoch.
Its exact relative remainder tends to zero as N grows, including zero variance. -/
theorem theorem_K2 (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam w : Vec d) (hx : ∀ i,BVar (fun o=>x o i))
    (cov : ∀ i j,(∫ o,x o i*x o j ∂P)=(diagonal lam) i j) (Q : Measure Γ) [IsProbabilityMeasure Q]
    (z : Γ→ℝ) (hz : BVar z) {v : ℝ} (b0 : (∫ o,z o ∂Q)=0) (v2 : (∫ o,(z o)^2 ∂Q)=v)
    {D M : ℝ} (dp : 0<D) (mp : 0 ≤ M) (dim : 0<d) (cap : ∀ o,vsize (x o) ≤ D)
    (f : Vec d→ℝ) (law : P.map x=volume.withDensity (fun u=>ENNReal.ofReal (f u))) (bound : ∀ u,f u ≤ M)
    (support : ∀ u,D<vsize u→f u=0) :
    ∃ ε : ℕ→ℝ,Tendsto ε atTop (𝓝 0) ∧ ∀ᶠ n : ℕ in atTop,
      Tendsto (fun k=>harmonicRisk P x Q z lam w D k n) atTop (𝓝 (olsRisk P x Q z lam w n)) ∧
      olsRisk P x Q z lam w n=v*d/(2*n)*(1+ε n):=by
  let A:=2*M*(2*D)^(d-1)
  have ap:0 ≤ A:=by dsimp only [A];positivity
  have cap' o:x o∈cube D d:=ball_in_cube (cap o)
  have slab:slabEstimate P x A:=slab_of_feature_law P x (measurable_pi_lambda _ fun i=>(hx i).meas) law dp.le mp
    (fun u _=>bound u) (fun u h=>le_of_eq (support u (lt_of_not_ge (fun e=>h (ball_in_cube e)))))
  have risk:=trace_limit P x lam hx cov dim cap' ap slab
  let ε:=fun n=>(∫ o,traceScore lam (design x o) ∂batchLaw P n)/(d:ℝ)-1
  have Dm:0<(d:ℝ):=by exact_mod_cast dim
  have lim:Tendsto ε atTop (𝓝 0):=by simpa only [div_self Dm.ne',sub_self] using (risk.div_const (d:ℝ)).sub_const 1
  obtain ⟨m,hm,⟨B⟩⟩:=finite_floor P x (fun i=>(hx i).meas) dim cap' ap slab (by norm_num : (0:ℝ)<2)
  obtain ⟨S,hs⟩:=hz.cap
  refine ⟨ε,lim,?_⟩;filter_upwards [eventually_ge_atTop m] with n hn
  have np:=hm.trans_le hn
  let L:=liftFloor P x (by norm_num : (0:ℝ)<2) hm hn B
  exact ⟨infinite_epochs P x lam w hx Q z hz dp (abs_nonneg S) cap (fun o=>(hs o).trans (le_abs_self S)) np L,by
    have H:=finite_ols_identity P x lam w Q z hz b0 v2 np L
    have N:0<(n:ℝ):=by exact_mod_cast np
    dsimp only [ε];field_simp [N.ne',Dm.ne'];nlinarith only [H]⟩
end
end Recurrent.MultiEpoch.OLS
