import Papers.MultiEpochSGD.Lean.MultiEpochGramBlock
import Mathlib.Analysis.MeanInequalities
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d m n : ℕ}

structure CoerciveFloor (P : Measure Ω) (x : Ω→Vec d) (p : ℝ) (N : ℕ) where
  value : (Fin N→Ω)→ℝ
  measurable : Measurable value
  nonnegative : ∀ z,0 ≤ value z
  positive : ∀ᵐ z ∂batchLaw P N,0<value z
  inverse : Integrable (fun z=>(value z)^(-p)) (batchLaw P N)
  lower : ∀ z u,(N:ℝ)*value z*venergy u ≤ ∑ i,(x (z i) ⬝ᵥ u)^2

theorem finite_floor (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (xm : ∀ i,Measurable (fun o=>x o i))
    {A D p : ℝ} (dp : 0<d) (cap : ∀ o,x o∈cube D d) (ap : 0 ≤ A) (slab : slabEstimate P x A) (pp : 0<p) :
    ∃ n : ℕ,0<n ∧ Nonempty (CoerciveFloor P x p n):=by
  obtain ⟨m,mp,good,inv⟩:=large_block P x xm ap slab pp
  let n:=m*d
  have np:0<n:=Nat.mul_pos mp dp
  have N:0<(n:ℝ):=by exact_mod_cast np
  obtain ⟨C,cp,adj⟩:=adjugate_cap D d
  let U:=unflatten (Ω:=Ω) (m:=m) (d:=d)
  let law:=batchLaw P n
  let S:=fun z : Fin n→Ω=>blockEnergy x (U z)
  have pres:=unflatten_measure P m d
  have ms:Measurable S:=(block_energy_meas x xm).comp pres.measurable
  have inv':Integrable (fun z=>(S z)^(-p)) law:=pres.integrable_comp_of_integrable inv
  have Dp:0<(n:ℝ)*C:=mul_pos N cp
  let Y:=fun z=>S z/((n:ℝ)*C)
  have eq (z) : (Y z)^(-p)=(1/((n:ℝ)*C))^(-p)*(S z)^(-p):=by
    change (S z/_ )^(-p)=_;rw [show S z/((n:ℝ)*C)=(1/((n:ℝ)*C))*S z by ring,Real.mul_rpow (by positivity) (block_energy_pos ..)]
  refine ⟨n,np,⟨Y,ms.div_const _,fun z=>div_nonneg (block_energy_pos ..) Dp.le,?_,?_,?_⟩⟩
  · filter_upwards [pres.quasiMeasurePreserving.ae good] with z hz;exact div_pos hz Dp
  · simp_rw [eq];exact inv'.const_mul _
  · intro z u
    let B:=fun (b : Fin m) (i : Fin d)=>x (U z b i)
    have H:=sum_le_sum (s:=univ) (fun b _=>square_lower (B b) u (adj (B b) (fun i=>cap _)))
    have T:(∑ b,∑ i,((B b i) ⬝ᵥ u)^2)=∑ j,(x (z j) ⬝ᵥ u)^2:=by
      have Q:=Equiv.sum_comp finProdFinEquiv (fun j=>(x (z j) ⬝ᵥ u)^2)
      rw [Fintype.sum_prod_type] at Q;exact Q
    change (∑ b,(dataDet x (U z b))^2*venergy u) ≤ ∑ b,C*∑ i,((B b i) ⬝ᵥ u)^2 at H
    rw [←sum_mul,←mul_sum,T] at H
    change S z*venergy u ≤ C*_ at H
    change (n:ℝ)*(S z/((n:ℝ)*C))*venergy u ≤ _
    rw [show (n:ℝ)*(S z/((n:ℝ)*C))*venergy u=S z*venergy u/C by field_simp]
    exact (div_le_iff₀ cp).mpr (by linarith only [H])

theorem average_negative {n : ℕ} (np : 0<n) (v : Fin n→ℝ) (vp : ∀ i,0<v i) {p : ℝ} (pp : 0<p) :
    ((∑ i,v i)/n)^(-p) ≤ (∑ i,(v i)^(-p))/n:=by
  have N:0<(n:ℝ):=by exact_mod_cast np
  let w:ℝ:=1/n
  have wp:0<w:=one_div_pos.mpr N
  have ws:(∑ _ : Fin n,w)=1:=by simp [w,N.ne']
  have A:=geom_mean_le_arith_mean_weighted univ (fun _=>w) v (fun _ _=>wp.le) ws (fun i _=>(vp i).le)
  have B:=geom_mean_le_arith_mean_weighted univ (fun _=>w) (fun i=>(v i)^(-p)) (fun _ _=>wp.le) ws (fun i _=>rpow_nonneg (vp i).le _)
  rw [←mul_sum] at A B
  have prodP:0<∏ i,(v i)^w:=prod_pos (fun i _=>rpow_pos_of_pos (vp i) _)
  have H:=rpow_le_rpow_of_nonpos prodP A (neg_nonpos.mpr pp.le)
  rw [←Real.finsetProd_rpow Finset.univ (fun i=>v i^w) (fun i _=>(rpow_pos_of_pos (vp i) _).le) (-p)] at H
  have eq i:((v i)^w)^(-p)=((v i)^(-p))^w:=by rw [←rpow_mul (vp i).le,←rpow_mul (vp i).le,mul_comm w]
  simp_rw [eq] at H
  simpa only [w,one_div,mul_comm ((n:ℝ)⁻¹),←div_eq_mul_inv] using H.trans B

def window [NeZero n] (h : m ≤ n) (s : Fin n) : Fin m↪Fin n:=(Fin.castLEEmb h).trans (Equiv.addRight s).toEmbedding
theorem window_sum [NeZero n] (h : m ≤ n) (f : Fin n→ℝ) :
    (∑ s,∑ i,f (window h s i))=(m:ℝ)*∑ j,f j:=by
  rw [sum_comm]
  have V (i : Fin m) : (∑ s,f (window h s i))=∑ j,f j:=Equiv.sum_comp (Equiv.addLeft (Fin.castLE h i)) f
  simp_rw [V];simp

def liftFloor (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) {p : ℝ} (pp : 0<p) {m n : ℕ}
    (mp : 0<m) (le : m ≤ n) (base : CoerciveFloor P x p m) : CoerciveFloor P x p n:=by
  have np:=mp.trans_le le
  haveI : NeZero n:=⟨np.ne'⟩
  have N:0<(n:ℝ):=by exact_mod_cast np
  have M:0<(m:ℝ):=by exact_mod_cast mp
  let law:=batchLaw P n
  let Y:=fun (s : Fin n) (z : Fin n→Ω)=>base.value (z ∘ window le s)
  let avg:=fun z=> (∑ s,Y s z)/n
  have pres s:=iid_subsample P (window le s)
  have ym s:Measurable (Y s):=base.measurable.comp (pres s).measurable
  have pos s:∀ᵐ z ∂law,0<Y s z:=(pres s).quasiMeasurePreserving.ae base.positive
  have all:∀ᵐ z ∂law,∀ s,0<Y s z:=eventually_all.mpr pos
  have ameas:Measurable avg:=(Finset.measurable_fun_sum _ (fun s _=>ym s)).div_const _
  refine ⟨avg,ameas,fun z=>div_nonneg (sum_nonneg (fun s _=>base.nonnegative _)) N.le,?_,?_,?_⟩
  · filter_upwards [all] with z h;exact div_pos (sum_pos (fun s _=>h s) univ_nonempty) N
  · have ints s:Integrable (fun z=>(Y s z)^(-p)) law:=(pres s).integrable_comp_of_integrable base.inverse
    have bound:Integrable (fun z=>(∑ s,(Y s z)^(-p))/n) law:=(integrable_finsetSum _ (fun s _=>ints s)).div_const _
    refine bound.mono' (ameas.pow_const _).aestronglyMeasurable ?_
    filter_upwards [all] with z h
    rw [Real.norm_eq_abs,abs_of_nonneg (rpow_nonneg (div_nonneg (sum_nonneg (fun s _=>base.nonnegative _)) N.le) _)]
    exact average_negative np (fun s=>Y s z) h pp
  · intro z u
    have H:=sum_le_sum (s:=univ) (fun s _=>base.lower (z ∘ window le s) u)
    change (∑ s,(m:ℝ)*Y s z*venergy u) ≤ ∑ s,∑ i,(x (z (window le s i)) ⬝ᵥ u)^2 at H
    rw [←sum_mul,←mul_sum,window_sum le (fun j=>(x (z j) ⬝ᵥ u)^2)] at H
    dsimp only [avg]
    rw [mul_div_cancel₀ _ N.ne']
    apply le_of_mul_le_mul_left (a:=(m:ℝ)) _ M;linarith only [H]

theorem lift_inverse_bound (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) {p : ℝ} (pp : 0<p) {m n : ℕ}
    (mp : 0<m) (le : m ≤ n) (base : CoerciveFloor P x p m) :
    (∫ z,((liftFloor P x pp mp le base).value z)^(-p) ∂batchLaw P n) ≤ ∫ z,(base.value z)^(-p) ∂batchLaw P m:=by
  have np:=mp.trans_le le
  haveI : NeZero n:=⟨np.ne'⟩
  have N:0<(n:ℝ):=by exact_mod_cast np
  let Y:=fun s z=>base.value (z ∘ window le s)
  have pres s:=iid_subsample P (window le s)
  have H:∀ᵐ z ∂batchLaw P n,∀ s,0<Y s z:=eventually_all.mpr (fun s=>(pres s).quasiMeasurePreserving.ae base.positive)
  have ints s:Integrable (fun z=>(Y s z)^(-p)) (batchLaw P n):=(pres s).integrable_comp_of_integrable base.inverse
  have E s : (∫ z,(Y s z)^(-p) ∂batchLaw P n)=∫ z,(base.value z)^(-p) ∂batchLaw P m:=by
    rw [←(pres s).map_eq,integral_map (pres s).measurable.aemeasurable (base.measurable.pow_const _).aestronglyMeasurable];rfl
  have I:=integral_mono_ae (liftFloor P x pp mp le base).inverse ((integrable_finsetSum _ (fun s _=>ints s)).div_const (n:ℝ))
    (H.mono (fun z good=>average_negative np (fun s=>Y s z) good pp))
  apply I.trans_eq;rw [integral_div,integral_finsetSum _ (fun s _=>ints s)]
  simp_rw [E];simp [N.ne']
end
end Recurrent.MultiEpoch.OLS
