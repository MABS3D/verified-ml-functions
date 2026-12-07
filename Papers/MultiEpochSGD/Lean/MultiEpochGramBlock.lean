import Papers.MultiEpochSGD.Lean.MultiEpochDensitySlab
import Papers.MultiEpochSGD.Lean.MultiEpochNegativeMoments
import Papers.MultiEpochSGD.Lean.MultiEpochOLSConditional
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators ENNReal Topology Matrix
variable {Ω : Type*} [MeasurableSpace Ω] {d m : ℕ}

theorem adjugate_cap (D : ℝ) (d : ℕ) :
    ∃ C : ℝ,0<C ∧ ∀ X : Rows d d,(∀ i,X i∈cube D d)→frob2 (adjugate X) ≤ C:=by
  let S:=Set.univ.pi (fun _ : Fin d=>cube D d)
  have c:IsCompact (cube D d):=isCompact_univ_pi (fun _=>isCompact_Icc)
  have cc:IsCompact S:=isCompact_univ_pi (fun _=>c)
  let f:=fun X : Fin d→Vec d=>frob2 (Matrix.adjugate X)
  have cont:Continuous f:=by
    have H:Continuous (Matrix.adjugate : Rows d d→Rows d d):=continuous_id.matrix_adjugate
    dsimp only [f,frob2,venergy]
    exact continuous_finsetSum _ (fun j _=>continuous_finsetSum _ (fun i _=>((continuous_apply j).comp ((continuous_apply i).comp H)).pow 2))
  obtain ⟨b,hb⟩:=(cc.image cont).bddAbove
  refine ⟨max b 1,zero_lt_one.trans_le (le_max_right ..),fun X h=>(hb ?_).trans (le_max_left ..)⟩
  exact ⟨X,fun i _=>h i,rfl⟩
theorem square_lower (X : Rows d d) (u : Vec d) {C : ℝ} (cap : frob2 (adjugate X) ≤ C) :
    X.det^2*venergy u ≤ C*venergy (X *ᵥ u):=by
  have B:=frob_vec_energy (adjugate X) (X *ᵥ u)
  rw [mulVec_mulVec,adjugate_mul,smul_mulVec,one_mulVec] at B
  have E:venergy (X.det • u)=X.det^2*venergy u:=by unfold venergy;simp only [Pi.smul_apply,smul_eq_mul,mul_pow,mul_sum]
  rw [E] at B;exact B.trans (mul_le_mul_of_nonneg_right cap (vpos _))

def blockEnergy (x : Ω→Vec d) (z : Fin m→Fin d→Ω) := ∑ b,(dataDet x (z b))^2
theorem block_energy_meas (x : Ω→Vec d) (xm : ∀ i,Measurable (fun o=>x o i)) : Measurable (blockEnergy (m:=m) x):=
  Finset.measurable_fun_sum _ (fun b _=>((det_meas x xm).comp (measurable_pi_apply b)).pow_const 2)
omit [MeasurableSpace Ω] in
theorem block_energy_pos (x : Ω→Vec d) (z : Fin m→Fin d→Ω) : 0 ≤ blockEnergy x z:=sum_nonneg fun _ _=>sq_nonneg _

theorem block_energy_small (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (xm : ∀ i,Measurable (fun o=>x o i))
    {A : ℝ} (ap : 0 ≤ A) (slab : slabEstimate P x A) (m : ℕ) {r : ℝ} (rp : 0<r) (ru : r ≤ 1) :
    (batchLaw (batchLaw P d) m).real {z | blockEnergy x z ≤ r} ≤
      (1+d*A)^m*r^(smallExponent d*m/2):=by
  let G:=fun z : Fin d→Ω=>dataDet x z
  let law:=batchLaw P d
  let s: Set (Fin d→Ω):={z | |G z| ≤ √r}
  let all:=Set.univ.pi (fun _ : Fin m=>s)
  have sub:{z : Fin m→Fin d→Ω | blockEnergy x z ≤ r} ⊆ all:=by
    intro z hz i _;change |G (z i)| ≤ √r
    have H:(G (z i))^2 ≤ blockEnergy x z:=single_le_sum (fun j (_ : j∈Finset.univ)=>sq_nonneg (G (z j))) (mem_univ i)
    rw [←sqrt_sq_eq_abs];exact sqrt_le_sqrt (H.trans hz)
  have pwr:(batchLaw law m).real all=(law.real s)^m:=by
    rw [measureReal_def,show (batchLaw law m) all=∏ _ : Fin m,law s from Measure.pi_pi _ _,prod_const,card_univ,Fintype.card_fin,ENNReal.toReal_pow];rfl
  have bound:=det_small P ap d x xm slab (sqrt_pos.mpr rp) (by simpa only [sqrt_one] using sqrt_le_sqrt ru)
  apply (measureReal_mono (μ:=batchLaw law m) sub).trans
  rw [pwr];apply (pow_le_pow_left₀ ENNReal.toReal_nonneg bound m).trans_eq
  rw [mul_pow,sqrt_eq_rpow,←rpow_mul rp.le,←rpow_natCast (r^((1/2:ℝ)*smallExponent d)) m,←rpow_mul rp.le]
  congr 2;ring

theorem large_block (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (xm : ∀ i,Measurable (fun o=>x o i))
    {A p : ℝ} (ap : 0 ≤ A) (slab : slabEstimate P x A) (pp : 0<p) :
    ∃ m : ℕ,0<m ∧ (∀ᵐ z ∂batchLaw (batchLaw P d) m,0<blockEnergy x z) ∧
      Integrable (fun z : Fin m→Fin d→Ω=>(blockEnergy x z)^(-p)) (batchLaw (batchLaw P d) m):=by
  obtain ⟨m,hm⟩:=exists_nat_gt (2*p/smallExponent d)
  have s:=small_pos d;have mp:0<(m:ℝ):=(div_pos (by positivity) s).trans hm
  have h:p<smallExponent d*m/2:=by rw [div_lt_iff₀ s] at hm;linarith
  exact ⟨m,by exact_mod_cast mp,inverse_of_small_ball _ (block_energy_meas x xm) (block_energy_pos x)
    (show 0 ≤ (1+d*A)^m by positivity) pp h (fun _ rp ru=>block_energy_small P x xm ap slab m rp ru)⟩

/-- Bijection of a product of batches to one chronological batch, with its law. -/
def flatten (z : Fin m→Fin d→Ω) (i : Fin (m*d)) := let a:=finProdFinEquiv.symm i;z a.1 a.2
def unflatten (z : Fin (m*d)→Ω) (b : Fin m) (i : Fin d) := z (finProdFinEquiv (b,i))
theorem flatten_measure (P : Measure Ω) [IsProbabilityMeasure P] (m d : ℕ) :
    MeasurePreserving (flatten (Ω:=Ω) (m:=m) (d:=d)) (batchLaw (batchLaw P d) m) (batchLaw P (m*d)):=by
  have fm:Measurable (flatten (Ω:=Ω) (m:=m) (d:=d)):=measurable_pi_lambda _ fun i=>(measurable_pi_apply _).comp (measurable_pi_apply _)
  refine ⟨fm,(Measure.pi_eq (fun s hs=>?_)).symm⟩
  rw [Measure.map_apply fm (MeasurableSet.univ_pi hs)]
  let t:=fun b : Fin m=>Set.univ.pi (fun j : Fin d=>s (finProdFinEquiv (b,j)))
  have eq:flatten ⁻¹' (Set.univ.pi s)=Set.univ.pi t:=by
    ext z;constructor
    · intro h b _ j _;exact (by simpa only [flatten,Equiv.symm_apply_apply] using h (finProdFinEquiv (b,j)) (Set.mem_univ _))
    · intro h i _;obtain ⟨⟨b,j⟩,rfl⟩:=finProdFinEquiv.surjective i
      simpa only [flatten,Equiv.symm_apply_apply] using h b (Set.mem_univ _) j (Set.mem_univ _)
  rw [eq,Measure.pi_pi];simp only [t,batchLaw,Measure.pi_pi]
  have H:=Equiv.prod_comp finProdFinEquiv (fun i=>P (s i))
  rw [Fintype.prod_prod_type] at H;exact H
theorem unflatten_measure (P : Measure Ω) [IsProbabilityMeasure P] (m d : ℕ) :
    MeasurePreserving (unflatten (Ω:=Ω) (m:=m) (d:=d)) (batchLaw P (m*d)) (batchLaw (batchLaw P d) m):=by
  have um:Measurable (unflatten (Ω:=Ω) (m:=m) (d:=d)):=measurable_pi_lambda _ fun b=>measurable_pi_lambda _ fun j=>measurable_pi_apply _
  have fm:=flatten_measure P m d
  refine ⟨um,?_⟩
  rw [←fm.map_eq,Measure.map_map um fm.measurable,show (unflatten ∘ flatten : (Fin m→Fin d→Ω)→_)=id by
    funext z b i;simp [unflatten,flatten],Measure.map_id]
end
end Recurrent.MultiEpoch.OLS
