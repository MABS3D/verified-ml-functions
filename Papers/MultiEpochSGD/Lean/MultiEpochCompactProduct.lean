import Papers.MultiEpochSGD.Lean.MultiEpochCompactDensity
import Mathlib.Probability.Distributions.Bernoulli
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory ProbabilityTheory Set Finset Filter
open scoped BigOperators Topology ENNReal
variable {d : ℕ}

def productDensity (r : Vec d) (x : Vec d) := ∏ i,compactDensity (r i) (x i)
def productDesign (r : Vec d) : Measure (Vec d) := volume.withDensity (fun x=>ENNReal.ofReal (productDensity r x))
def clipRow (r x : Vec d) : Vec d:=fun i=>clipped (r i) (x i)
theorem product_continuous (r : Vec d) : Continuous (productDensity r):=
  continuous_finsetProd _ fun i _=>(density_continuous _).comp (continuous_apply i)
theorem product_nonnegative {r : Vec d} (rp : ∀ i,0<r i) (x : Vec d) : 0 ≤ productDensity r x:=
  prod_nonneg (fun i _=>density_nonnegative (rp i) _)
theorem product_density_cap {r : Vec d} (rp : ∀ i,0<r i) (x : Vec d) : productDensity r x ≤ ∏ i,3/(4*r i):=
  prod_le_prod (fun i _=>density_nonnegative (rp i) _) (fun i _=>density_cap (rp i) _)
theorem product_probability {r : Vec d} (rp : ∀ i,0<r i) : IsProbabilityMeasure (productDesign r):=by
  constructor;rw [productDesign,withDensity_apply _ MeasurableSet.univ,Measure.restrict_univ]
  have F:Integrable (productDensity r):=Integrable.fintype_prod (fun i=>by simpa only [pow_zero,mul_one] using density_integrable (rp i) 0)
  rw [←ofReal_integral_eq_lintegral_ofReal F (Eventually.of_forall (product_nonnegative rp))]
  unfold productDensity;rw [integral_fintype_prod_volume_eq_prod]
  simp only [fun i=>(density_values (rp i)).1,prod_const_one,ENNReal.ofReal_one]

theorem clipped_moments {r : Vec d} (rp : ∀ i,0<r i) (k : Fin d→ℕ) :
    (∫ x,∏ i,(clipRow r x i)^(k i) ∂productDesign r)=∏ i,∫ t : ℝ,compactDensity (r i) t*t^(k i):=by
  have E:Measurable (fun x=>ENNReal.ofReal (productDensity r x)):=ENNReal.measurable_ofReal.comp (product_continuous r).measurable
  rw [productDesign,integral_withDensity_eq_integral_toReal_smul (μ:=volume) E (Eventually.of_forall fun _=>ENNReal.ofReal_lt_top) (fun x=>∏ i,(clipRow r x i)^(k i))]
  simp_rw [ENNReal.toReal_ofReal (product_nonnegative rp _),smul_eq_mul,productDensity,←prod_mul_distrib]
  simp_rw [clipRow,clipped_weight (rp _)];exact integral_fintype_prod_volume_eq_prod (fun (i : Fin d) (t : ℝ)=>compactDensity (r i) t*t^(k i))

theorem clip_cov {r : Vec d} (rp : ∀ i,0<r i) (i j : Fin d) :
    (∫ x,clipRow r x i*clipRow r x j ∂productDesign r)=if i=j then (r i)^2/5 else 0:=by
  classical
  by_cases eq:i=j
  · subst j;rw [if_pos rfl];simp_rw [←sq (clipRow r _ i)]
    let k:=fun l : Fin d=>if l=i then 2 else 0
    have H:=clipped_moments rp k
    have A (x : Vec d) : (∏ l,(clipRow r x l)^(k l))=(clipRow r x i)^2:=by
      apply (prod_eq_single i (fun j _ ne=>by dsimp only [k];rw [if_neg ne,pow_zero]) (by simp)).trans
      simp [k]
    simp_rw [A] at H;apply H.trans
    rw [prod_eq_single i (fun j _ ne=>by dsimp only [k];rw [if_neg ne];simp only [pow_zero,mul_one];exact (density_values (rp j)).1) (by simp)]
    simpa [k] using (density_values (rp i)).2.2.1
  · rw [if_neg eq]
    let k:=fun l : Fin d=>(if l=i then 1 else 0)+(if l=j then 1 else 0)
    have H:=clipped_moments rp k
    have V (y : Vec d) (b : Fin d) : (∏ l,y l^(if l=b then 1 else 0:ℕ))=y b:=by
      apply (prod_eq_single b (fun j _ ne=>by rw [if_neg ne,pow_zero]) (by simp)).trans
      rw [if_pos rfl,pow_one]
    have A (x : Vec d) : (∏ l,(clipRow r x l)^(k l))=clipRow r x i*clipRow r x j:=by
      dsimp only [k];simp_rw [pow_add];rw [prod_mul_distrib,V,V]
    simp_rw [A] at H;apply H.trans
    apply prod_eq_zero (mem_univ i)
    simpa [k,eq] using (density_values (rp i)).2.1

theorem clip_ae {r : Vec d} (rp : ∀ i,0<r i) : clipRow r =ᵐ[productDesign r] id:=by
  have E:Measurable (fun x=>ENNReal.ofReal (productDensity r x)):=ENNReal.measurable_ofReal.comp (product_continuous r).measurable
  change ∀ᵐ x ∂productDesign r,clipRow r x=x
  rw [productDesign,ae_withDensity_iff E]
  apply Eventually.of_forall;intro x hx
  funext i
  have hD:productDensity r x≠0:=by intro z;rw [z,ENNReal.ofReal_zero] at hx;exact hx rfl
  have hi:compactDensity (r i) (x i)≠0:=fun z=>hD (prod_eq_zero (mem_univ i) z)
  have h:x i∈Ioc (-(r i)) (r i):=by by_contra v;exact hi (density_outside (rp i) v)
  simp only [clipRow,clipped,min_eq_right h.2,max_eq_right h.1.le]
end
end Recurrent.MultiEpoch
