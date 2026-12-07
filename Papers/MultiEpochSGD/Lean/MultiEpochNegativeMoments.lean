import Papers.MultiEpochSGD.Lean.MultiEpochDetSmall
import Mathlib.MeasureTheory.Integral.Layercake
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real MeasureTheory Set Finset Filter
open scoped ENNReal Topology
variable {Ω : Type*} [MeasurableSpace Ω]

theorem integrable_of_upper_tail (P : Measure Ω) [IsProbabilityMeasure P] {f : Ω→ℝ} (fm : Measurable f)
    (fp : ∀ o,0 ≤ f o) {C a : ℝ} (cp : 0 ≤ C) (a1 : 1<a)
    (tail : ∀ t : ℝ,1 ≤ t→P.real {o | t ≤ f o} ≤ C*t^(-a)) : Integrable f P:=by
  refine ⟨fm.aestronglyMeasurable,(hasFiniteIntegral_iff_ofReal (Eventually.of_forall fp)).mpr ?_⟩
  rw [lintegral_eq_lintegral_meas_le P (Eventually.of_forall fp) fm.aemeasurable]
  let g:=fun t : ℝ=>P {o | t ≤ f o}
  have split:Ioi (0:ℝ) ⊆ Ioc (0:ℝ) 1 ∪ Ioi 1:=by intro t ht;by_cases h:t ≤ 1;exact Or.inl ⟨ht,h⟩;exact Or.inr (lt_of_not_ge h)
  have V (t) : g t ≤ 1:=by dsimp only [g];exact prob_le_one
  have H0:(∫⁻ t in Ioc (0:ℝ) 1,g t)<⊤:=by
    apply (lintegral_mono V).trans_lt;rw [lintegral_const];simp
  have H:IntegrableOn (fun t : ℝ=>C*t^(-a)) (Ioi 1):=(integrableOn_Ioi_rpow_of_lt (by linarith : -a < -1) zero_lt_one).const_mul C
  have N:∀ᵐ t : ℝ ∂volume.restrict (Ioi 1),0 ≤ C*t^(-a):=by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht;exact mul_nonneg cp (rpow_nonneg (zero_le_one.trans ht.le) _)
  have H1:(∫⁻ t in Ioi (1:ℝ),g t)<⊤:=by
    apply lt_of_le_of_lt _ ((hasFiniteIntegral_iff_ofReal N).mp H.2)
    apply lintegral_mono_ae;filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    dsimp only [g];rw [←ofReal_measureReal];exact ENNReal.ofReal_le_ofReal (tail t ht.le)
  exact ((lintegral_mono_set (f:=g) split).trans (lintegral_union_le g _ _)).trans_lt (ENNReal.add_lt_top.mpr ⟨H0,H1⟩)

theorem inverse_of_small_ball (P : Measure Ω) [IsProbabilityMeasure P] {Y : Ω→ℝ} (ym : Measurable Y)
    (yp : ∀ o,0 ≤ Y o) {C β p : ℝ} (cp : 0 ≤ C) (pp : 0<p) (pb : p<β)
    (small : ∀ r : ℝ, 0 < r → r ≤ 1 → P.real {o | Y o ≤ r} ≤ C*r^β) :
    (∀ᵐ o ∂P,0<Y o) ∧ Integrable (fun o=>Y o^(-p)) P:=by
  have bp:=pp.trans pb
  have Z (k : ℕ) : P.real {o | Y o ≤ 0} ≤ C*((k:ℝ)+1)^(-β):=by
    let r:=1/((k:ℝ)+1)
    have kp:0<(k:ℝ)+1:=by positivity
    have rp:0<r:=one_div_pos.mpr kp
    have r1:r ≤ 1:=by dsimp only [r];rw [div_le_one kp];linarith only [Nat.cast_nonneg k (α:=ℝ)]
    apply ((measureReal_mono (μ:=P) (show {o | Y o ≤ 0} ⊆ {o | Y o ≤ r} from fun _ h=>le_trans h rp.le)).trans (small r rp r1)).trans_eq
    dsimp only [r];rw [one_div,Real.inv_rpow kp.le,Real.rpow_neg kp.le]
  have top:Tendsto (fun k : ℕ=>(k:ℝ)+1) atTop atTop:=tendsto_atTop_mono' atTop (Eventually.of_forall (fun (k : ℕ)=>show (k:ℝ) ≤ k+1 by linarith)) tendsto_natCast_atTop_atTop
  have T:=((tendsto_rpow_neg_atTop bp).comp top).const_mul C
  simp only [Function.comp_apply,mul_zero] at T
  have null:P {o | Y o ≤ 0}=0:=(measureReal_eq_zero_iff (measure_ne_top P _)).mp (le_antisymm (le_of_tendsto_of_tendsto' tendsto_const_nhds T Z) ENNReal.toReal_nonneg)
  refine ⟨(ae_iff.mpr (by simpa only [not_lt] using null)),?_⟩
  apply integrable_of_upper_tail P (by fun_prop) (fun o=>rpow_nonneg (yp o) _) cp ((one_lt_div pp).mpr pb)
  intro t t1
  have tp:=zero_lt_one.trans_le t1
  let r:=t^(-1/p)
  have rp:0<r:=rpow_pos_of_pos tp _
  have expneg:-1/p ≤ 0:=div_nonpos_of_nonpos_of_nonneg (by norm_num) pp.le
  have r1:r ≤ 1:=rpow_le_one_of_one_le_of_nonpos t1 expneg
  have sub:{o | t ≤ Y o^(-p)} ⊆ {o | Y o ≤ r}:=by
    intro o ho
    have V:=rpow_le_rpow_of_nonpos tp ho expneg
    rw [←rpow_mul (yp o),show -p*(-1/p)=1 by field_simp,rpow_one] at V;exact V
  apply ((measureReal_mono (μ:=P) sub).trans (small r rp r1)).trans_eq
  dsimp only [r];rw [←rpow_mul tp.le];congr 2;ring
end
end Recurrent.MultiEpoch.OLS
