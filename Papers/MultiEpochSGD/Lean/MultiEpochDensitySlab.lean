import Papers.MultiEpochSGD.Lean.MultiEpochDetSmall
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators ENNReal
variable {d : ℕ}

abbrev intervalLaw (D : ℝ) : Measure ℝ:=volume.restrict (Icc (-D) D)
abbrev cubeLaw (D : ℝ) (d : ℕ) := Measure.pi (fun _ : Fin d=>intervalLaw D)
def cube (D : ℝ) (d : ℕ) : Set (Vec d):=Set.univ.pi (fun _=>Icc (-D) D)
theorem cube_measurable (D : ℝ) (d : ℕ) : MeasurableSet (cube D d):=MeasurableSet.univ_pi (fun _=>measurableSet_Icc)
theorem cube_restrict (D : ℝ) (d : ℕ) : (volume : Measure (Vec d)).restrict (cube D d)=cubeLaw D d:=
  Measure.restrict_pi_pi (fun _=>volume) _
theorem cube_mass (D : ℝ) (d : ℕ) : cubeLaw D d univ=(ENNReal.ofReal (2*D))^d:=by
  simp only [cubeLaw,Measure.pi_univ,intervalLaw,Measure.restrict_apply_univ,Real.volume_Icc,
    sub_neg_eq_add,←two_mul,prod_const,card_univ,Fintype.card_fin]

theorem density_domination {f : Vec d→ℝ} {M D : ℝ} (bound : ∀ x∈cube D d,f x ≤ M)
    (out : ∀ x∉cube D d,f x ≤ 0) :
    volume.withDensity (fun x=>ENNReal.ofReal (f x)) ≤ ENNReal.ofReal M • cubeLaw D d:=by
  let c:=fun _ : Vec d=>ENNReal.ofReal M
  have H:∀ x,ENNReal.ofReal (f x) ≤ (cube D d).indicator c x:=by
    intro x;by_cases hx:x∈cube D d
    · rw [indicator_of_mem hx];exact ENNReal.ofReal_le_ofReal (bound _ hx)
    · rw [indicator_of_notMem hx,ENNReal.ofReal_of_nonpos (out _ hx)]
  have Z:=MeasureTheory.withDensity_mono (μ:=(volume : Measure (Vec d))) (Eventually.of_forall H)
  rw [withDensity_indicator (cube_measurable ..),cube_restrict,withDensity_const] at Z;exact Z

theorem scalar_strip {b c r : ℝ} (bn : b≠0) (_rp : 0 ≤ r) :
    volume {u : ℝ | |b*u+c| ≤ r} ≤ ENNReal.ofReal (2*r/|b|):=by
  let v:= -c/b
  have sub:{u : ℝ | |b*u+c| ≤ r} ⊆ Icc (v-r/|b|) (v+r/|b|):=by
    intro u hu;change |b*u+c| ≤ r at hu
    have H:b*u+c=b*(u-v):=by dsimp only [v];field_simp;ring
    rw [H,abs_mul] at hu
    have B:|u-v| ≤ r/|b|:=(le_div_iff₀ (abs_pos.mpr bn)).mpr (by linarith)
    exact ⟨by linarith only [(abs_le.mp B).1],by linarith only [(abs_le.mp B).2]⟩
  apply (measure_mono sub).trans_eq
  rw [Real.volume_Icc];congr 1;ring

theorem cube_strip {D : ℝ} (_dp : 0 ≤ D) (b : Vec (d+1)) (i : Fin (d+1)) (bi : b i≠0) {r : ℝ} (rp : 0 ≤ r) :
    cubeLaw D (d+1) {u | |b ⬝ᵥ u| ≤ r} ≤ (ENNReal.ofReal (2*r/|b i|))*(ENNReal.ofReal (2*D))^d:=by
  let e:=(MeasurableEquiv.piFinSuccAbove (fun _ : Fin (d+1)=>ℝ) i).symm
  let S: Set (Vec (d+1)):={u | |b ⬝ᵥ u| ≤ r}
  have ms:MeasurableSet S:=measurableSet_le ((Finset.measurable_fun_sum _ (fun j _=>measurable_const.mul (measurable_pi_apply j))).abs) measurable_const
  have mp:MeasurePreserving e ((intervalLaw D).prod (cubeLaw D d)) (cubeLaw D (d+1)) :=(measurePreserving_piFinSuccAbove (fun _ : Fin (d+1)=>intervalLaw D) i).symm
  change cubeLaw D (d+1) S ≤ _
  rw [←mp.measure_preimage ms.nullMeasurableSet,Measure.prod_apply_symm (e.measurable ms)]
  have pt (y : Vec d) : intervalLaw D ((fun u=>(u,y)) ⁻¹' (e ⁻¹' S)) ≤ ENNReal.ofReal (2*r/|b i|):=by
    let c:=∑ j,b (i.succAbove j)*y j
    have V (t : ℝ) : b ⬝ᵥ (e (t,y))=b i*t+c:=by
      have ee:e (t,y)=i.insertNth (α:=fun _=>ℝ) t y:=rfl
      unfold dotProduct;rw [ee,Fin.sum_univ_succAbove _ i]
      simp only [Fin.insertNth_apply_same,Fin.insertNth_apply_succAbove,c]
    have Q:((fun u=>(u,y)) ⁻¹' (e ⁻¹' S))={t | |b i*t+c| ≤ r}:=by ext t;change (|b ⬝ᵥ (e (t,y))| ≤ r) ↔ _;rw [V];rfl
    rw [Q];apply (Measure.restrict_le_self ..).trans (scalar_strip bi rp)
  exact (lintegral_mono pt).trans_eq (by rw [lintegral_const,cube_mass])

theorem slab_from_density {f : Vec d→ℝ} {D M : ℝ} (dp : 0 ≤ D) (mp : 0 ≤ M)
    (bound : ∀ x∈cube D d,f x ≤ M) (out : ∀ x∉cube D d,f x ≤ 0) :
    slabEstimate (volume.withDensity (fun x=>ENNReal.ofReal (f x))) id (2*M*(2*D)^(d-1)):=by
  cases d with
  | zero=>intro b i;exact Fin.elim0 i
  | succ d=>
    intro b i bi r rp
    let P:=volume.withDensity (fun x=>ENNReal.ofReal (f x))
    let S:Set (Vec (d+1)):={u | |b ⬝ᵥ u| ≤ r}
    have H:P S ≤ ENNReal.ofReal M*(cubeLaw D (d+1) S):=density_domination bound out S
    have Z:=H.trans (mul_le_mul_right (cube_strip dp b i bi rp) _)
    change (P S).toReal ≤ _
    have V:=ENNReal.toReal_mono (by finiteness) Z
    simp only [ENNReal.toReal_mul,ENNReal.toReal_pow,ENNReal.toReal_ofReal mp,ENNReal.toReal_ofReal (show 0 ≤ 2*r/|b i| by positivity),
      ENNReal.toReal_ofReal (show 0 ≤ 2*D by positivity)] at V
    apply V.trans_eq;rw [Nat.add_sub_cancel];ring
end
end Recurrent.MultiEpoch.OLS
