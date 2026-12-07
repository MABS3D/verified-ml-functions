import Papers.AnytimePretraining.Lean.AnytimeFreshSample
import Mathlib.MeasureTheory.Function.LpSeminorm.Prod
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
abbrev Path (E : Type*) := ℕ→E
/-- Each draw adds exactly one SGD step. Slots after the current time carry the last
iterate as a convention only. Earlier slots remain the actual coupled history. -/
def advance (η : ℕ→ℝ) (t : ℕ) (z : Path E × (E×ℝ)) : Path E :=
  fun j=>if j ≤ t then z.1 j else step (η t) (z.1 t) z.2
theorem advance_meas (η : ℕ→ℝ) (t : ℕ) : Measurable (advance (E:=E) η t) := by
  apply measurable_pi_lambda;intro j
  by_cases h : j ≤ t
  · simp only [advance,if_pos h];exact (measurable_pi_apply j).comp measurable_fst
  · have wt : Measurable (fun z : Path E×(E×ℝ)=>z.1 t) := (measurable_pi_apply t).comp measurable_fst
    simp only [advance,if_neg h,step,proj];fun_prop
def pathLaw (data : Measure (E×ℝ)) (η : ℕ→ℝ) (w : E) : ℕ→Measure (Path E)
  | 0=>Measure.dirac (fun _=>w)
  | t+1=>((pathLaw data η w t).prod data).map (advance η t)
instance path_prob (data : Measure (E×ℝ)) [IsProbabilityMeasure data] (η : ℕ→ℝ) (w : E) (t : ℕ) :
    IsProbabilityMeasure (pathLaw data η w t) := by
  induction t with
  | zero=>unfold pathLaw;infer_instance
  | succ t ih=>unfold pathLaw;exact Measure.isProbabilityMeasure_map (advance_meas η t).aemeasurable

def coord (u : E) (j : ℕ) (a : Path E) := proj u (a j)
omit [SecondCountableTopology E] in
theorem coord_meas (u : E) (j : ℕ) : Measurable (coord u j) := (innerSL ℝ u).continuous.measurable.comp (measurable_pi_apply j)
theorem old_expect (data : Measure (E×ℝ)) [IsProbabilityMeasure data] (η : ℕ→ℝ) (w : E) (t : ℕ)
    (F : Path E→ℝ) (m : Measurable F) (old : ∀ a z,F (advance η t (a,z))=F a) :
    (∫ a,F a ∂(pathLaw data η w (t+1)))=∫ a,F a ∂(pathLaw data η w t) := by
  rw [pathLaw,integral_map (advance_meas η t).aemeasurable m.aestronglyMeasurable]
  have eq (z : Path E×(E×ℝ)) : F (advance η t z)=F z.1:=old _ _
  simp_rw [eq];simp [integral_fun_fst]
theorem old_lp (data : Measure (E×ℝ)) [IsProbabilityMeasure data] (η : ℕ→ℝ) (w : E) (t : ℕ)
    (F : Path E→ℝ) (m : Measurable F) (old : ∀ a z,F (advance η t (a,z))=F a)
    (hp : MemLp F 2 (pathLaw data η w t)) : MemLp F 2 (pathLaw data η w (t+1)) := by
  rw [pathLaw,memLp_map_measure_iff m.aestronglyMeasurable (advance_meas η t).aemeasurable]
  have eq : F ∘ (advance η t)=F ∘ Prod.fst := funext fun _=>old _ _
  rw [eq];exact hp.comp_fst data

namespace Spectrum
variable {P : Measure E} [IsGaussian P] (D : Spectrum P) (center : Centered P) {N : Measure ℝ} [IsProbabilityMeasure N] (noise : Noise N)
include center
theorem path_moments (w : E) (η : ℕ→ℝ)
    (hs : ∀ t,Summable (fun i=>D.lam i*stepsInf D.lam (fun j=>proj (D.basis j) w^2) η noise.variance t i))
    (t : ℕ) : ∀ j ≤ t,∀ i,
    let law:=pathLaw (P.prod N) η w t
    let X:=coord (D.basis i) j
    MemLp X 2 law ∧ (∫ a,(X a)^2 ∂law)=stepsInf D.lam (fun j=>proj (D.basis j) w^2) η noise.variance j i := by
  let data:=P.prod N
  let R:=pathLaw data η w
  let M:=stepsInf D.lam (fun i=>proj (D.basis i) w^2) η noise.variance
  induction t with
  | zero=>
    intro j hj i;have eq:j=0:=by omega
    subst j;dsimp only [pathLaw,stepsInf];constructor
    · apply (memLp_two_iff_integrable_sq (coord_meas _ _).aestronglyMeasurable).mpr;exact integrable_dirac (by simp)
    · simp [coord]
  | succ t ih=>
    intro j hj i;dsimp only
    by_cases h:j ≤ t
    · have kept (a z):coord (D.basis i) j (advance η t (a,z))=coord (D.basis i) j a:=by simp [coord,advance,h]
      obtain ⟨hl,hm⟩:=ih j h i
      exact ⟨old_lp data η w t _ (coord_meas _ _) kept hl,
        (old_expect data η w t _ ((coord_meas _ _).pow_const 2) (fun a z=>congrArg (fun x : ℝ=>x^2) (kept a z))).trans hm⟩
    · have eq:j=t+1:=by omega
      subst j
      have curr (i) : MemLp (coord (D.basis i) t) 2 (R t) ∧ (∫ a,(coord (D.basis i) t a)^2 ∂(R t))=M t i := ih t le_rfl i
      have hi (i) := (memLp_two_iff_integrable_sq (curr i).1.aestronglyMeasurable).mp (curr i).1
      have hs' : Summable (fun i=>D.lam i*(∫ a,(coord (D.basis i) t a)^2 ∂(R t))) := by simpa only [(curr _).2] using hs t
      obtain ⟨lp,exactm⟩:=D.fresh_step center noise (R t) (fun a=>a t) (measurable_pi_apply t) (η t) hi hs' i
      let F:=coord (D.basis i) (t+1)
      have next (z : Path E×(E×ℝ)) : F (advance η t z)=proj (D.basis i) (step (η t) (z.1 t) z.2):=by simp [F,coord,advance]
      constructor
      · rw [pathLaw,memLp_map_measure_iff (coord_meas _ _).aestronglyMeasurable (advance_meas η t).aemeasurable]
        change MemLp (F ∘ advance η t) 2 _;rw [show F ∘ advance η t=(fun z=>proj (D.basis i) (step (η t) (z.1 t) z.2)) from funext next];exact lp
      · rw [pathLaw,integral_map (advance_meas η t).aemeasurable ((coord_meas _ _).pow_const 2).aestronglyMeasurable]
        change (∫ z,(F (advance η t z))^2 ∂((R t).prod data))=M (t+1) i
        simp_rw [next]
        refine exactm.trans ?_
        change diagD (η t*D.lam i)*(∫ a,(coord (D.basis i) t a)^2 ∂(R t))+
          (η t)^2*D.lam i*(energyInf D.lam (fun j=>∫ a,(coord (D.basis j) t a)^2 ∂(R t))+noise.variance)=_
        simp_rw [(curr _).2];rfl
end Spectrum
end
end Recurrent.Anytime.Gaussian
