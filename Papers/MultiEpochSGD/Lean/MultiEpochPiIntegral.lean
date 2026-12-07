import Papers.MultiEpochSGD.Lean.MultiEpochBoundedRV
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω]

abbrev batchLaw (P : Measure Ω) (n : ℕ) := Measure.pi (fun _ : Fin n=>P)

theorem splitFirst_integral (P : Measure Ω) [IsProbabilityMeasure P] (n : ℕ) {f : (Fin (n+1)→Ω)→ℝ}
    (h : BVar f) :
    let F:=fun z : Ω×(Fin n→Ω)=>f (Fin.cons z.1 z.2)
    Integrable F (P.prod (batchLaw P n)) ∧ (∫ x,f x ∂(batchLaw P (n+1)))=∫ z,F z ∂(P.prod (batchLaw P n)) := by
  let e:=(MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n+1)=>Ω) 0).symm
  have E (z : Ω×(Fin n→Ω)) : e z=Fin.cons z.1 z.2 := by
    funext j;refine Fin.cases ?_ (fun i=>?_) j <;> simp [e,MeasurableEquiv.piFinSuccAbove_symm_apply,Fin.insertNthEquiv]
  let MP:=(measurePreserving_piFinSuccAbove (fun _ : Fin (n+1)=>P) 0).symm
  constructor
  · have H:Integrable (fun z=>f (e z)) (P.prod (batchLaw P n)):=(h.comp e.measurable).int _
    simpa only [E] using H
  · change (∫ x,f x ∂(batchLaw P (n+1)))=∫ z,f (Fin.cons z.1 z.2) ∂(P.prod (batchLaw P n))
    rw [←MP.integral_comp' f];change (∫ z,f (e z) ∂_)=_
    simp only [E]

theorem integrate_first (P : Measure Ω) [IsProbabilityMeasure P] (n : ℕ) {f : (Fin (n+1)→Ω)→ℝ}
    (h : BVar f) :
    Integrable (fun t=>∫ j,f (Fin.cons j t) ∂P) (batchLaw P n) ∧
    (∫ x,f x ∂(batchLaw P (n+1)))=∫ t,∫ j,f (Fin.cons j t) ∂P ∂(batchLaw P n) := by
  obtain ⟨intg,eq⟩:=splitFirst_integral P n h
  exact ⟨intg.integral_prod_right,eq.trans (integral_prod_symm _ intg)⟩

theorem integrate_tail (P : Measure Ω) [IsProbabilityMeasure P] (n : ℕ) {f : (Fin (n+1)→Ω)→ℝ}
    (h : BVar f) :
    (∫ x,f x ∂(batchLaw P (n+1)))=∫ j,∫ t,f (Fin.cons j t) ∂(batchLaw P n) ∂P := by
  obtain ⟨intg,eq⟩:=splitFirst_integral P n h
  exact eq.trans (integral_prod _ intg)

theorem batch_reindex (P : Measure Ω) [IsProbabilityMeasure P] {n m : ℕ} (e : Fin n≃Fin m)
    (f : (Fin n→Ω)→ℝ) :
    (∫ x,f (x ∘ e) ∂(batchLaw P m))=∫ x,f x ∂(batchLaw P n) := by
  let g:=MeasurableEquiv.piCongrLeft (fun _ : Fin n=>Ω) e.symm
  have eq (x : Fin m→Ω) : g x=x ∘ e := by
    funext j;obtain ⟨i,rfl⟩:=e.symm.surjective j
    simp [g,MeasurableEquiv.coe_piCongrLeft,Equiv.piCongrLeft_apply_apply]
  have H := (measurePreserving_piCongrLeft (α:=fun _ : Fin n=>Ω) (fun _=>P) e.symm).integral_comp' f
  change (∫ x,f (g x) ∂(batchLaw P m))=_ at H
  simpa only [eq] using H
end
end Recurrent.MultiEpoch
