import Papers.MultiEpochSGD.Lean.MultiEpochConcentration
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory ProbabilityTheory Finset Filter
open scoped BigOperators NNReal
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem abs_subGaussian {Y : Ω→ℝ} {c : ℝ≥0} {P : Measure Ω} (h : HasSubgaussianMGF Y c P)
    {e : ℝ} (he : 0 ≤ e) :
    P.real {z | e ≤ |Y z|} ≤ 2*exp (-e^2/(2*c)) := by
  have E : {z | e ≤ |Y z|}={z | e ≤ Y z}∪{z | e ≤ -Y z} := by
    ext z;simp only [Set.mem_setOf_eq,Set.mem_union];rw [le_abs]
  rw [E]
  have H:=measureReal_union_le (μ:=P) {z | e ≤ Y z} {z | e ≤ -Y z}
  refine H.trans ?_
  have h2:=h.neg.measure_ge_le he
  change P.real {z | e ≤ -Y z} ≤ _ at h2
  linarith only [h.measure_ge_le he,h2]

def coordUnit (i : Fin d) : Vec d := Pi.single i 1
theorem unit_venergy (i : Fin d) : venergy (coordUnit i)=1 := by simp [venergy,coordUnit,Pi.single_apply,ite_pow]
theorem unit_probe (i j : Fin d) (A : Sq d) : probe (coordUnit i) A (coordUnit j)=A i j := by
  simp [probe,coordUnit,Matrix.mulVec,dotProduct,Pi.single_apply,mul_ite,ite_mul]

theorem entry_tail (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (η D : ℝ)
    (hx : ∀ i,BVar (fun w=>x w i)) (he : 0 ≤ η) (bound : ∀ w,venergy (x w) ≤ D^2)
    (stable : η*D^2 ≤ 2) (m : ℕ) (i j : Fin d) (e : ℝ) (eps : 0 ≤ e) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    (batchLaw P m).real {z | e ≤ |(epochProd A m z-R^m) i j|} ≤
      2*exp (-e^2/(2*((m:ℝ)*(η*D^2)^2))) := by
  have H:=batch_subGaussian P x η D hx he bound stable (coordUnit i) (coordUnit j)
    (unit_venergy i).le (unit_venergy j).le m
  have h:=abs_subGaussian H eps
  simp only [unit_probe] at h
  exact h.trans_eq (by rfl)

/-- All entries of a shuffled sub-block, sampled without replacement from the
original IID data. The probability bound is uniform over the chosen injection. -/
theorem subsample_tail (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (η D : ℝ)
    (hx : ∀ i,BVar (fun w=>x w i)) (he : 0 ≤ η) (bound : ∀ w,venergy (x w) ≤ D^2)
    (stable : η*D^2 ≤ 2) {m n : ℕ} (ix : Fin m↪Fin n) (e : ℝ) (eps : 0 ≤ e) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    (batchLaw P n).real {z | ∃ i j,e ≤ |(epochProd A m (z ∘ ix)-R^m) i j|} ≤
      d^2*(2*exp (-e^2/(2*((m:ℝ)*(η*D^2)^2)))) := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  let s:=fun i j=>{z : Fin m→Ω | e ≤ |(epochProd A m z-R^m) i j|}
  have a:=bounded_rowA hx η
  have ms (i j) : MeasurableSet (s i j):=measurableSet_le measurable_const (((a.epoch m).sub (BMat.constant (R^m)) i j).meas.abs)
  let mp:=iid_subsample P ix
  let f:=fun z : Fin n→Ω=>z ∘ ix
  have eq:{z : Fin n→Ω | ∃ i j,e ≤ |(epochProd A m (z ∘ ix)-R^m) i j|}=⋃ i,⋃ j,f ⁻¹' s i j:=by ext z;simp [s,f]
  change (batchLaw P n).real {z : Fin n→Ω | ∃ i j,e ≤ |(epochProd A m (z ∘ ix)-R^m) i j|} ≤ _
  rw [eq];refine (measureReal_iUnion_fintype_le _).trans ?_
  let b:=2*exp (-e^2/(2*((m:ℝ)*(η*D^2)^2)))
  have Hb (i j):(batchLaw P n).real (f ⁻¹' s i j) ≤ b:=by
    have H:=mp.measure_preimage (ms i j).nullMeasurableSet
    change (batchLaw P n) (f ⁻¹' s i j)=(batchLaw P m) (s i j) at H
    rw [measureReal_def,H];exact entry_tail P x η D hx he bound stable m i j e eps
  have H (i) := (measureReal_iUnion_fintype_le (μ:=batchLaw P n) (fun j=>f ⁻¹' s i j)).trans (sum_le_sum (fun j _=>Hb i j))
  refine (sum_le_sum (fun i _=>H i)).trans_eq ?_
  simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul];change _=(d:ℝ)^2*b;ring
end
end Recurrent.MultiEpoch
