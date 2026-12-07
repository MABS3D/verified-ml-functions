import Papers.MultiEpochSGD.Lean.MultiEpochRelativeProduct
import Papers.MultiEpochSGD.Lean.MultiEpochPartition
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d n : ℕ}

def badBlocks (A : Ω→Sq d) (R : Sq d) (b : List (List (Fin n))) (e : ℝ) : Set (Fin n→Ω) :=
  ⋃ j : Fin b.length,{z | ∃ i l,e ≤ |(chron (fun k=>A (z k)) (b.get j)-R^(b.get j).length) i l|}

theorem measurable_bad {A : Ω→Sq d} (a : BMat A) (R : Sq d) (b : List (List (Fin n))) (e : ℝ) :
    MeasurableSet (badBlocks A R b e) := by
  apply MeasurableSet.iUnion;intro j
  let G:=fun (z : Fin n→Ω)=>chron (fun k=>A (z k)) (b.get j)-R^(b.get j).length
  have g : BMat G:=(chron_observable (fun k=>a.comp (measurable_pi_apply k)) _).sub (BMat.constant _)
  have E:{z : Fin n→Ω | ∃ i l,e ≤ |G z i l|}=⋃ i,⋃ l,{z | e ≤ |G z i l|}:=by ext z;simp
  rw [E];exact MeasurableSet.iUnion (fun i=>MeasurableSet.iUnion (fun l=>measurableSet_le measurable_const (g i l).meas.abs))

theorem all_blocks_tail (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (η D : ℝ)
    (hx : ∀ i,BVar (fun w=>x w i)) (he : 0<η) (dp : 0<D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (stable : η*D^2 ≤ 2) (b : List (List (Fin n))) (L : ℕ)
    (valid : ∀ t∈b,t.Nodup ∧ t.length ≤ L ∧ 0<t.length) (T : ℝ) (tp : 0 ≤ T) :
    let A:=fun w=>rowA η (x w)
    (batchLaw P n).real (badBlocks A (intMat P A) b (η*D^2*sqrt T)) ≤
      b.length*(d:ℝ)^2*2*exp (-T/(2*L)) := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  let e:=η*D^2*sqrt T
  have e0:0 ≤ e:=by dsimp only [e];positivity
  let s:=fun (j : Fin b.length)=>{z : Fin n→Ω | ∃ i l,e ≤ |(chron (fun k=>A (z k)) (b.get j)-R^(b.get j).length) i l|}
  have each (j : Fin b.length) : (batchLaw P n).real (s j) ≤ (d:ℝ)^2*2*exp (-T/(2*L)):=by
    let row:=b.get j;let m:=row.length
    obtain ⟨nd,len,pos⟩:=valid row (List.get_mem b j)
    let ix : Fin m↪Fin n:=⟨row.get,List.nodup_iff_injective_get.mp nd⟩
    have H:=subsample_tail P x η D hx he.le bound stable ix e e0
    have E (z : Fin n→Ω) : epochProd A m (z ∘ ix)=chron (fun k=>A (z k)) row:=sampled_list A z row
    change (batchLaw P n).real {z | ∃ i l,e ≤ |(epochProd A m (z ∘ ix)-R^m) i l|} ≤ _ at H
    simp_rw [E] at H
    have mpos:0<(m:ℝ):=by exact_mod_cast pos
    have Lpos:0<(L:ℝ):=by exact_mod_cast pos.trans_le len
    have len' : (m:ℝ) ≤ L:=by exact_mod_cast len
    have cancel: -e^2/(2*((m:ℝ)*(η*D^2)^2))= -T/(2*m):=by
      have dn : D≠0:=by intro z;rw [z] at dp;norm_num at dp
      dsimp only [e];rw [mul_pow,sq_sqrt tp];field_simp
    rw [cancel] at H
    have F: -T/(2*m) ≤ -T/(2*L):=by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith only [mul_le_mul_of_nonneg_left len' tp]
    exact H.trans (by rw [mul_assoc];exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (exp_le_exp.mpr F) (by norm_num)) (sq_nonneg _))
  change (batchLaw P n).real (⋃ j,s j) ≤ _
  refine (measureReal_iUnion_fintype_le _).trans ((sum_le_sum (fun j _=>each j)).trans_eq ?_)
  simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul];ring

theorem bad_integral (P : Measure Ω) [IsProbabilityMeasure P] (s : Set Ω) (hs : MeasurableSet s)
    (f : Ω→ℝ) (hf : BVar f) (g b : ℝ) (g0 : 0 ≤ g) (every : ∀ z,|f z| ≤ b)
    (good : ∀ z,z∉s→|f z| ≤ g) :
    |∫ z,f z ∂P| ≤ g+P.real s*b := by
  have X : |∫ z,f z ∂P| ≤ ∫ z,|f z| ∂P:=by simpa only [Real.norm_eq_abs] using norm_integral_le_integral_norm (μ:=P) f
  have hi:= (integrable_const b (μ:=P)).indicator hs
  have H:=integral_mono (hf.int P).abs ((integrable_const g).add hi) (fun z=>by
    change |f z| ≤ g+s.indicator (fun _=>b) z
    by_cases mem:z∈s
    · simpa only [Set.indicator_of_mem mem] using (every z).trans (le_add_of_nonneg_left g0)
    · simpa [mem] using good z mem)
  refine X.trans (H.trans_eq ?_)
  simp only [Pi.add_apply];rw [integral_add (integrable_const g) hi,integral_const,probReal_univ,one_smul,integral_indicator_const b hs,smul_eq_mul]
end
end Recurrent.MultiEpoch
