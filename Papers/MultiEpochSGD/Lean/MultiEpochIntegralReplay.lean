import Papers.MultiEpochSGD.Lean.MultiEpochIntegralProduct
import Mathlib.Probability.Independence.Basic
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory ProbabilityTheory Finset Filter
open scoped BigOperators
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem iid_subsample (P : Measure Ω) [IsProbabilityMeasure P] {m n : ℕ} (e : Fin m↪Fin n) :
    MeasurePreserving (fun z : Fin n→Ω=>fun i=>z (e i)) (batchLaw P n) (batchLaw P m) := by
  let f:=fun i : Fin n=>Function.eval (β:=fun _ : Fin n=>Ω) i
  have ind : iIndepFun f (batchLaw P n) :=
    iIndepFun_pi (μ:=fun _ : Fin n=>P) (X:=fun _ : Fin n=>id) (fun _=>measurable_id.aemeasurable)
  have reduced:=iIndepFun.precomp e.injective ind
  have map:=iIndepFun.map_fun_eq_pi_map (fun j=>(measurable_pi_apply (e j)).aemeasurable) reduced
  have ev (i : Fin n) : (batchLaw P n).map (f i)=P := (measurePreserving_eval (fun _ : Fin n=>P) i).map_eq
  refine ⟨measurable_pi_lambda _ (fun j=>measurable_pi_apply (e j)),map.trans ?_⟩
  apply congrArg Measure.pi;funext i;exact ev (e i)

theorem block_rv {k : ℕ} {A : Ω→Fin k→Sq d} (h : ∀ i,BMat (fun w=>A w i)) :
    BMat (fun w=>blockProd k (A w)) := by
  induction k with
  | zero=>exact BMat.constant _
  | succ k ih=>exact (ih (A:=fun w i=>A w i.succ) (fun i=>h _)).mul (h 0)

theorem integrated_blocks (P : Measure Ω) [IsProbabilityMeasure P] (n : ℕ) (A : Ω→Fin n→Sq d)
    (B : Fin n→Sq d) (a : ∀ i,BMat (fun w=>A w i)) (ha : ∀ w i,Contractive (A w i))
    (hb : ∀ i,Contractive (B i).transpose) (b : Fin n→ℝ)
    (err : ∀ i,(∫ w,frob2 (A w i-B i) ∂P) ≤ b i) :
    (∫ w,frob2 (blockProd n (A w)-blockProd n B) ∂P) ≤ n*∑ i,b i := by
  have h (i) := ((a i).sub (BMat.constant (B i))).energy
  have H:=integral_mono (((block_rv a).sub (BMat.constant (blockProd n B))).energy.int P)
    (((BVar.constant (n:ℝ)).mul (BVar.sum h)).int P) (fun w=>blocks_sq n (A w) B (ha w) hb)
  rw [integral_const_mul,integral_finsetSum _ (fun i _=>(h i).int P)] at H
  exact H.trans (mul_le_mul_of_nonneg_left (sum_le_sum (fun i _=>err i)) (Nat.cast_nonneg _))

/-- Each block may visit any ordered list of distinct rows from the same sampled
dataset. In particular, this covers every suffix of a fixed multi-epoch shuffle. -/
theorem arbitrary_bounded_replay (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d)
    (m : ∀ j,Measurable (fun o=>x o j)) (η D : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2)
    (bound : ∀ w,venergy (x w) ≤ D^2) (n k : ℕ) (len : Fin k→ℕ)
    (order : ∀ j,Fin (len j)↪Fin n) :
    let A:=fun w=>rowA η (x w)
    let R:=intMat P A
    let B:=fun (z : Fin n→Ω) (j : Fin k)=>epochProd A (len j) (fun i=>z (order j i))
    (∫ z,frob2 (blockProd k (B z)-R^(∑ j,len j)) ∂(batchLaw P n)) ≤ k*(∑ j,(len j:ℝ))*η^2*D^4 := by
  let A:=fun w=>rowA η (x w)
  let R:=intMat P A
  let B:=fun (z : Fin n→Ω) (j : Fin k)=>epochProd A (len j) (fun i=>z (order j i))
  have a:BMat A:=bounded_rowA (bounded_feature m bound) η
  have C (w) : Contractive (A w):=row_contractive _ he ((mul_le_mul_of_nonneg_left (bound w) he).trans stable)
  have b (j) : BMat (fun z=>B z j):=(a.epoch (len j)).comp (iid_subsample P (order j)).measurable
  have cR : Contractive R.transpose:=(int_row_sym P η (x:=x)) ▸ int_contractive P a C
  have cB (j : Fin k) : Contractive (R^(len j)).transpose:=by rw [transpose_pow];exact pow_contractive cR _
  have each (j : Fin k) : (∫ z,frob2 (B z j-R^(len j)) ∂(batchLaw P n)) ≤ (len j:ℝ)*η^2*D^4 := by
    let g:=fun t=>frob2 (epochProd A (len j) t-R^(len j))
    have hg:BVar g:=((a.epoch (len j)).sub (BMat.constant (R^(len j)))).energy
    let mp:=iid_subsample P (order j)
    change (∫ z,g (fun i=>z (order j i)) ∂(batchLaw P n)) ≤ _
    have eq : (∫ t,g t ∂(batchLaw P (len j)))=∫ z,g (fun i=>z (order j i)) ∂(batchLaw P n) := by
      conv_lhs => rw [←mp.map_eq]
      exact integral_map mp.measurable.aemeasurable hg.meas.aestronglyMeasurable
    rw [←eq]
    exact arbitrary_bounded_epoch P x m η D he stable bound (len j) (Equiv.refl _)
  have H:=integrated_blocks (batchLaw P n) k B (fun j=>R^(len j)) b (fun z j=>epoch_contractive A C _ _) cB _ each
  rw [block_powers] at H
  change (∫ z,frob2 (blockProd k (B z)-R^(∑ j,len j)) ∂(batchLaw P n)) ≤ _
  simpa only [←sum_mul,mul_assoc] using H
end
end Recurrent.MultiEpoch
