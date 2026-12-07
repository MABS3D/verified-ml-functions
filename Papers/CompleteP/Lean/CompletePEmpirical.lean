import Papers.CompleteP.Lean.CompletePGaussian
/-! An empirical Gaussian projection moment remains consistent when its
direction is estimated from the same data. The proof uses a deterministic
Lipschitz bound and two independent applications of the strong law, without
assuming independence between the direction and the sample. -/
namespace Recurrent.CompleteP.Width
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal Topology

abbrev streams (q : ℕ) := Measure.infinitePi (fun _ : ℕ=>stdGaussian (E q))
def avg {β : Type*} (z : ℕ→β) (n : ℕ) (f : β→ℝ) := (∑ i∈range n,f (z i))/n
def emp {q} (φ : ℝ→ℝ) (z : ℕ→E q) (n : ℕ) (a : E q) :=
  avg z n (fun v=>(φ ⟪a,v⟫_ℝ)^2)
def envelope {q} (v : E q) := (1+‖v‖)^2

theorem avg_lln {q} {f : E q→ℝ} (mf : Measurable f) (hi : Integrable f (stdGaussian (E q))) :
    ∀ᵐ z ∂streams q,Tendsto (fun n=>avg z n f) atTop (𝓝 (∫ v,f v ∂stdGaussian (E q))) := by
  let X:=fun (i : ℕ) (z : ℕ→E q)=>f (z i)
  have pres (i : ℕ) := measurePreserving_eval_infinitePi (fun _ : ℕ=>stdGaussian (E q)) i
  have xi : Integrable (X 0) (streams q):=(pres 0).integrable_comp_of_integrable hi
  have law (i : ℕ) : (streams q).map (X i)=(stdGaussian (E q)).map f:=by
    change (streams q).map (f ∘ Function.eval i)=_
    rw [←Measure.map_map mf (pres i).measurable,(pres i).map_eq]
  have ident (i) : IdentDistrib (X i) (X 0) (streams q) (streams q):=
    ⟨(mf.comp (pres i).measurable).aemeasurable,(mf.comp (pres 0).measurable).aemeasurable,
     (law i).trans (law 0).symm⟩
  have indep:=iIndepFun_infinitePi (P:=fun _ : ℕ=>stdGaussian (E q)) (X:=fun _=>f) (fun _=>mf)
  have H:=strong_law_ae_real X xi (fun _ _ hij=>indep.indepFun hij) ident
  have e : (∫ z,X 0 z ∂streams q)=∫ v,f v ∂stdGaussian (E q):=by
    rw [←(pres 0).map_eq,integral_map (pres 0).measurable.aemeasurable mf.aestronglyMeasurable]
  simpa only [e,avg,X] using H

theorem envelope_integrable (q : ℕ) : Integrable (envelope (q:=q)) (stdGaussian (E q)) := by
  have a : MemLp (fun _ : E q=>(1:ℝ)) 2 (stdGaussian (E q)):=memLp_const _
  have b : MemLp (fun z : E q=>‖z‖) 2 (stdGaussian (E q)):=IsGaussian.memLp_two_id.norm
  exact (a.add b).integrable_mul (a.add b) |>.congr (by filter_upwards with z;simp [envelope,sq])

private theorem lipabs {K : ℝ≥0} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (x y : ℝ) :
    |φ x-φ y|≤(K:ℝ)*|x-y| := by simpa [Real.dist_eq] using lp.dist_le_mul x y

private theorem growth {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (a v : E q) :
    |φ ⟪a,v⟫_ℝ|≤(|φ 0|+K*‖a‖)*(1+‖v‖) := by
  have l:=lipabs lp ⟪a,v⟫_ℝ 0
  rw [sub_zero] at l
  have t:=abs_sub_abs_le_abs_sub (φ ⟪a,v⟫_ℝ) (φ 0)
  have m:=mul_le_mul_of_nonneg_left (abs_real_inner_le_norm a v) K.property
  calc
    _ ≤ |φ 0| + ((K:ℝ)*‖a‖)*‖v‖ := by rw [mul_assoc];exact (sub_le_iff_le_add'.mp (t.trans (l.trans m)))
    _ ≤ |φ 0| *(1+‖v‖) + ((K:ℝ)*‖a‖)*(1+‖v‖) := by
      apply add_le_add
      · exact le_mul_of_one_le_right (abs_nonneg _) (by linarith only [norm_nonneg v])
      · gcongr;linarith
    _ = _ := by ring

theorem moment_integrable {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (a : E q) :
    Integrable (fun z=>(φ ⟪a,z⟫_ℝ)^2) (stdGaussian (E q)) := by
  apply ((envelope_integrable q).const_mul ((|φ 0|+K*‖a‖)^2)).mono'
    (by have := lp.continuous;fun_prop)
  filter_upwards with v
  rw [Real.norm_of_nonneg (sq_nonneg _),←sq_abs (φ _),envelope,←mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (growth lp a v) 2

def diffFactor {q} (K : ℝ≥0) (φ : ℝ→ℝ) (a b : E q) :=
  (K:ℝ)*‖a-b‖*((|φ 0|+K*‖a‖)+(|φ 0|+K*‖b‖))

private theorem point_bound {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (a b v : E q) :
    |(φ ⟪a,v⟫_ℝ)^2-(φ ⟪b,v⟫_ℝ)^2|≤diffFactor K φ a b*envelope v := by
  let x:=φ ⟪a,v⟫_ℝ
  let y:=φ ⟪b,v⟫_ℝ
  have hxy : |x-y|≤((K:ℝ)*‖a-b‖)*(1+‖v‖):=by
    have l:=lipabs lp ⟪a,v⟫_ℝ ⟪b,v⟫_ℝ
    rw [←inner_sub_left] at l
    have m:=mul_le_mul_of_nonneg_left (abs_real_inner_le_norm (a-b) v) K.property
    dsimp [x,y]
    calc
      _ ≤ (K:ℝ)*(‖a-b‖*‖v‖) := l.trans m
      _ = ((K:ℝ)*‖a-b‖)*‖v‖ := (mul_assoc ..).symm
      _ ≤ _ := by gcongr;linarith
  have hsum : |x+y|≤((|φ 0|+K*‖a‖)+(|φ 0|+K*‖b‖))*(1+‖v‖):=by
    rw [add_mul];exact (abs_add_le ..).trans (add_le_add (growth lp a v) (growth lp b v))
  change |x^2-y^2|≤_
  rw [show x^2-y^2=(x-y)*(x+y) by ring,abs_mul]
  calc
    _ ≤ _ := mul_le_mul hxy hsum (abs_nonneg _) (by positivity)
    _ = _ := by unfold diffFactor envelope;ring

theorem emp_bound {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (z : ℕ→E q) (n : ℕ) (a b : E q) :
    |emp φ z n a-emp φ z n b|≤diffFactor K φ a b*avg z n envelope := by
  unfold emp avg
  rw [←sub_div,←Finset.sum_sub_distrib,abs_div,abs_of_nonneg (Nat.cast_nonneg n : (0:ℝ)≤n),←mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  rw [Finset.mul_sum]
  exact (Finset.abs_sum_le_sum_abs ..).trans (sum_le_sum fun i _=>point_bound lp a b (z i))

theorem empirical_consistent {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (a : E q) :
    ∀ᵐ z ∂streams q, ∀ A : ℕ→E q,Tendsto A atTop (𝓝 a) →
      Tendsto (fun n=>emp φ z n (A n)) atTop (𝓝 (moment φ a)) := by
  have H1:=avg_lln (f:=fun v : E q=>(φ ⟪a,v⟫_ℝ)^2) (by have:=lp.continuous;fun_prop) (moment_integrable lp a)
  have H2:=avg_lln (f:=envelope (q:=q)) (by unfold envelope;fun_prop) (envelope_integrable q)
  filter_upwards [H1,H2] with z h1 h2
  intro A hA
  have df : Tendsto (fun n=>diffFactor K φ (A n) a) atTop (𝓝 0):=by
    have v := ((tendsto_const_nhds (x:=(K:ℝ))).mul ((hA.sub_const a).norm)).mul
      ((tendsto_const_nhds (x:=|φ 0|)).add (hA.norm.const_mul (K:ℝ)) |>.add_const (|φ 0|+K*‖a‖))
    simpa [diffFactor] using v
  have zr:=df.mul h2
  rw [zero_mul] at zr
  have delta : Tendsto (fun n=>emp φ z n (A n)-emp φ z n a) atTop (𝓝 0):=
    squeeze_zero_norm (fun n=>by simpa only [Real.norm_eq_abs] using emp_bound lp z n (A n) a) zr
  have lim:=delta.add h1
  simpa only [emp,sub_add_cancel,zero_add,moment] using lim

end
end Recurrent.CompleteP.Width
