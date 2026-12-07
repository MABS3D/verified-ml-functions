import Papers.MultiEpochSGD.Lean.MultiEpochMainLaws
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {X : Type*} [MeasurableSpace X] {n d : ℕ}

/-- Finite sums of continuous rate coefficients times bounded data observables.
Integration therefore preserves continuity for all real learning rates. -/
inductive RateSum : (ℝ→X→ℝ)→Prop where
  | atom (a : ℝ→ℝ) (b : X→ℝ) (ha : Continuous a) (hb : BVar b) :
    RateSum (fun t x=>a t*b x)
  | plus {f g} : RateSum f→RateSum g→RateSum (fun t x=>f t x+g t x)

namespace RateSum
theorem data {f : X→ℝ} (h : BVar f) : RateSum (fun _ : ℝ=>f) := by
  simpa only [one_mul] using atom (fun _=>1) f continuous_const h
theorem scalar (a : ℝ→ℝ) (ha : Continuous a) : RateSum (fun t (_ : X)=>a t) := by
  simpa only [mul_one] using atom a (fun _=>1) ha (BVar.constant 1)
theorem const (a : ℝ) : RateSum (fun _ (_ : X)=>a):=data (BVar.constant a)
theorem prod {f g : ℝ→X→ℝ} (h : RateSum f) (j : RateSum g) : RateSum (fun t x=>f t x*g t x) := by
  induction h with
  | atom a b ha hb=>
    induction j with
    | atom c e hc he=>
      convert atom (fun t=>a t*c t) (fun x=>b x*e x) (ha.mul hc) (hb.mul he) using 1
      funext t x;ring
    | plus h j ih ij=>simpa only [mul_add] using ih.plus ij
  | plus h j ih ij=>simpa only [add_mul] using ih.plus ij
theorem sum {J : Type*} [Fintype J] {f : J→ℝ→X→ℝ} (h : ∀ j,RateSum (f j)) :
    RateSum (fun t x=>∑ j,f j t x) := by
  classical
  have H (s : Finset J) : RateSum (fun t x=>∑ j∈s,f j t x):=by
    induction s using Finset.induction_on with
    | empty=>simpa using (const (X:=X) 0)
    | insert i s hi ih=>simpa only [sum_insert hi] using (h i).plus ih
  exact H univ
theorem fixed {f : ℝ→X→ℝ} (h : RateSum f) (t : ℝ) : BVar (f t) := by
  induction h with
  | atom a b ha hb=>exact (BVar.constant _).mul hb
  | plus h j ih ij=>exact ih.add ij
theorem integrate {f : ℝ→X→ℝ} (h : RateSum f) (P : Measure X) [IsFiniteMeasure P] :
    Continuous (fun t=>∫ x,f t x ∂P) := by
  induction h with
  | atom a b ha hb=>simp_rw [integral_const_mul];exact ha.mul continuous_const
  | plus h j ih ij=>
    simp_rw [fun t=>integral_add ((h.fixed t).int P) ((j.fixed t).int P)]
    exact ih.add ij
end RateSum

theorem rate_matrix (x : Fin n→X→Vec d) (hx : ∀ j i,BVar (fun z=>x j z i)) (j : Fin n) (i l : Fin d) :
    RateSum (fun t z=>rowA t (x j z) i l) := by
  change RateSum (fun t z=>(1:Sq d) i l-t*(x j z i*x j z l))
  simpa only [neg_mul,sub_eq_add_neg] using (RateSum.const ((1:Sq d) i l)).plus
    ((RateSum.scalar (fun t : ℝ=>-t) continuous_neg).prod (RateSum.data ((hx j i).mul (hx j l))))
theorem rate_chron (x : Fin n→X→Vec d) (hx : ∀ j i,BVar (fun z=>x j z i)) (s : List (Fin n)) :
    ∀ i l,RateSum (fun t z=>chron (fun j=>rowA t (x j z)) s i l) := by
  induction s with
  | nil=>intro i l;exact RateSum.const _
  | cons j s ih=>intro i l;exact RateSum.sum fun a=>(ih i a).prod (rate_matrix x hx j a l)
theorem rate_gains (x : Fin n→X→Vec d) (hx : ∀ j i,BVar (fun z=>x j z i)) (s : List (Fin n))
    (c : ℝ→X→Coeff d n) (hc : ∀ i l,RateSum (fun t z=>(c t z).gain i l)) :
    ∀ i l,RateSum (fun t z=>(s.foldl (coeffStep (fun j=>x j z) t) (c t z)).gain i l) := by
  induction s generalizing c with
  | nil=>exact hc
  | cons j s ih=>
    apply ih (fun t z=>coeffStep (fun j=>x j z) t (c t z) j)
    intro i l
    have H:=RateSum.sum (fun a=>(rate_matrix x hx j l a).prod (hc i a))
    by_cases h:i=j
    · simpa only [rowA,rowH,sampleStep,Matrix.mulVec,dotProduct,id_eq,coeffStep,if_pos h,Pi.add_apply,Pi.smul_apply,smul_eq_mul] using
        H.plus ((RateSum.scalar id continuous_id).prod (RateSum.data (hx j l)))
    · simpa only [rowA,rowH,sampleStep,Matrix.mulVec,dotProduct,id_eq,coeffStep,if_neg h,add_zero] using H

namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] (p : NoisyRegression Ω d)
theorem risk_continuous (k n : ℕ) : Continuous (p.risk k n) := by
  let x:=fun (j : Fin n) (z : Fin n→Ω)=>p.feature (z j)
  have hx (j : Fin n) (i : Fin d) : BVar (fun z=>x j z i):=(p.observable i).comp (measurable_pi_apply j)
  have b (s : List (Fin n)) : RateSum (fun t z=>testBias p.eigen (chron (fun j=>rowA t (x j z)) s *ᵥ p.initial)):=by
    refine (RateSum.const (1/2:ℝ)).prod (RateSum.sum fun i=>(RateSum.const (p.eigen i)).prod ?_)
    have H:=RateSum.sum (fun l=>(rate_chron x hx s i l).prod (RateSum.const (p.initial l)))
    simpa only [sq,Matrix.mulVec,dotProduct] using H.prod H
  have v (s : List (List (Fin n))) : RateSum (fun t z=>conditionalVariance (fun j=>x j z) (axisFactor p.eigen) t p.noise s):=by
    refine (RateSum.const (p.noise/2)).prod (RateSum.sum fun l=>RateSum.sum fun i=>?_)
    have G:=rate_gains x hx s.flatten (fun _ _=>coeffStart (0:Vec d)) (fun _ _=>RateSum.const 0)
    have H:=RateSum.sum (fun a=>(RateSum.const (axisFactor p.eigen l a)).prod (G i a))
    simpa only [sq,Matrix.mulVec,dotProduct] using H.prod H
  unfold risk actualBias actualVariance wordAvg
  exact (continuous_finsetSum _ (fun j _=>continuous_const.mul ((b (scheduleOf j).flatten).integrate (batchLaw p.law n)))).add
    (continuous_finsetSum _ (fun j _=>continuous_const.mul ((v (scheduleOf j)).integrate (batchLaw p.law n))))
end NoisyRegression
end
end Recurrent.MultiEpoch
