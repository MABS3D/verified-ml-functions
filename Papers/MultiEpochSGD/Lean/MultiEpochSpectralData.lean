import Papers.MultiEpochSGD.Lean.MultiEpochSpectralFidelity
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
def normalized (f : ℕ→ℝ) (d i : ℕ) := (∑ j∈range d,f j)⁻¹*f i
theorem normalized_scale (f : ℕ→ℝ) (v : ℝ) (vp : 0<v) (d i : ℕ) :
    normalized (fun j=>v*f j) d i=normalized f d i:=by
  unfold normalized;rw [←mul_sum,_root_.mul_inv_rev,mul_assoc,←mul_assoc (v⁻¹) v,inv_mul_cancel₀ vp.ne',one_mul]

theorem power_distribution {q b : ℝ} (hq : 1<q) (hb : 0<b) (d i : ℕ) :
    let s:=powerShape q b hq hb
    s.prob d i=normalized (fun j=>(idx j)^(-q)) d i ∧ s.magnitude 1 i=(idx i)^(-b) :=by
  let s:=powerShape q b hq hb
  have E:s.mass=fun j=>(idx j)^(-q):=by
    funext j;change (idx j)^b/(idx j)^(q+b)=_
    rw [rpow_add (idx_pos j),rpow_neg (idx_pos j).le];field_simp [(rpow_pos_of_pos (idx_pos j) b).ne',(rpow_pos_of_pos (idx_pos j) q).ne']
  constructor
  · change normalized s.mass d i=_;rw [E]
  · change 1/(idx i)^b=(idx i)^(-b);rw [rpow_neg (idx_pos i).le,one_div]

theorem log_distribution {a b : ℝ} (ha : 1<a) (hb : 0<b) (d i : ℕ) :
    let s:=logShape a b ha hb
    s.prob d i=normalized (fun j=>(log (1+idx j))^b/(idx j)^a) d i ∧
      s.magnitude ((log 2)^(-b)) i=(log (1+idx i))^(-b) :=by
  let s:=logShape a b ha hb;let v:=(log 2)^(-b)
  have L:0<log 2:=log_pos (by norm_num)
  have lp (j) : 0<log (1+idx j):=log_pos (by linarith only [idx_pos j])
  have E:s.mass=fun j=>v*((log (1+idx j))^b/(idx j)^a):=by
    funext j;change (log (1+idx j)/log 2)^b/(idx j)^a=(log 2)^(-b)*_
    rw [Real.div_rpow (lp j).le L.le,rpow_neg L.le];ring
  constructor
  · change normalized s.mass d i=_;rw [E,normalized_scale _ _ (rpow_pos_of_pos L _)]
  · change (log 2)^(-b)/(log (1+idx i)/log 2)^b=_
    rw [Real.div_rpow (lp i).le L.le,rpow_neg L.le,rpow_neg (lp i).le]
    field_simp [rpow_pos_of_pos L,rpow_pos_of_pos (lp i)]

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
theorem axis_iid {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (L η : ℝ)
    {d n : ℕ} (dp : 0<d) (k : ℕ) (Θ : Ω→Vec d)
    (hi : ∀ i,Integrable (fun o=>(Θ o i)^2) P) (prior : ∀ i,(∫ o,(Θ o i)^2 ∂P)=1) :
    (∫ o,∑ xs : Fin n→Fin d,(∏ t,s.prob d (xs t).val)*
      sampleRisk (fun i=>s.prob d i.val) (fun i=>s.magnitude L i.val) (Θ o) xs η k ∂P)=s.axisRisk L η d k n :=by
  have E:∑ i : Fin d,s.prob d i.val=1:=by rw [Fin.sum_univ_eq_sum_range];exact s.sum_prob dp
  rw [lemma_I1 P (fun i : Fin d=>s.prob d i.val) (fun i=>s.magnitude L i.val) E Θ hi prior η k,s.axis_source,←Fin.sum_univ_eq_sum_range]
end SpectralShape
end
end Recurrent.MultiEpoch
