import Papers.MultiEpochSGD.Lean.MultiEpochCompactProduct
import Mathlib.Topology.Algebra.Group.Matrix
namespace Recurrent.MultiEpoch.OLS
noncomputable section
open Real Matrix MeasureTheory Set Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

def slabEstimate (P : Measure Ω) (x : Ω→Vec d) (A : ℝ) :=
  ∀ (b : Vec d) (i : Fin d),b i≠0→∀ r : ℝ,0 ≤ r→P.real {o | |b ⬝ᵥ x o| ≤ r} ≤ A*r/|b i|
def dataDet (x : Ω→Vec d) (o : Fin d→Ω) := Matrix.det (fun i j=>x (o i) j)
theorem det_meas (x : Ω→Vec d) (hx : ∀ i,Measurable (fun o=>x o i)) : Measurable (dataDet x):=by
  have C:Continuous (Matrix.det : Sq d→ℝ):=by fun_prop
  have D:Continuous (fun M : Fin d→Vec d=>Matrix.det M):=C
  exact D.measurable.comp (measurable_pi_lambda _ fun i=>measurable_pi_lambda _ fun j=>(hx j).comp (measurable_pi_apply i))
def hit (f : Ω→ℝ) (r : ℝ) (o : Ω) : ℝ:=if |f o| ≤ r then 1 else 0
theorem hit_obs {f : Ω→ℝ} (hf : Measurable f) (r : ℝ) : BVar (hit f r):=by
  refine ⟨Measurable.ite (measurableSet_le hf.abs measurable_const) measurable_const measurable_const,1,fun o=>?_⟩
  unfold hit;split_ifs <;> norm_num
theorem hit_integral (P : Measure Ω) (f : Ω→ℝ) (hf : Measurable f) (r : ℝ) :
    (∫ o,hit f r o ∂P)=P.real {o | |f o| ≤ r}:=by
  exact integral_indicator_one (measurableSet_le hf.abs measurable_const)

def tailCoords (x : Ω→Vec (d+1)) (o : Ω) : Vec d:=fun i=>x o i.succ
theorem tail_slab {x : Ω→Vec (d+1)} {P : Measure Ω} {A : ℝ} (h : slabEstimate P x A) : slabEstimate P (tailCoords x) A:=by
  intro b i bi r rp
  let c:Vec (d+1):=Fin.cons 0 b
  have E (o) : c ⬝ᵥ x o=b ⬝ᵥ tailCoords x o:=by simp [dotProduct,Fin.sum_univ_succ,c,tailCoords]
  have H:=h c i.succ (by simpa only [c,Fin.cons_succ] using bi) r rp
  simpa only [E,c,Fin.cons_succ] using H

def cof (x : Ω→Vec (d+1)) (s : Fin d→Ω) (j : Fin (d+1)) :=
  (-1:ℝ)^j.val*Matrix.det (fun (i l : Fin d)=>x (s i) (j.succAbove l))
omit [MeasurableSpace Ω] in
theorem det_expand (x : Ω→Vec (d+1)) (s : Fin d→Ω) (o : Ω) : dataDet x (Fin.cons o s)=cof x s ⬝ᵥ x o:=by
  rw [dataDet,Matrix.det_succ_row_zero];unfold dotProduct cof;apply sum_congr rfl;intro j _
  simp only [Fin.cons_zero]
  have E:Matrix.submatrix (fun (i j : Fin (d+1))=>x (Fin.cons (α:=fun _=>Ω) o s i) j) Fin.succ j.succAbove=(fun i l=>x (s i) (j.succAbove l)):=by ext i l;simp [Matrix.submatrix]
  rw [E];ring
omit [MeasurableSpace Ω] in
theorem cof_zero (x : Ω→Vec (d+1)) (s : Fin d→Ω) : cof x s 0=dataDet (tailCoords x) s:=by
  simp only [cof,Fin.val_zero,pow_zero,one_mul,Fin.zero_succAbove,tailCoords,dataDet]

def smallExponent (d : ℕ) := (1/2:ℝ)^d
theorem small_pos (d : ℕ) : 0<smallExponent d:=by unfold smallExponent;positivity
theorem small_le_one (d : ℕ) : smallExponent d ≤ 1:=pow_le_one₀ (by norm_num) (by norm_num)
theorem small_next (d : ℕ) : smallExponent (d+1)=smallExponent d/2:=by unfold smallExponent;rw [pow_succ];ring

/-- Anti-concentration of a square block of independent rows with arbitrary
dependence inside each row. The elementary exponent suffices for inverse moments. -/
theorem det_small (P : Measure Ω) [IsProbabilityMeasure P] {A : ℝ} (Ap : 0 ≤ A) (d : ℕ)
    (x : Ω→Vec d) (xm : ∀ i,Measurable (fun o=>x o i)) (slab : slabEstimate P x A)
    {r : ℝ} (rp : 0<r) (ru : r ≤ 1) :
    (batchLaw P d).real {o | |dataDet x o| ≤ r} ≤ (1+d*A)*r^(smallExponent d):=by
  induction d generalizing r with
  | zero=>
    have E (o : Fin 0→Ω) : dataDet x o=1:=Matrix.det_isEmpty
    by_cases h:r=1
    · subst r;simp [E]
    · have R:¬1 ≤ r:=not_le.mpr (lt_of_le_of_ne ru h)
      simp [E,R,rp.le,smallExponent]
  | succ d ih=>
    let y:=tailCoords x
    let B:=dataDet y
    let F:=hit (dataDet x) r
    let t:=√r
    have tp:0<t:=sqrt_pos.mpr rp
    have t1:t ≤ 1:=by simpa only [Real.sqrt_one] using sqrt_le_sqrt ru
    have T:t^2=r:=sq_sqrt rp.le
    let law:=batchLaw P d
    have xm':∀ i,Measurable (fun o=>y o i):=fun i=>xm i.succ
    have Bm:Measurable B:=det_meas y xm'
    have Fm:BVar F:=hit_obs (det_meas x xm) r
    obtain ⟨intg,eq⟩:=integrate_first P d Fm
    have pt (s : Fin d→Ω) : (∫ o,F (Fin.cons o s) ∂P) ≤ hit B t s+A*t:=by
      let f:=fun o=>cof x s ⬝ᵥ x o
      have fm:Measurable f:=Finset.measurable_fun_sum _ (fun j _=>measurable_const.mul (xm j))
      have X (o) : F (Fin.cons o s)=hit f r o:=by dsimp only [F,hit,f];rw [det_expand]
      simp_rw [X];rw [hit_integral P f fm r]
      by_cases good:|B s| ≤ t
      · rw [hit,if_pos good];have H:=measureReal_mono (μ:=P) (Set.subset_univ {o | |f o| ≤ r});rw [probReal_univ] at H
        linarith only [H,mul_nonneg Ap tp.le]
      · have lb:t < |cof x s 0|:=by rw [cof_zero];exact lt_of_not_ge good
        have nz:cof x s 0≠0:=abs_pos.mp (tp.trans lb)
        rw [hit,if_neg good,zero_add]
        apply (slab (cof x s) 0 nz r rp.le).trans
        rw [div_le_iff₀ (abs_pos.mpr nz)]
        nlinarith only [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left lb.le tp.le) Ap,T,congrArg (fun z=>A*z) T]
    have V:=integral_mono intg (((hit_obs Bm t).add (BVar.constant (A*t))).int law) pt
    change (∫ s,∫ o,F (Fin.cons o s) ∂P ∂law) ≤ ∫ s,hit B t s+A*t ∂law at V
    rw [integral_add ((hit_obs Bm t).int law) (integrable_const _),hit_integral law B Bm t,integral_const,probReal_univ,one_smul] at V
    have I:=ih y xm' (tail_slab slab) tp t1
    rw [←hit_integral (batchLaw P (d+1)) (dataDet x) (det_meas x xm) r]
    change (∫ o,F o ∂_ ) ≤ _;rw [eq];apply V.trans
    have p: t^(smallExponent d)=r^(smallExponent (d+1)):=by
      dsimp only [t];rw [sqrt_eq_rpow,←rpow_mul rp.le,small_next];congr 1;ring
    have h:t ≤ t^(smallExponent d):=by
      calc t=t^(1:ℝ):=(rpow_one _).symm
           _ ≤ _:=rpow_le_rpow_of_exponent_ge tp t1 (small_le_one d)
    rw [p] at I h
    change law.real {s | |B s| ≤ t} ≤ _ at I
    push_cast; nlinarith only [I,mul_le_mul_of_nonneg_left h Ap]
end
end Recurrent.MultiEpoch.OLS
