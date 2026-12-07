import Papers.MultiEpochSGD.Lean.MultiEpochShuffleRisk
import Mathlib.Analysis.Asymptotics.Defs
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter Asymptotics
open scoped BigOperators Topology

/-- Bounded design with x=0 or 1, independent label noise of either sign, all four atoms equiprobable. -/
def boundedStep (η w : ℝ) (row : Fin 4) :=
  if row.val<2 then w else if row.val=2 then (1-η)*w+η else (1-η)*w-η

def boundedRun (η : ℝ) : (n : ℕ)→(Fin n→Fin 4)→ℝ→ℝ
  | 0,_,w => w
  | n+1,x,w => boundedRun η n (fun i=>x i.succ) (boundedStep η w (x 0))

def onePassMean (η : ℝ) (n : ℕ) (w : ℝ) :=
  (∑ xs : Fin n→Fin 4,(boundedRun η n xs w)^2)/(4:ℝ)^n

theorem bounded_iid_perm (η w : ℝ) (n : ℕ) (perm : Equiv.Perm (Fin n)) :
    (∑ xs : Fin n→Fin 4,(boundedRun η n (xs ∘ perm) w)^2)/(4:ℝ)^n=onePassMean η n w := by
  let e:=Equiv.arrowCongr perm.symm (Equiv.refl (Fin 4))
  exact congrArg (fun z : ℝ=>z/(4:ℝ)^n) (Equiv.sum_comp e (fun x=>(boundedRun η n x w)^2))

theorem bounded_mean_step (η w : ℝ) (n : ℕ) :
    onePassMean η (n+1) w=(∑ j : Fin 4,onePassMean η n (boundedStep η w j))/4 := by
  let e:=Fin.consEquiv (fun _ : Fin (n+1)=>Fin 4)
  have changevars:=Equiv.sum_comp e (fun x=>(boundedRun η (n+1) x w)^2)
  unfold onePassMean
  rw [←changevars,Fintype.sum_prod_type,←Finset.sum_div,pow_succ]
  simp only [e,Fin.consEquiv_apply,boundedRun,Fin.cons_zero,Fin.cons_succ]
  ring

def rawMultiplier (η : ℝ) := (1+(1-η)^2)/2
def meanMultiplier (η : ℝ) := (1-η/2)^2

theorem bounded_step_second (η w : ℝ) :
    (∑ j : Fin 4,(boundedStep η w j)^2)/4=rawMultiplier η*w^2+η^2/2 := by
  simp [Fin.sum_univ_succ,boundedStep,rawMultiplier];ring

/-- Exact, averaged over complete data sets, at arbitrary n and initial error. -/
theorem bounded_risk_formula (η : ℝ) (n : ℕ) (w : ℝ) : onePassMean η n w=
    (rawMultiplier η)^n*w^2+η^2/2*∑ j∈range n,(rawMultiplier η)^j := by
  induction n generalizing w with
  | zero=>simp [onePassMean,boundedRun]
  | succ n ih=>
    rw [bounded_mean_step]
    simp_rw [ih]
    rw [sum_add_distrib,←mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,sum_range_succ,pow_succ]
    have H:=bounded_step_second η w
    norm_num only [Nat.cast_ofNat]
    linear_combination (rawMultiplier η)^n * H

def trueOneVar (η : ℝ) (n : ℕ) := onePassMean η n 0/4
def proxyOneVar (η : ℝ) (n : ℕ) := η^2/8*∑ j∈range n,(meanMultiplier η)^j
theorem true_variance_sum (η : ℝ) (n : ℕ) :
    trueOneVar η n=η^2/8*∑ j∈range n,(rawMultiplier η)^j := by
  rw [trueOneVar,bounded_risk_formula];ring
theorem one_surrogate_formula {η : ℝ} (h : 0<η) (hh : η ≤ 1) (n : ℕ) :
    proxyOneVar η n=withinEach (1/2) 1 η 1 n := by
  have sm : 0<1-η/2:=by linarith
  have q: (1-η/2)^2<1:=by nlinarith only [mul_pos h sm,h]
  have z:=geom_sum_mul (meanMultiplier η) n
  unfold meanMultiplier at z
  have p: (1-η*(1/2))^(2*1*n)=((1-η/2)^2)^n:=by rw [←pow_mul];congr 1;ring
  unfold proxyOneVar withinEach meanMultiplier;rw [p]
  have nz:2-η*(1/2)≠0:=by linarith
  apply (eq_div_iff nz).mpr
  linear_combination -(η/4)*z

/-- Every sample count at least two has a strict positive variance gap; this also applies
to positive vanishing step schedules. It is not an objection based only on one horizon. -/
theorem bounded_strict_gap {η : ℝ} (h : 0<η) {n : ℕ} (hn : 2 ≤ n) : proxyOneVar η n<trueOneVar η n := by
  rw [proxyOneVar,true_variance_sum]
  have m:0 ≤ meanMultiplier η:=sq_nonneg _
  have lt':meanMultiplier η<rawMultiplier η:=by
    unfold rawMultiplier meanMultiplier;nlinarith only [sq_pos_of_pos h]
  apply mul_lt_mul_of_pos_left _ (by positivity)
  apply sum_lt_sum (fun j _=>pow_le_pow_left₀ m lt'.le j)
  exact ⟨1,mem_range.mpr (by omega),by simpa using lt'⟩

theorem bounded_gap_two : trueOneVar (1/2) 2-proxyOneVar (1/2) 2=1/512 := by
  rw [true_variance_sum];norm_num [proxyOneVar,rawMultiplier,meanMultiplier,sum_range_succ]

theorem no_zero_error (η : ℕ→ℝ) (hp : ∀ᶠ n in atTop,0<η n) :
    ¬ ((fun n=>trueOneVar (η n) n-proxyOneVar (η n) n) =O[atTop] (fun _ : ℕ=>(0:ℝ))) := by
  intro H
  obtain ⟨c,hc⟩:=isBigO_iff.mp H
  have M:=hc.and (hp.and (eventually_ge_atTop 2))
  obtain ⟨n,h,q,k⟩:=M.exists
  have vs:=bounded_strict_gap q k
  simp only [Real.norm_eq_abs,abs_of_pos (sub_pos.mpr vs),abs_zero,mul_zero] at h
  linarith only [vs,h]
end
end Recurrent.MultiEpoch
