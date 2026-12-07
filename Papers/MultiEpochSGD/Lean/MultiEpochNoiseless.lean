import Papers.MultiEpochSGD.Lean.MultiEpochExact
import Papers.MultiEpochSGD.Lean.MultiEpochWord
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics

/-- Scalar Bernoulli feature, truth one, initial weight zero, noise identically zero.
This is strongly convex in population. Feature zero is an uninformative row. -/
def noiselessMean (η : ℝ) (k n : ℕ) := (1/4:ℝ)*(1/2+(1/2)*(1-η)^(2*k))^n

theorem scalar_noiseless_step (e η : ℝ) (j : Fin 2) :
    e-η*(j.val:ℝ)*(j.val*e)=coordFactor (1 : Fin 2) j (1-η)*e := by
  fin_cases j <;> norm_num [coordFactor]
  ring

/-- Direct average over complete IID datasets and every fixed collection of reshuffles. -/
theorem noise_free_dataset (η : ℝ) (n k : ℕ) (perm : ℕ→Equiv.Perm (Fin n)) :
    wordAvg (fun _ : Fin 2=>(1/2:ℝ)) n (fun xs=>(1/4:ℝ)*
      ((∏ j∈range k,∏ t,coordFactor (1 : Fin 2) (xs (perm j t)) (1-η))*(-1))^2)=noiselessMean η k n := by
  let p:=fun _ : Fin 2=>(1/2:ℝ)
  have tot:(∑ i,p i)=1:=by norm_num [p,Fin.sum_univ_succ]
  have F (xs : Fin n→Fin 2):((∏ j∈range k,∏ t,coordFactor (1:Fin 2) (xs (perm j t)) (1-η))*(-1))^2 =
       ∏ t,coordFactor (1 : Fin 2) (xs t) ((1-η)^(2*k)) := by
    simpa using onehot_reuse (1:Fin 2) xs perm (1-η) (-1) k
  unfold wordAvg wordMass
  simp_rw [F,mul_left_comm _ (1/4:ℝ)];rw [←mul_sum]
  rw [dataset_moment (n:=n) p tot]
  unfold noiselessMean p;norm_num

def noiselessOpt (k n : ℕ) := noiselessMean 1 k n

theorem noiseless_at_one {k : ℕ} (hk : k≠0) (n : ℕ) :
    noiselessOpt k n=(1/4:ℝ)*(1/2:ℝ)^n := by simp [noiselessOpt,noiselessMean,hk]

/-- The admissible learning rate 1 attains the true global minimum.
For every finite n the all-zero dataset has probability 2^(-n). -/
theorem noiseless_minimum {k : ℕ} (hk : k≠0) (n : ℕ) (η : ℝ) :
    noiselessOpt k n ≤ noiselessMean η k n := by
  rw [noiseless_at_one hk];unfold noiselessMean
  have pos : 0 ≤ (1-η)^(2*k):=by rw [pow_mul];exact pow_nonneg (sq_nonneg _) _
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) (le_add_of_nonneg_right (by positivity)) n) (by norm_num)

theorem noiseless_feasible {k : ℕ} (hk : k≠0) (n : ℕ) : ∃ t,noiselessOpt 1 t ≤ noiselessOpt k n :=
  ⟨n,by rw [noiseless_at_one one_ne_zero,noiseless_at_one hk]⟩

theorem noiseless_match_iff {k : ℕ} (hk : k≠0) (n t : ℕ) :
    noiselessOpt 1 t ≤ noiselessOpt k n ↔ n ≤ t := by
  rw [noiseless_at_one one_ne_zero,noiseless_at_one hk,mul_le_mul_iff_right₀ (by norm_num : (0:ℝ)<1/4)]
  exact (pow_right_strictAnti₀ (by norm_num : (0:ℝ)<1/2) (by norm_num : (1/2:ℝ)<1)).le_iff_ge

theorem noiseless_reuse {k n : ℕ} (hk : k≠0) (hn : n≠0) :
    effectiveReuse noiselessOpt k n (noiseless_feasible hk n)=1 := by
  let h:=noiseless_feasible hk n
  have geq:= (noiseless_match_iff hk n _).mp (Nat.find_spec h)
  have leq:=Nat.find_min' h ((noiseless_match_iff hk n n).mpr le_rfl)
  unfold effectiveReuse;rw [le_antisymm leq geq];exact div_self (by exact_mod_cast hn)

theorem two_epochs_small : (fun _ : ℕ=>(2:ℝ)) =o[atTop] (fun n : ℕ=>log n) := by
  apply isLittleO_const_left.mpr (Or.inr _)
  exact tendsto_norm_atTop_atTop.comp (tendsto_log_atTop.comp tendsto_natCast_atTop_atTop)

theorem noise_free_false_low_risk : ¬ ((fun n : ℕ=>noiselessOpt 2 n) ~[atTop]
    fun n=>lowRisk 0 (1/2) (1/2) (2*n)) := by
  intro H
  have eq : (fun n : ℕ=>lowRisk 0 (1/2) (1/2) (2*n))=(0 : ℕ→ℝ) := by funext n;simp [lowRisk]
  rw [eq] at H
  obtain ⟨n,hn⟩:=(isEquivalent_zero_iff_eventually_zero.mp H).exists
  have pos : 0<noiselessOpt 2 n := by rw [noiseless_at_one (by decide : 2≠0)];positivity
  exact pos.ne' hn

theorem noise_free_false_low_reuse : ¬ ((fun n : ℕ=>effectiveReuse noiselessOpt 2 n
    (noiseless_feasible (by decide) n)) ~[atTop] fun _=>(2:ℝ)) := by
  intro H
  have h : ∀ᶠ n : ℕ in atTop,effectiveReuse noiselessOpt 2 n (noiseless_feasible (by decide) n)=1 :=
    (eventually_ge_atTop 1).mono fun n hn=>noiseless_reuse (by decide) (by omega)
  have t:= (isEquivalent_const_iff_tendsto (by norm_num : (2:ℝ)≠0)).mp H
  have eq : (fun n : ℕ=>effectiveReuse noiselessOpt 2 n (noiseless_feasible (by decide) n)) =ᶠ[atTop] (fun _=>1) := h
  have t1:Tendsto (fun n : ℕ=>effectiveReuse noiselessOpt 2 n (noiseless_feasible (by decide) n)) atTop (𝓝 1) :=
    (tendsto_congr' eq).mpr tendsto_const_nhds
  exact (by norm_num : (1:ℝ)≠2) (tendsto_nhds_unique t1 t)
end
end Recurrent.MultiEpoch
