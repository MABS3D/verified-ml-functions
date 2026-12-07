import Papers.AnytimePretraining.Lean.AnytimeWindowRisk
import Mathlib.Analysis.SumIntegralComparisons
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.PSeries
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators
open Finset Real MeasureTheory
def powerRate (τ γ : ℝ) (p : ℕ) := τ*((p+1:ℕ):ℝ)^(-γ)
def powerConst (q : ℝ) (n : ℕ) := if q<1 then 1/(1-q) else 1+log n
theorem power_sum {q : ℝ} (hq : 0 ≤ q) (h1 : q ≤ 1) {n : ℕ} (hn : 0<n) :
    (∑ p∈range n,((p+1:ℕ):ℝ)^(-q)) ≤ powerConst q n*(n:ℝ)^(1-q) := by
  let f : ℝ→ℝ:=fun x=>x^(-q)
  have ant : AntitoneOn f (Set.Icc (1:ℝ) (n:ℝ)) := fun x hx _ _ h=>
    Real.rpow_le_rpow_of_nonpos (by linarith [hx.1]) h (neg_nonpos.mpr hq)
  have H := AntitoneOn.sum_le_integral_Ico (f:=f) (show 1 ≤ n by omega) (by simpa using ant)
  change (∑ i∈Ico 1 n,((i+1:ℕ):ℝ)^(-q)) ≤ ∫ x in (↑(1:ℕ):ℝ)..(n:ℝ), x^(-q) at H
  simp only [Nat.cast_one] at H
  rw [←sum_range_add_sum_Ico (f:=fun p=>((p+1:ℕ):ℝ)^(-q)) (show 1 ≤ n by omega)]
  simp only [sum_range_one,zero_add,Nat.cast_one,one_rpow]
  rcases h1.lt_or_eq with hh|rfl
  · rw [integral_rpow (Or.inl (by linarith)),one_rpow,show -q+1=1-q by ring] at H
    rw [powerConst,if_pos hh]
    have h := (le_div_iff₀ (by linarith : 0<1-q)).mp H
    rw [one_div_mul_eq_div,(le_div_iff₀ (by linarith : 0<1-q))]
    linarith
  · simp only [Real.rpow_neg_one] at H
    rw [integral_inv_of_pos zero_lt_one (by exact_mod_cast hn),div_one] at H
    simpa [powerConst,Real.rpow_neg_one] using add_le_add (le_refl 1) H

theorem rate_anti {τ γ : ℝ} (hτ : 0 ≤ τ) (hg : 0 ≤ γ) : Antitone (powerRate τ γ) := by
  intro n m h
  exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_nonpos (by positivity)
    (by exact_mod_cast (Nat.succ_le_succ h)) (neg_nonpos.mpr hg)) hτ

theorem rate_squares {τ γ : ℝ} (hg : 0 ≤ γ) (hh : γ ≤ 1/2) {n : ℕ} (hn : 0<n) :
    (∑ p∈range n,(powerRate τ γ p)^2) ≤ τ^2*(powerConst (2*γ) n*(n:ℝ)^(1-2*γ)) := by
  have E (p : ℕ) : (powerRate τ γ p)^2=τ^2*((p+1:ℕ):ℝ)^(-(2*γ)) := by
    rw [powerRate,mul_pow,←Real.rpow_mul_natCast (by positivity : 0 ≤ ((p+1:ℕ):ℝ))]
    congr 2;push_cast;ring
  simp_rw [E];rw [←mul_sum]
  exact mul_le_mul_of_nonneg_left (power_sum (by linarith) (by linarith) hn) (sq_nonneg _)

/-- Genuine infinite tail estimate for the capacity and source assumptions. -/
theorem power_tail_interval {p : ℝ} (hp : 1<p) {k n : ℕ} (hk : 0<k) (hkn : k ≤ n) :
    (∑ i∈Ico k n,((i+1:ℕ):ℝ)^(-p)) ≤ (k:ℝ)^(1-p)/(p-1) := by
  have hk' : (0:ℝ)<k := by exact_mod_cast hk
  have ant : AntitoneOn (fun x : ℝ=>x^(-p)) (Set.Icc (k:ℝ) (n:ℝ)) :=
    fun x hx _ _ h=>Real.rpow_le_rpow_of_nonpos (hk'.trans_le hx.1) h (by linarith)
  have H:=ant.sum_le_integral_Ico hkn
  have zero : (0:ℝ) ∉ Set.uIcc (k:ℝ) (n:ℝ) := by
    rw [Set.uIcc_of_le (by exact_mod_cast hkn)];exact fun h=>hk'.not_ge h.1
  rw [integral_rpow (Or.inr ⟨by linarith,zero⟩),show -p+1=1-p by ring] at H
  have h := (le_div_iff_of_neg (by linarith : 1-p<0)).mp H
  apply (le_div_iff₀ (by linarith : 0<p-1)).mpr
  linarith [Real.rpow_nonneg (Nat.cast_nonneg n : (0:ℝ) ≤ n) (1-p)]

theorem power_tail {p : ℝ} (hp : 1<p) {k : ℕ} (hk : 0<k) :
    Summable (fun j : ℕ=>((k+j+1:ℕ):ℝ)^(-p)) ∧
    (∑' j : ℕ,((k+j+1:ℕ):ℝ)^(-p)) ≤ (k:ℝ)^(1-p)/(p-1) := by
  have s := Real.summable_nat_rpow.mpr (by linarith : -p < -1)
  have ss : Summable (fun j : ℕ=>((k+j+1:ℕ):ℝ)^(-p)) := by
    simpa only [Nat.add_comm k, Nat.add_assoc] using (summable_nat_add_iff (k+1)).mpr s
  refine ⟨ss,le_of_tendsto_of_tendsto' ss.hasSum.tendsto_sum_nat tendsto_const_nhds ?_⟩
  intro n
  have H:=power_tail_interval hp hk (show k ≤ n+k by omega)
  have shift := Finset.sum_Ico_add (fun i=>((i+1:ℕ):ℝ)^(-p)) 0 n k
  simp only [zero_add,Nat.Ico_zero_eq_range] at shift
  rw [←shift] at H
  simpa only [Nat.Ico_zero_eq_range,Nat.add_comm k] using H

end
end Recurrent.Anytime
