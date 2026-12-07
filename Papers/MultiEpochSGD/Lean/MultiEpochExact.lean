import Papers.MultiEpochSGD.Lean.MultiEpochTheory
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
namespace Recurrent.MultiEpoch
open scoped BigOperators
open MeasureTheory
noncomputable section

def coordFactor {d} (i j : Fin d) (q : ℝ) := if j=i then q else 1
theorem onehot_epoch {d n} (i : Fin d) (xs : Fin n → Fin d) (π : Equiv.Perm (Fin n)) (q θ : ℝ) :
    (∏ t, coordFactor i (xs (π t)) q) * θ = (∏ t, coordFactor i (xs t) q) * θ := by
  rw [Equiv.prod_comp π (fun t => coordFactor i (xs t) q)]
/-- Squared coordinate of the error after K passes of any permutations of the same sample. -/
theorem onehot_reuse {d n} (i : Fin d) (xs : Fin n → Fin d) (π : ℕ → Equiv.Perm (Fin n))
    (q θ : ℝ) (k : ℕ) :
    ((∏ j ∈ Finset.range k, ∏ t, coordFactor i (xs (π j t)) q) * θ)^2 =
      θ^2 * ∏ t, coordFactor i (xs t) (q^(2*k)) := by
  have E (j : ℕ) : (∏ t, coordFactor i (xs (π j t)) q) = ∏ t, coordFactor i (xs t) q :=
    Equiv.prod_comp (π j) (fun t => coordFactor i (xs t) q)
  simp_rw [E, Finset.prod_const, Finset.card_range, mul_pow, ← pow_mul, Nat.mul_comm k 2, ← Finset.prod_pow]
  rw [mul_comm]
  congr 1
  apply Finset.prod_congr rfl
  intro t _
  by_cases h : xs t = i <;> simp [coordFactor,h]

theorem cat_moment {d} (p : Vec d) (hp : ∑ j, p j = 1) (i : Fin d) (q : ℝ) :
    (∑ j, p j * coordFactor i j q) = 1 - p i + p i*q := by
  have e (j) : p j * coordFactor i j q = p j + if j=i then p i*(q-1) else 0 := by
    by_cases h : j=i
    · subst j; simp [coordFactor]; ring
    · simp [coordFactor,h]
  simp_rw [e, Finset.sum_add_distrib, hp]
  simp
  ring
/-- Expectation under iid fresh examples, each of which is reused K times. -/
theorem dataset_moment {d n} (p : Vec d) (hp : ∑ j, p j = 1) (i : Fin d) (r : ℝ) :
    (∑ xs : Fin n → Fin d, (∏ t, p (xs t)) * (∏ t, coordFactor i (xs t) r)) =
      (1-p i+p i*r)^n := by
  simp_rw [← Finset.prod_mul_distrib]
  rw [← Fintype.prod_sum (fun (_ : Fin n) (j : Fin d) => p j*coordFactor i j r)]
  simp [cat_moment p hp]
def sampleRisk {d n} (p L θ : Vec d) (xs : Fin n → Fin d) (η : ℝ) (k : ℕ) :=
  ∑ i, p i*L i/2*θ i^2 * (∏ t, coordFactor i (xs t) ((1-η*L i)^(2*k)))
theorem dataset_risk {d n} (p L θ : Vec d) (hp : ∑ j, p j=1) (η : ℝ) (k : ℕ) :
    (∑ xs : Fin n → Fin d, (∏ t, p (xs t)) * sampleRisk p L θ xs η k) =
     ∑ i, p i*L i/2*θ i^2*(1-p i+p i*(1-η*L i)^(2*k))^n := by
  simp_rw [sampleRisk, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [← dataset_moment (n:=n) p hp i, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro xs _
  ring
/-- Lemma I.1, noise-free categorical inputs and independent isotropic initial error.
Only the diagonal second moments of the prior are actually needed. -/
theorem lemma_I1 {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) {d n : ℕ}
    (p L : Vec d) (hp : ∑ j, p j=1) (Θ : Ω → Vec d)
    (hi : ∀ i, Integrable (fun ω => (Θ ω i)^2) P) (hprior : ∀ i, ∫ ω, (Θ ω i)^2 ∂P = 1)
    (η : ℝ) (k : ℕ) :
    (∫ ω, ∑ xs : Fin n → Fin d, (∏ t, p (xs t)) * sampleRisk p L (Θ ω) xs η k ∂P) =
      ∑ i, p i*L i/2*(1-p i+p i*(1-η*L i)^(2*k))^n := by
  simp_rw [dataset_risk p L _ hp]
  rw [integral_finsetSum _ (fun i _ => ((hi i).const_mul _).mul_const _)]
  simp [integral_mul_const, integral_const_mul, hprior]

def proxy (c k v z : ℝ) := c*Real.exp (-k*z)+v*z
def optimalStep (c k v : ℝ) := Real.log (c*k/v)/k
theorem at_optimal {c k v : ℝ} (hc : 0<c) (hk : 0<k) (hv : 0<v) :
    c*Real.exp (-k*optimalStep c k v) = v/k := by
  rw [optimalStep,show -k*(Real.log (c*k/v)/k) = -Real.log (c*k/v) by field_simp,
    Real.exp_neg,Real.exp_log (by positivity)]
  field_simp
theorem minimizes_proxy {c k v : ℝ} (hc : 0<c) (hk : 0<k) (hv : 0<v) (z : ℝ) :
    proxy c k v (optimalStep c k v) ≤ proxy c k v z := by
  let z0 := optimalStep c k v
  have H := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-k*(z-z0))) (div_nonneg hv.le hk.le)
  have ex : c*Real.exp (-k*z) = v/k*Real.exp (-k*(z-z0)) := by
    rw [← at_optimal hc hk hv,mul_assoc,← Real.exp_add]
    congr 2
    dsimp [z0];ring
  have hcancel : v/k*k=v := by field_simp
  change c*Real.exp (-k*z0)+v*z0 ≤ c*Real.exp (-k*z)+v*z
  rw [at_optimal hc hk hv,ex]
  nlinarith [show v/k*(-k*(z-z0)+1)=v/k-v*(z-z0) by linear_combination -(z-z0)*hcancel]
theorem proxy_deriv (c k v z : ℝ) :
    HasDerivAt (proxy c k v) (v-c*k*Real.exp (-k*z)) z := by
  have h₁ : HasDerivAt (fun x : ℝ => -k*x) (-k) z := by simpa using (hasDerivAt_id z).const_mul (-k)
  have h₂ : HasDerivAt (fun x : ℝ => v*x) v z := by simpa using (hasDerivAt_id z).const_mul v
  rw [show v-c*k*Real.exp (-k*z)=c*(Real.exp (-k*z)*(-k))+v by ring]
  exact (h₁.exp.const_mul c).add h₂
/-- Printed G.9 has λ instead of λ² in ρ. At λ=2, θ̃²=1, tr(H)σ²=4, T=10
the claimed interior stationary point has derivative -1. -/
theorem printed_G9 : HasDerivAt (proxy 1 40 1) (-1) (Real.log 20/40) := by
  have H := proxy_deriv 1 40 1 (Real.log 20/40)
  convert H using 1
  rw [show -(40:ℝ)*(Real.log 20/40) = -Real.log 20 by ring,Real.exp_neg,Real.exp_log (by norm_num)]
  norm_num
end
end Recurrent.MultiEpoch
