import Papers.MultiEpochSGD.Lean.MultiEpochSpectralData
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory Filter
open scoped BigOperators Topology

/-- Scalar centered SGD. The learning rate may vary with the position of the visit. -/
def scalarPath (x z h : ℕ→ℝ) : ℕ→ℝ
  | 0=>0
  | t+1=>(1-h t*(x t)^2)*scalarPath x z h t+h t*z t*x t

theorem scalar_path_cap (x z h : ℕ→ℝ) (H : ℝ) (hc : H ≤ 1) (hx : ∀ t,|x t| ≤ 1)
    (hz : ∀ t,|z t| ≤ 1) (steps : ∀ t,0 ≤ h t ∧ h t ≤ H) (n : ℕ) :
    |scalarPath x z h n| ≤ n*H :=by
  induction n with
  | zero=>simp [scalarPath]
  | succ n ih=>
    have s:=steps n
    have X:(x n)^2 ≤ 1:=by simpa only [one_pow,sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hx n) 2
    have A:0 ≤ 1-h n*(x n)^2:=sub_nonneg.mpr (mul_le_one₀ (s.2.trans hc) (sq_nonneg _) X)
    have U:1-h n*(x n)^2 ≤ 1:=sub_le_self 1 (mul_nonneg s.1 (sq_nonneg _))
    apply (abs_add_le ..).trans
    rw [abs_mul,abs_of_nonneg A,abs_mul,abs_mul,abs_of_nonneg s.1,Nat.cast_succ]
    have V: h n * |z n| * |x n| ≤ H:=((mul_le_of_le_one_right (mul_nonneg s.1 (abs_nonneg _)) (hx n)).trans (mul_le_of_le_one_right s.1 (hz n))).trans s.2
    linarith only [V,(mul_le_of_le_one_left (abs_nonneg _) U).trans ih]

theorem scalar_path_observable {Ω : Type*} [MeasurableSpace Ω] (x z : Ω→ℕ→ℝ) (h : ℕ→ℝ)
    (hx : ∀ t,BVar (fun o=>x o t)) (hz : ∀ t,BVar (fun o=>z o t)) (n : ℕ) :
    BVar (fun o=>scalarPath (x o) (z o) h n) :=by
  induction n with
  | zero=>exact BVar.constant 0
  | succ n ih=>
    exact (((BVar.constant 1).sub ((BVar.constant (h n)).mul (hx n).square)).mul ih).add
      (((BVar.constant (h n)).mul (hz n)).mul (hx n))

def horizonRate (N t : ℕ) := polynomialLR (1/((N:ℝ)+1)^2) 1 1 t
theorem horizon_adm (N t : ℕ) : 0<horizonRate N t ∧ horizonRate N t ≤ 1/((N:ℝ)+1)^2 :=by
  dsimp only [horizonRate,polynomialLR];rw [rpow_one,one_mul];constructor
  · positivity
  · exact div_le_self (by positivity) (le_add_of_nonneg_right (Nat.cast_nonneg t))

theorem horizon_energy (N : ℕ) (x z : ℕ→ℝ) (hx : ∀ t,|x t| ≤ 1) (hz : ∀ t,|z t| ≤ 1) :
    (N:ℝ)*(scalarPath x z (horizonRate N) N)^2 ≤ 1/((N:ℝ)+1) :=by
  let v:=scalarPath x z (horizonRate N) N
  have np:0<(N:ℝ)+1:=by positivity
  have a:1/((N:ℝ)+1)^2 ≤ 1:=(div_le_one (sq_pos_of_pos np)).mpr (by nlinarith only [Nat.cast_nonneg N (α:=ℝ),sq_nonneg (N:ℝ)])
  have H:=scalar_path_cap x z _ _ a hx hz (fun t=>⟨(horizon_adm N t).1.le,(horizon_adm N t).2⟩) N
  have V: v^2 ≤ ((N:ℝ)*(1/((N:ℝ)+1)^2))^2:=by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) H 2
  apply (mul_le_mul_of_nonneg_left V (Nat.cast_nonneg N)).trans
  field_simp [np.ne'];nlinarith only [sq_nonneg (N:ℝ),Nat.cast_nonneg N (α:=ℝ),pow_nonneg (Nat.cast_nonneg N : 0 ≤ (N:ℝ)) 3]

/-- At zero teacher, any bounded centered label noise of variance one and any
bounded continuous design in dimension one can be used. This counterexample
concerns a bound uniform over the schedules allowed to depend on the horizon. -/
theorem vanishing_tuned_risk {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (x z : ℕ→Ω→ℕ→ℝ) (hx : ∀ N o t,|x N o t| ≤ 1) (hz : ∀ N o t,|z N o t| ≤ 1)
    (obs : ∀ N,BVar (fun o=>(scalarPath (x N o) (z N o) (horizonRate N) N)^2)) (lam : ℝ) (cov : lam∈Set.Icc (0:ℝ) 1) :
    Tendsto (fun N : ℕ=>(N:ℝ)*(lam/2*(∫ o,(scalarPath (x N o) (z N o) (horizonRate N) N)^2 ∂P))) atTop (𝓝 0) :=by
  have C:Tendsto (fun n : ℕ=>1/((n:ℝ)+1)) atTop (𝓝 0):=tendsto_one_div_add_atTop_nhds_zero_nat
  apply squeeze_zero' (Eventually.of_forall fun N=>mul_nonneg (Nat.cast_nonneg N) (mul_nonneg (by linarith only [cov.1]) (integral_nonneg (fun _=>sq_nonneg _)))) _ C
  apply Eventually.of_forall;intro N
  have H:=integral_mono (((obs N).int P).const_mul (N:ℝ)) (integrable_const (1/((N:ℝ)+1))) (fun o=>horizon_energy N (x N o) (z N o) (hx N o) (hz N o))
  rw [integral_const_mul,integral_const,probReal_univ,one_smul] at H
  have pos:=integral_nonneg (μ:=P) (f:=fun o=>(scalarPath (x N o) (z N o) (horizonRate N) N)^2) (fun _=>sq_nonneg _)
  nlinarith only [H,mul_le_of_le_one_left (mul_nonneg (Nat.cast_nonneg N : 0 ≤ (N:ℝ)) pos) (show lam/2 ≤ 1 by linarith only [cov.2])]
end
end Recurrent.MultiEpoch
