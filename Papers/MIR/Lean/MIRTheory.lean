import Papers.MIR.Lean.MIR
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
namespace Recurrent.MIR
noncomputable section
open scoped BigOperators
def chin (n u e a b α β : ℝ) := e+a/n^α+b/u^β
def quanta (n u e a b α : ℝ) := e+(a/n+b/u^(1/(1+α)))^α
def optimalN (u a b α β : ℝ) := (α*a/(β*b))^(1/α)*u^(β/α)
def repeated (n u rd rdStar rnStar e a b α β : ℝ) :=
 let un := min n (optimalN u a b α β)
 chin (eff un (n/un-1) rnStar) (eff u rd rdStar) e a b α β
def huber (δ z : ℝ) := if |z|≤δ then z^2/2 else δ*(|z|-δ/2)
def fit {n} (p y : Vec n) := ∑ i, huber (1/1000) (Real.log (p i)-Real.log (y i))
def aic (n k rss : ℝ) := n*Real.log (rss/n)+2*k
def fitted (n u : ℝ) := 0.30565+(39.2962*n^(-(0.79608:ℝ))+92.4362*u^(-(0.69676:ℝ)))^(0.17906:ℝ)
def zipf (α : ℝ) (i : ℕ) := ((i+1:ℕ):ℝ)^(-(1+α))
def zetaNorm (α : ℝ) := ∑' i : ℕ, zipf α i
def mass (α : ℝ) (i : ℕ) := zipf α i/zetaNorm α
def skillLoss (a b tail : ℝ) := a+(b-a)*tail
theorem skill_split (a b tail : ℝ) : a*(1-tail)+b*tail=skillLoss a b tail := by unfold skillLoss; ring
def dataSkills (u z τ α : ℝ) := (u/(z*τ))^(1/(1+α))
def modelSkills (n c : ℝ) := n/c
def capSkills (n u c z τ α : ℝ) := min (modelSkills n c) (dataSkills u z τ α)
def maskMean (r lc ls both neither : ℝ) :=
 (1-r)^2*both+r*(1-r)*(lc+ls)+r^2*neither
theorem mask_prob (r : ℝ) : (1-r)^2+2*r*(1-r)+r^2=1 := by ring
def sqLoss (y z : ℝ) := (y-z)^2/2
def logLoss (y z : ℝ) := Real.log (1+Real.exp (-y*z))
def αMask (h weight : ℝ) := 1+weight*h
def ηMask (α β : ℝ) := (α+β)-α^2/(α+β)
theorem mask_schur (α β : ℝ) (h : α+β≠0) : ηMask α β=β*(2*α+β)/(α+β) := by
 unfold ηMask; field_simp; ring
theorem square_profile (α β u s y : ℝ) (h : α+β≠0) :
 α*(y-u-s)^2+β*(y-u)^2+β*(y-s)^2 =
 (α+β)*(u-(y-α*s/(α+β)))^2+ηMask α β*s^2-2*β*y*s+β*y^2 := by
 unfold ηMask; field_simp; ring
abbrev CSq (d : ℕ) := Matrix (Fin d) (Fin d) ℝ
def boundedSolve {d} (cov : CSq d) (μ : Vec d) (ρ α β : ℝ) : Vec d :=
 β • ((ρ • (1 : CSq d)+ηMask α β • cov)⁻¹.mulVec μ)
def squaredRisk {d} (μ b : Vec d) (cov : CSq d) := 1-2*dot μ b+dot b (cov.mulVec b)
theorem square_gain {d} (μ b : Vec d) (cov : CSq d)
 (h : 0 < 2*dot μ b-dot b (cov.mulVec b)) : squaredRisk μ b cov < 1 := by unfold squaredRisk; linarith
theorem logistic_curvature (z : ℝ) : sigmoid z*(1-sigmoid z) ≤ 1/4 := by nlinarith [sq_nonneg (sigmoid z-1/2)]
def validationLogUpper (r0 μb b2 B : ℝ) := r0-μb/2+B^2*b2/8
theorem log_gain (r0 μb b2 B : ℝ) (h : B^2/4*b2 < μb) : validationLogUpper r0 μb b2 B < r0 := by
 unfold validationLogUpper; linarith
def alignmentProb (n μ2 B : ℝ) := 1-Real.exp (-n*μ2/(2*B^2))
def gainKernel (t κ : ℝ) := 1/(1+t)^2 - 1/(1+t+κ)^2
theorem gain_limit (κ : ℝ) (hκ : 0<κ) : gainKernel 0 κ = κ*(κ+2)/(1+κ)^2 := by
 unfold gainKernel; field_simp; ring
theorem gain_pos (t κ : ℝ) (ht : 0≤t) (hκ : 0<κ) : 0<gainKernel t κ := by
 unfold gainKernel
 apply sub_pos.mpr
 apply one_div_lt_one_div_of_lt (by positivity)
 nlinarith [mul_pos (show 0<2+2*t+κ by linarith) hκ]
def keyGain (eigen signal ρ β t : ℝ) := signal^2/eigen * gainKernel (t*eigen/ρ) (β*eigen/ρ)
end
end Recurrent.MIR
