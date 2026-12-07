import Papers.Shared.Lean.Basic
namespace Recurrent.PeriLN
noncomputable section
open scoped BigOperators
def pre {d} (x : Vec d) (f n : Vec d → Vec d) : Vec d := fun j => x j+f (n x) j
def post {d} (x : Vec d) (f n : Vec d → Vec d) : Vec d := n (fun j => x j+f x j)
def peri {d} (x : Vec d) (f n₁ n₂ : Vec d → Vec d) : Vec d := fun j => x j+n₂ (f (n₁ x)) j
def mean {d} (x : Vec d) := (∑ i, x i)/d
def covariance {d} (x y : Vec d) := (∑ i, (x i-mean x)*(y i-mean y))/d
theorem variance_add {d} (x y : Vec d) :
    covariance (fun j => x j+y j) (fun j => x j+y j) =
    covariance x x+covariance y y+2*covariance x y := by
  have hm : mean (fun j => x j+y j) = mean x + mean y := by simp [mean,Finset.sum_add_distrib,add_div]
  unfold covariance
  rw [hm]
  simp only [← mul_div_assoc,← add_div,Finset.mul_sum,← Finset.sum_add_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring
def α {d} (a : Vec d) := dot a a / d
def jac {d} (a gain : Vec d) (ε : ℝ) : Mat d d :=
  let r := 1/Real.sqrt (α a+ε)
  fun p q => gain p * ((if p=q then r else 0)-r^3*a p*a q/d)
def delta {d} (logits : Vec d) (label : Fin d) : Vec d :=
  fun i => softmax logits i - if i=label then 1 else 0
def preGrad {m d} (h : Vec m) (δ : Vec d) : Mat m d := fun i j => h i*δ j
def throughNorm {m d} (h : Vec m) (δ : Vec d) (J : Mat d d) : Mat m d :=
  fun i j => h i * ∑ p, δ p * J p j
def gradientBound {m d} (h : Vec m) (γ : ℝ) (a : Vec d) :=
  4*abs γ*Real.sqrt d*Real.sqrt (dot h h)/Real.sqrt (dot a a)
def jacobianBound {d} (a : Vec d) (γ : ℝ) := 2*abs γ*Real.sqrt d/Real.sqrt (dot a a)
theorem zero_branch {d} (x g : Vec d) (n : Vec d → Vec d) (ε : ℝ) :
    peri x (fun _ _ => 0) n (rms g ε) = x := by
  funext i
  simp [peri,rms]
end
end Recurrent.PeriLN
