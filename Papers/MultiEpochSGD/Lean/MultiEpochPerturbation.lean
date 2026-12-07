import Papers.MultiEpochSGD.Lean.MultiEpochIntegralReplay
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {d n k : ℕ}

def vsize (x : Vec d) := sqrt (venergy x)
def fsize (A : Sq d) := sqrt (frob2 A)
theorem vpos (x : Vec d) : 0 ≤ venergy x := sum_nonneg fun _ _=>sq_nonneg _
theorem dot_bound (u x : Vec d) : |u ⬝ᵥ x| ≤ vsize u*vsize x := by
  have H := sum_mul_sq_le_sq_mul_sq univ u x
  have U:=sq_sqrt (vpos u);have X:=sq_sqrt (vpos x)
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _))).mp
  rw [sq_abs,mul_pow,U,X];exact H

theorem frob_vec_energy (M : Sq d) (x : Vec d) : venergy (M *ᵥ x) ≤ frob2 M*venergy x := by
  rw [←frob_transpose M];dsimp only [frob2,venergy]
  rw [sum_mul];apply sum_le_sum;intro i _
  exact sum_mul_sq_le_sq_mul_sq univ (fun j=>M i j) x

theorem contracted_probe (u x : Vec d) {M : Sq d} (h : Contractive M) :
    |u ⬝ᵥ (M *ᵥ x)| ≤ vsize u*vsize x :=
  (dot_bound u _).trans (mul_le_mul_of_nonneg_left (sqrt_le_sqrt (h x)) (sqrt_nonneg _))

theorem perturbed_probe (u x : Vec d) (M N : Sq d) :
    |u ⬝ᵥ (M *ᵥ x)-u ⬝ᵥ (N *ᵥ x)| ≤ (vsize u*vsize x)*fsize (M-N) := by
  rw [←dotProduct_sub,←sub_mulVec]
  have h:=sqrt_le_sqrt (frob_vec_energy (M-N) x)
  rw [sqrt_mul (frob_pos _)] at h
  exact ((dot_bound u _).trans (mul_le_mul_of_nonneg_left h (sqrt_nonneg _))).trans_eq (by unfold vsize fsize;ring)

/-- Difference of squared responses summed over the K visits to one label.
Both sequences of suffixes are contractions, with no independence requirement. -/
theorem one_row_perturbation (M N : Fin k→Sq d) (cm : ∀ i,Contractive (M i)) (cn : ∀ i,Contractive (N i))
    (u x : Vec d) :
    |(∑ j,u ⬝ᵥ (M j *ᵥ x))^2-(∑ j,u ⬝ᵥ (N j *ᵥ x))^2| ≤
      2*k*venergy u*venergy x*∑ j,fsize (M j-N j) := by
  let a:=fun j=>u ⬝ᵥ (M j *ᵥ x)
  let b:=fun j=>u ⬝ᵥ (N j *ᵥ x)
  let U:=vsize u*vsize x
  have A:|(∑ j,a j)| ≤ k*U:=by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    simpa using sum_le_sum (s:=univ) (fun j _=>contracted_probe u x (cm j))
  have B:|(∑ j,b j)| ≤ k*U:=by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    simpa using sum_le_sum (s:=univ) (fun j _=>contracted_probe u x (cn j))
  have diff:|(∑ j,a j)-(∑ j,b j)| ≤ U*∑ j,fsize (M j-N j):=by
    rw [←sum_sub_distrib,mul_sum]
    exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum (fun j _=>perturbed_probe u x _ _))
  have plus:|(∑ j,a j)+(∑ j,b j)| ≤ k*U+k*U := (abs_add_le _ _).trans (add_le_add A B)
  have EU : U^2=venergy u*venergy x:=by dsimp only [U,vsize];rw [mul_pow,sq_sqrt (vpos u),sq_sqrt (vpos x)]
  change |(∑ j,a j)^2-(∑ j,b j)^2| ≤ _
  rw [sq_sub_sq,abs_mul]
  have H:=mul_le_mul plus diff (abs_nonneg _) (by dsimp [U,vsize];positivity)
  refine H.trans_eq ?_
  linear_combination 2*(k:ℝ)*(∑ j,fsize (M j-N j))*EU

/-- Raw noise risk before the common factor sigma^2 eta^2 / 2. -/
def noiseGram {J : Type*} [Fintype J] (u : J→Vec d) (x : Fin n→Vec d) (S : Fin n→Fin k→Sq d) :=
  ∑ l,∑ i,(∑ j,u l ⬝ᵥ (S i j *ᵥ x i))^2

theorem noise_gram_bound {J : Type*} [Fintype J] (u : J→Vec d) (x : Fin n→Vec d) (M N : Fin n→Fin k→Sq d)
    (cm : ∀ i j,Contractive (M i j)) (cn : ∀ i j,Contractive (N i j)) (D : ℝ) (cap : ∀ i,venergy (x i) ≤ D^2) :
    |noiseGram u x M-noiseGram u x N| ≤ 2*k*(∑ l,venergy (u l))*D^2*∑ i,∑ j,fsize (M i j-N i j) := by
  unfold noiseGram;rw [←sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have one (l : J) : |(∑ i,(∑ j,u l ⬝ᵥ (M i j *ᵥ x i))^2)-(∑ i,(∑ j,u l ⬝ᵥ (N i j *ᵥ x i))^2)| ≤
      (2*k*venergy (u l)*D^2)*(∑ i,∑ j,fsize (M i j-N i j)) := by
    rw [←sum_sub_distrib,mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum (fun i _=>?_))
    refine (one_row_perturbation (M i) (N i) (cm i) (cn i) (u l) (x i)).trans ?_
    have P := vpos (u l)
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (cap i) (by positivity)) (sum_nonneg (fun _ _=>sqrt_nonneg _))
  refine (sum_le_sum (fun l _=>one l)).trans_eq ?_
  simp only [←sum_mul,←mul_sum,mul_assoc]
end
end Recurrent.MultiEpoch
