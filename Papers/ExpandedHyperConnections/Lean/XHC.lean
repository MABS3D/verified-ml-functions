import Papers.MHC.Lean.MHC
namespace Recurrent.XHC
noncomputable section
open scoped BigOperators
def projectOff {d} (v : List (Vec d)) (g : Vec d) : Vec d := fun j =>
  g j - (v.map (fun x => dot g x/dot x x*x j)).sum
def orthogonalize {d} (x : Vec d) (convs : List (Vec d)) : List (Vec d) :=
  convs.foldl (fun vs g => vs ++ [projectOff vs g]) [x]
def validActive {n k} (a : Fin k ↪ Fin n) (fixed : Finset (Fin n)) (scores : Vec n) : Prop :=
  (∀ i ∈ fixed, i ∈ Set.range a) ∧
  ∀ j, a j ∉ fixed → ∀ i, i ∉ Set.range a → scores i ≤ scores (a j)
def prob {n k} (a : Fin k ↪ Fin n) (fixed : Finset (Fin n)) (scores : Vec n) : Vec k :=
  fun i => if a i ∈ fixed then 1 else scores (a i)
def update {k r d} (res : Mat k k) (post : Mat k r) (p : Vec k) (active : Mat k d) (basis : Mat r d) :
    Mat k d := fun j c => (∑ i, res j i * active i c) + p j*(∑ i, post j i * basis i c)
def sparseWrite {n d} (changes : Fin n → Option (Vec d)) (x : Mat n d) : Mat n d :=
  fun i => (changes i).getD (x i)
theorem inactive_unchanged {n d} (u : Fin n → Option (Vec d)) (x : Mat n d) (i : Fin n)
    (hi : u i = none) : sparseWrite u x i = x i := by simp [sparseWrite,hi]
def readout {n d} (pre : Vec n) (x : Mat n d) : Vec d := fun j => ∑ i, pre i*x i j
/-- Eq. 19,28–32 under fixed pre-map and identity residual mixing in the first sublayer.
a includes p*post on active streams and zero elsewhere. -/
theorem flash_exact {n d} (pre a : Vec n) (x : Mat n d) (o : Vec d) (j : Fin d) :
    readout pre (fun i c => x i c+a i*o c) j =
    readout pre x j + (∑ i, pre i*a i)*o j := by
  simp only [readout,mul_add,Finset.sum_add_distrib,Finset.sum_mul]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring
def stats {d} (x : Vec d) := ((∑ i, x i)/d, dot x x/d)
def fusedRouter {d} (x w : Vec d) (ε : ℝ) :=
  let (μ,ν) := stats x
  (dot x w-μ*(∑ i, w i))/Real.sqrt (ν-μ^2+ε)
def parameters (N k K C : ℕ) (kernels : List ℕ) :=
  ((4*N^2+2*k^3+k^2+k^2*K+kernels.sum)*C, (4*N^2+2*N^3)*C)
def flops (p L : ℕ) := 6*p*L
def scaleLaw (A C α E : ℝ) := A*C^(-α)+E
end
end Recurrent.XHC
