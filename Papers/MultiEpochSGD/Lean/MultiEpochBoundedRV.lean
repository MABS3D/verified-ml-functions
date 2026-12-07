import Papers.MultiEpochSGD.Lean.MultiEpochMatrixProduct
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Pi
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {d : ℕ}

/-- A bounded real observable. A pointwise bound on a chosen feature map
can also be achieved by restricting the underlying probability space to its support. -/
structure BVar (f : Ω→ℝ) : Prop where
  meas : Measurable f
  cap : ∃ c : ℝ,∀ o,|f o| ≤ c

namespace BVar
theorem constant (c : ℝ) : BVar (fun _ : Ω=>c) := ⟨measurable_const,⟨|c|,fun _=>le_rfl⟩⟩
theorem comp {f : Ω→ℝ} (hf : BVar f) {g : Γ→Ω} (hg : Measurable g) : BVar (fun o=>f (g o)) := by
  obtain ⟨c,h⟩:=hf.cap;exact ⟨hf.meas.comp hg,c,fun o=>h _⟩
theorem add {f g : Ω→ℝ} (hf : BVar f) (hg : BVar g) : BVar (fun o=>f o+g o) := by
  obtain ⟨c,h⟩:=hf.cap;obtain ⟨b,k⟩:=hg.cap
  exact ⟨hf.meas.add hg.meas,c+b,fun o=>(abs_add_le _ _).trans (add_le_add (h o) (k o))⟩
theorem sub {f g : Ω→ℝ} (hf : BVar f) (hg : BVar g) : BVar (fun o=>f o-g o) := by
  obtain ⟨c,h⟩:=hf.cap;obtain ⟨b,k⟩:=hg.cap
  exact ⟨hf.meas.sub hg.meas,c+b,fun o=>(abs_sub _ _).trans (add_le_add (h o) (k o))⟩
theorem mul {f g : Ω→ℝ} (hf : BVar f) (hg : BVar g) : BVar (fun o=>f o*g o) := by
  obtain ⟨c,h⟩:=hf.cap;obtain ⟨b,k⟩:=hg.cap
  refine ⟨hf.meas.mul hg.meas,c*b,fun o=>?_⟩
  rw [abs_mul];exact mul_le_mul (h o) (k o) (abs_nonneg _) ((abs_nonneg _).trans (h o))
theorem square {f : Ω→ℝ} (hf : BVar f) : BVar (fun o=>f o^2):=by simpa only [sq] using hf.mul hf
theorem sum {J : Type*} [Fintype J] {f : J→Ω→ℝ} (h : ∀ j,BVar (f j)) : BVar (fun o=>∑ j,f j o) := by
  choose c hc using fun j=>(h j).cap
  refine ⟨Finset.measurable_fun_sum _ (fun j _=>(h j).meas),∑ j,c j,fun o=>?_⟩
  exact (Finset.abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _=>hc j o)
theorem int {f : Ω→ℝ} (hf : BVar f) (P : Measure Ω) [IsFiniteMeasure P] : Integrable f P := by
  obtain ⟨c,h⟩:=hf.cap
  exact (memLp_one_iff_integrable.mp (MemLp.of_bound hf.meas.aestronglyMeasurable c (Eventually.of_forall h)))
end BVar

def BMat (A : Ω→Sq d) := ∀ i j,BVar (fun o=>A o i j)
namespace BMat
theorem constant (M : Sq d) : BMat (fun _ : Ω=>M) := fun _ _=>BVar.constant _
theorem comp {A : Ω→Sq d} (h : BMat A) {g : Γ→Ω} (m : Measurable g) : BMat (fun z=>A (g z)) := fun i j=>(h i j).comp m
theorem sub {A B : Ω→Sq d} (a : BMat A) (b : BMat B) : BMat (fun o=>A o-B o) := fun i j=>(a i j).sub (b i j)
theorem add {A B : Ω→Sq d} (a : BMat A) (b : BMat B) : BMat (fun o=>A o+B o) := fun i j=>(a i j).add (b i j)
theorem mul {A B : Ω→Sq d} (a : BMat A) (b : BMat B) : BMat (fun o=>A o*B o) := fun i j=>BVar.sum fun k=>(a i k).mul (b k j)
theorem energy {A : Ω→Sq d} (a : BMat A) : BVar (fun o=>frob2 (A o)) := BVar.sum fun j=>BVar.sum fun i=>(a i j).square
theorem epoch {A : Ω→Sq d} (h : BMat A) (n : ℕ) : BMat (epochProd A n) := by
  induction n with
  | zero=>exact constant _
  | succ n ih=>
    have m : Measurable (fun x : Fin (n+1)→Ω=>fun i : Fin n=>x i.succ) := measurable_pi_lambda _ (fun i=>measurable_pi_apply _)
    exact (ih.comp m).mul (h.comp (measurable_pi_apply 0))
end BMat

theorem bounded_feature {x : Ω→Vec d} {D : ℝ} (m : ∀ j,Measurable (fun w=>x w j))
    (cap : ∀ w,venergy (x w) ≤ D^2) (j : Fin d) : BVar (fun w=>x w j) := by
  refine ⟨m j,|D|,fun w=>?_⟩
  have H := (single_le_sum (s:=univ) (f:=fun i=>(x w i)^2) (fun i _=>sq_nonneg _) (mem_univ j)).trans (cap w)
  exact (sq_le_sq.mp H)
theorem bounded_outer {x : Ω→Vec d} (h : ∀ j,BVar (fun o=>x o j)) : BMat (fun w=>rowH (x w)) :=
  fun i j=>(h i).mul (h j)
theorem bounded_rowA {x : Ω→Vec d} (h : ∀ j,BVar (fun o=>x o j)) (η : ℝ) : BMat (fun w=>rowA η (x w)) :=
  fun i j=>(BVar.constant ((1:Sq d) i j)).sub ((BVar.constant η).mul (bounded_outer h i j))
end
end Recurrent.MultiEpoch
