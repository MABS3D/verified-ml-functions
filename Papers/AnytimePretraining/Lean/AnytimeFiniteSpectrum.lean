import Papers.AnytimePretraining.Lean.AnytimeHilbertSpectrum
import Mathlib.Analysis.InnerProductSpace.PiL2
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
namespace Spectrum

def ofHilbert (P : Measure E) (b : HilbertBasis ℕ ℝ E) (H : E→L[ℝ] E) (vals : ℕ→ℝ)
    (rep : ∀ u v,cov P u v=proj u (H v)) (eig : ∀ i,H (b i)=vals i • b i) : Spectrum P where
  basis:=b
  H:=H
  lam:=vals
  represent:=rep
  eigen:=eig
  norm_or_null i:=Or.inl (b.orthonormal.norm_eq_one i)
  expansion:=b.hasSum_inner_mul_inner

def pad {V : Type*} [Zero V] {d : ℕ} (f : Fin d→V) (i : ℕ) := if h:i<d then f ⟨i,h⟩ else 0
theorem pad_sum {d : ℕ} (f : Fin d→ℝ) : HasSum (pad f) (∑ i,f i) := by
  have E:(∑ i∈range d,pad f i)=∑ j,f j:=by
    rw [←Fin.sum_univ_eq_sum_range];simp [pad]
  rw [←E]
  exact hasSum_sum_of_ne_finset_zero (fun i hi=>by simp [pad,show ¬i<d by simpa using hi])

/-- An actual finite orthonormal eigenbasis supplies the same hypotheses as the countable
one. Padding by zero adds neither sample noise nor an orthogonality assumption on zero vectors. -/
def ofFinite (P : Measure E) {d : ℕ} (b : OrthonormalBasis (Fin d) ℝ E) (H : E→L[ℝ] E) (vals : Fin d→ℝ)
    (rep : ∀ u v,cov P u v=proj u (H v)) (eig : ∀ i,H (b i)=vals i • b i) : Spectrum P where
  basis:=pad b
  H:=H
  lam:=pad vals
  represent:=rep
  eigen i:=by by_cases h : i<d <;> simp [pad,h,eig]
  norm_or_null i:=by by_cases h : i<d <;> simp [pad,h,b.orthonormal.norm_eq_one]
  expansion u v:=by
    have H0:=pad_sum (fun i=>proj u (b i)*proj (b i) v)
    rw [show (∑ i,proj u (b i)*proj (b i) v)=proj u v from b.sum_inner_mul_inner u v] at H0
    refine H0.congr_fun ?_
    intro i;by_cases h : i<d <;> simp [pad,h,proj]
end Spectrum
end
end Recurrent.Anytime.Gaussian
