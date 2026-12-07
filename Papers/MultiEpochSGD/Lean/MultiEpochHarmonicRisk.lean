import Papers.MultiEpochSGD.Lean.MultiEpochHarmonicFresh
import Papers.MultiEpochSGD.Lean.MultiEpochHarmonicMoments
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
namespace FreshDesign
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : FreshDesign Ω d)

def harmonic (μ c : ℝ) (t : ℕ) := 1/(μ*((t:ℝ)+c))
theorem harmonic_schedule {μ : ℝ} (mp : 0<μ) (dp : 0<p.D^2) (t : ℕ) :
    harmonic μ (p.D^2/μ) t=polynomialLR (1/p.D^2) (μ/p.D^2) 1 t ∧
    0<harmonic μ (p.D^2/μ) t ∧ harmonic μ (p.D^2/μ) t ≤ 1/p.D^2 :=by
  dsimp only [harmonic,polynomialLR];rw [rpow_one];constructor
  · have D:p.D≠0:=by intro z;rw [z] at dp;norm_num at dp
    field_simp [D,mp.ne'];ring
  · refine ⟨by positivity,one_div_le_one_div_of_le dp ?_⟩
    rw [mul_add,mul_div_cancel₀ _ mp.ne'];linarith only [mul_nonneg mp.le (Nat.cast_nonneg t : 0 ≤ (t:ℝ))]
def diagonalMoments (u : Vec d) (μ c : ℝ) (mp : 0<μ) (cp : 0<c) (lower : ∀ i,μ ≤ p.eig i) : HarmonicMoments d where
  m:=p.moment u (harmonic μ c)
  eig i:=p.eig i/μ
  offset:=c
  fourth:=2*p.D^4/μ^2
  v:=2/μ
  pos _ _:=integral_nonneg (fun _=>sq_nonneg _)
  hp:=cp
  fp:=by positivity
  vp:=by positivity
  lower i:=(one_le_div mp).mpr (lower i)
  step t i:=by
    apply (p.moment_step u (harmonic μ c) t i).trans_eq
    have H:0<(t:ℝ)+c:=add_pos_of_nonneg_of_pos (Nat.cast_nonneg _) cp
    dsimp only [harmonic];field_simp [H.ne',mp.ne']
def finalRisk (u : Vec d) (η : ℕ→ℝ) (t : ℕ) := ∫ o,testBias p.eig (p.run u η t o) ∂batchLaw p.P t
theorem finalRisk_sum (u : Vec d) (η : ℕ→ℝ) (t : ℕ) : p.finalRisk u η t=(1/2:ℝ)*∑ i,p.eig i*p.moment u η t i:=by
  unfold finalRisk testBias moment
  rw [integral_const_mul,integral_finsetSum _ (fun i _=>((p.run_obs u η t i).square.int _).const_mul _)]
  simp_rw [integral_const_mul]
theorem shuffled_finalRisk (u : Vec d) (η : ℕ→ℝ) (t : ℕ) (order : Shuffle t) :
    (∫ o,testBias p.eig (p.run u η t (o ∘ order)) ∂batchLaw p.P t)=p.finalRisk u η t:=
  batch_reindex p.P order (fun o=>testBias p.eig (p.run u η t o))

/-- A fixed admissible harmonic schedule on every problem with unit-bounded label noise.
The trace can be far smaller than d times the maximal eigenvalue. -/
theorem trace_bound (u : Vec d) (μ : ℝ) (mp : 0<μ) (dp : 0<p.D^2) (lower : ∀ i,μ ≤ p.eig i) :
    ∀ᶠ t : ℕ in atTop,(t:ℝ)*p.finalRisk u (harmonic μ (p.D^2/μ)) t ≤ 3*(∑ i,p.eig i)/μ :=by
  let c:=p.D^2/μ
  let y:=p.diagonalMoments u μ c mp (div_pos dp mp) lower
  have E (t) : ∑ i,p.eig i*p.moment u (harmonic μ c) t i=μ*(∑ i,y.eig i*y.m t i):=by
    rw [mul_sum];apply sum_congr rfl;intro i _
    change _=μ*((p.eig i/μ)*p.moment u (harmonic μ c) t i);field_simp
  have Tr:y.tr=(∑ i,p.eig i)/μ:=by change (∑ i,p.eig i/μ)=_;rw [sum_div]
  filter_upwards [y.risk_bound] with t H
  rw [p.finalRisk_sum];change _*(1/2*∑ i,p.eig i*p.moment u (harmonic μ c) t i) ≤ _
  rw [E];rw [Tr] at H
  change (t:ℝ)*((1/2)*∑ i,y.eig i*y.m t i) ≤ 3/2*(2/μ)*((∑ i,p.eig i)/μ) at H
  have V:=mul_le_mul_of_nonneg_left H mp.le
  calc _ = μ*(t*((1/2)*∑ i,y.eig i*y.m t i)) :=by ring
       _ ≤ _ :=V
       _ = _ :=by field_simp

theorem dimension_obstruction (m : ℕ) (mp : 0<m) (w : Vec (m+1))
    (p : FreshDesign Ω (m+1)) (v : ℝ) (vp : 0<v) (dp : 0<p.D^2)
    (eig : ∀ i,p.eig i=if i=0 then (m+1:ℝ)*v else v) :
    ∀ᶠ t : ℕ in atTop,(t:ℝ)*p.finalRisk w (harmonic v (p.D^2/v)) t ≤ 3*(2*m+1:ℝ) :=by
  have mr:0<(m:ℝ):=by exact_mod_cast mp
  have L (i) : v ≤ p.eig i:=by rw [eig];split_ifs <;> nlinarith only [mul_pos mr vp]
  have E:∑ i,p.eig i=(2*m+1:ℝ)*v:=by
    have X i : p.eig i=v+(if i=0 then (m:ℝ)*v else 0):=by rw [eig];split_ifs <;> ring
    simp_rw [X];rw [sum_add_distrib];simp;ring
  apply (p.trace_bound w v vp dp L).mono
  intro t H;rw [E] at H;apply H.trans_eq;field_simp
end FreshDesign
end
end Recurrent.MultiEpoch
