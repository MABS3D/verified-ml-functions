import Papers.AnytimePretraining.Lean.AnytimeCountableRisk
namespace Recurrent.Anytime
noncomputable section
open Real Filter
open scoped BigOperators
/-- Order statistic of a power-law covariance. Mode zero has eigenvalue L.
No floor or log is absorbed into an unquantified constant. -/
theorem exact_head {a L τ γ : ℝ} (ha : 0<a) (hL : 0<L) (hτ : 0<τ)
    {N : ℕ} (hn : 1<N) (i : ℕ) :
    headTest (L*((i+1:ℕ):ℝ)^(-a)) τ γ N ↔
      ((i+1:ℕ):ℝ) ≤ (τ*L*(N:ℝ)^(1-γ)/log N)^(1/a) := by
  let x : ℝ:=i+1
  let y:=τ*L*(N:ℝ)^(1-γ)/log N
  have lg:=log_pos (by exact_mod_cast hn : (1:ℝ)<N)
  have nx : 0<((i+1:ℕ):ℝ) := by positivity
  have ny : 0<y := by dsimp [y];positivity
  have rhs : ((i+1:ℕ):ℝ)^a ≤ y ↔ ((i+1:ℕ):ℝ) ≤ y^(1/a) := by
    conv_rhs => rw [←Real.rpow_le_rpow_iff nx.le (rpow_nonneg ny.le _) ha,←Real.rpow_mul ny.le]
    rw [one_div_mul_cancel ha.ne',rpow_one]
  rw [←rhs]
  unfold headTest y
  rw [rpow_neg nx.le,le_div_iff₀ lg]
  have z:=rpow_pos_of_pos nx a
  constructor <;> intro H <;> (field_simp [z.ne'] at *;nlinarith only [H])

/-- Upper bounds on both variance tails and the source tail without assuming pure
power laws, including infinitely many coordinates when the spectrum has ties. -/
theorem dominated_power_tail (g : ℕ→ℝ) {p A : ℝ} (hp : 1<p) (hA : 0 ≤ A)
    (hg : ∀ i,0 ≤ g i) (h : ∀ i,g i ≤ A*((i+1:ℕ):ℝ)^(-p)) {k : ℕ} (hk : 0<k) :
    Summable (fun j=>g (k+j)) ∧ (∑' j,g (k+j)) ≤ A*((k:ℝ)^(1-p)/(p-1)) := by
  obtain ⟨ss,hh⟩:=power_tail hp hk
  have upper:=ss.mul_left A
  have z:=Summable.of_nonneg_of_le (fun j=>hg (k+j)) (fun j=>h (k+j)) upper
  refine ⟨z,(z.tsum_le_tsum (fun j=>h (k+j)) upper).trans ?_⟩
  rw [ss.tsum_mul_left];exact mul_le_mul_of_nonneg_left hh hA

/-- After retaining k=N^u coordinates up to logarithmic factors, the limiting
exponent is min((b−1)u,1−u). Balancing the terms is uniquely optimal. -/
theorem unique_balance {b u : ℝ} (hb : 1<b) :
    min ((b-1)*u) (1-u) ≤ 1-1/b ∧
    (min ((b-1)*u) (1-u)=1-1/b ↔ u=1/b) := by
  have bp : 0<b := by linarith
  have eq : (b-1)*(1/b) = 1-1/b := by field_simp
  rcases lt_trichotomy u (1/b) with h|he|h
  · have hh:=mul_lt_mul_of_pos_left h (sub_pos.mpr hb)
    rw [eq] at hh
    have H := (min_le_left ((b-1)*u) (1-u)).trans_lt hh
    exact ⟨H.le,⟨fun q=>False.elim (H.ne q),fun q=>False.elim (h.ne q)⟩⟩
  · rw [he,eq,min_self];simp
  · have H : min ((b-1)*u) (1-u)<1-1/b := (min_le_right _ _).trans_lt (by linarith)
    exact ⟨H.le,⟨fun q=>False.elim (H.ne q),fun q=>False.elim (h.ne' q)⟩⟩

theorem optimal_schedule {a b γ : ℝ} (ha : 1<a) (hb : a<b) (hb2 : b ≤ 2*a) :
    0<gammaOpt a b ∧ gammaOpt a b ≤ 1/2 ∧
    (min ((b-1)*((1-γ)/a)) (1-(1-γ)/a)=1-1/b ↔ γ=gammaOpt a b) := by
  refine ⟨(gamma_range a b ha hb hb2).1,(gamma_range a b ha hb hb2).2,?_⟩
  rw [(unique_balance (u:=(1-γ)/a) (ha.trans hb)).2]
  unfold gammaOpt;constructor <;> intro h <;> (field_simp at *;nlinarith only [h])

end
end Recurrent.Anytime
