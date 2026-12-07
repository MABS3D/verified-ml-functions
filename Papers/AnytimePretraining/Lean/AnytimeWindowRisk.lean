import Papers.AnytimePretraining.Lean.AnytimeAverage
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators
open Finset Real
def decay (l : ℝ) (η : ℕ→ℝ) (t : ℕ) := 1-l*η t
def massMean (a : ℕ→ℝ) (s N b : ℕ) := windowMass a s N b/(N:ℝ)
def noiseVar (l : ℝ) (η : ℕ→ℝ) (s N : ℕ) :=
  ∑ p∈range (s+N), (l*η p*massMean (decay l η) s N (p+1))^2
def crossRisk (a m : ℕ→ℝ) (l : ℝ) (s N : ℕ) :=
  l/(2*(N:ℝ)^2) * ∑ i∈Ico s (s+N),∑ j∈Ico s (s+N), cross a m i j

theorem mean_bounds (a : ℕ→ℝ) (ha : ∀ t,0 ≤ a t ∧ a t ≤ 1) (s N b : ℕ) (hN : 0<N) :
    0 ≤ massMean a s N b ∧ massMean a s N b ≤ 1 := by
  obtain ⟨hl,hh⟩:=mass_bounds a ha s N b
  exact ⟨div_nonneg hl (Nat.cast_nonneg _),(div_le_one (by exact_mod_cast hN)).mpr hh⟩

/-- Finite-horizon risk of the tail average, including every off-diagonal covariance.
m may be the diagonal of the full Gaussian recurrence; the moment inequality is precisely (6). -/
theorem averaged_decomposition (l v : ℝ) (η m : ℕ→ℝ) (s N : ℕ) (hN : 0<N) (hl : 0 ≤ l)
    (ha : ∀ t,0 ≤ decay l η t ∧ decay l η t ≤ 1)
    (hh : ∀ t<s+N,m (t+1) ≤ (decay l η t)^2*m t+v*(η t)^2*l) :
    crossRisk (decay l η) m l s N ≤
     (l*m 0*(massMean (decay l η) s N 0)^2+v*noiseVar l η s N)/2 := by
  let a:=decay l η
  let noise : ℕ→ℝ := fun b=>match b with | 0=>m 0 | t+1=>v*(η t)^2*l
  have B := Finset.sum_le_sum (s:=Ico s (s+N)) (fun i hi=>Finset.sum_le_sum (s:=Ico s (s+N)) (fun j hj=>
    cross_bound a m noise ha (s+N) le_rfl hh (mem_Ico.mp hi).2.le (mem_Ico.mp hj).2.le))
  rw [window_gram,Finset.sum_range_succ'] at B
  have h := mul_le_mul_of_nonneg_left B (show 0 ≤ l/(2*(N:ℝ)^2) by positivity)
  have he (p) : l/(2*(N:ℝ)^2)*(v*(η p)^2*l*(windowMass a s N (p+1))^2)
      =v/2*(l*η p*massMean a s N (p+1))^2 := by unfold massMean;ring
  unfold crossRisk
  refine h.trans_eq ?_
  simp only [noise]
  rw [mul_add,mul_sum]
  simp_rw [he]
  rw [←mul_sum]
  unfold noiseVar massMean;ring

theorem impulse_block (a : ℕ→ℝ) (ha : ∀ t,0 ≤ a t ∧ a t ≤ 1) {b k s j : ℕ} (hbk : b ≤ k)
    (hks : k ≤ s) (hsj : s ≤ j) (u : ℝ) (hh : ∀ t∈Ico k s,a t ≤ exp (-u)) :
    impulse a b j ≤ exp (-u*((s-k:ℕ):ℝ)) := by
  have hmid : impulse a k s ≤ exp (-u*((s-k:ℕ):ℝ)) := by
    calc impulse a k s = ∏ t∈Ico k s,a t := if_pos hks
         _ ≤ ∏ _t∈Ico k s,exp (-u) := prod_le_prod (fun k _=>(ha k).1) hh
         _ = _ := by simp [←Real.exp_nat_mul,mul_comm]
  rw [←impulse_chain a (hbk.trans hks) hsj,←impulse_chain a hbk hks]
  have z:=mul_le_mul_of_nonneg_right (impulse_bounds a ha b k).2 (impulse_bounds a ha k s).1
  have zz:=mul_le_mul_of_nonneg_left (impulse_bounds a ha s j).2 (mul_nonneg (impulse_bounds a ha b k).1 (impulse_bounds a ha k s).1)
  linarith

theorem mean_block (l : ℝ) (η : ℕ→ℝ) (ha : ∀ t,0 ≤ decay l η t ∧ decay l η t ≤ 1)
    {b k s N : ℕ} (hbk : b ≤ k) (hks : k ≤ s) (hN : 0<N)
    {u : ℝ} (hh : ∀ t∈Ico k s,u ≤ l*η t) :
    massMean (decay l η) s N b ≤ exp (-u*((s-k:ℕ):ℝ)) := by
  apply (div_le_iff₀ (by exact_mod_cast hN : 0<(N:ℝ))).mpr
  have hb (t) (ht : t∈Ico k s) : decay l η t ≤ exp (-u) := by
    unfold decay
    linarith [Real.add_one_le_exp (-u),hh t ht]
  simpa [windowMass,mul_comm] using sum_le_sum (s:=Ico s (s+N)) (fun j hj=>
    impulse_block (decay l η) ha hbk hks (mem_Ico.mp hj).1 u hb)

/-- Strong bound for the tail coordinates. Discarding all contraction suffices. -/
theorem variance_small (l : ℝ) (η : ℕ→ℝ) (ha : ∀ t,0 ≤ decay l η t ∧ decay l η t ≤ 1)
    (s N : ℕ) (hN : 0<N) : noiseVar l η s N ≤ l^2*∑ p∈range (s+N),(η p)^2 := by
  unfold noiseVar;rw [mul_sum]
  apply sum_le_sum;intro p _
  obtain ⟨h0,h1⟩:=mean_bounds _ ha s N (p+1) hN
  rw [mul_pow,mul_pow]
  simpa only [mul_one] using mul_le_mul_of_nonneg_left (sq_le_one_iff₀ h0 |>.mpr h1)
    (mul_nonneg (sq_nonneg l) (sq_nonneg (η p)))

/-- The window-specific head bound. Before k the updates decay across k…s.
After k their responses telescope. There is no division by a spectral gap. -/
theorem variance_large (l : ℝ) (η : ℕ→ℝ) (ha : ∀ t,0 ≤ decay l η t ∧ decay l η t ≤ 1)
    (hl : 0 ≤ l) (hη : ∀ t,0 ≤ η t) {s N k : ℕ} (hk : k<s) (hN : 0<N)
    {α μ D : ℝ} (hα : 0<α) (hD : 0 ≤ D)
    (early : ∀ t∈Ico k s, α ≤ η t) (inside : ∀ t∈Ico s (s+N),μ ≤ η t)
    (late : ∀ t∈Ico k (s+N),η t ≤ D*μ) :
    noiseVar l η s N ≤ (∑ p∈range k,(η p)^2)/(α*((s-k:ℕ):ℝ))^2
                      +((s+N-k:ℕ):ℝ)*D^2/(N:ℝ)^2 := by
  let a:=decay l η
  let L:=α*((s-k:ℕ):ℝ)
  have hL : 0<L := mul_pos hα (by exact_mod_cast Nat.sub_pos_of_lt hk)
  have hNR : 0<(N:ℝ) := by exact_mod_cast hN
  have early_le (p) (hp : p∈range k) :
      (l*η p*massMean a s N (p+1))^2 ≤ (η p)^2/L^2 := by
    have B := mean_block l η ha (show p+1 ≤ k by simpa using hp) hk.le hN
      (fun t ht=>mul_le_mul_of_nonneg_left (early t ht) hl)
    have E : (l*L)*exp (-(l*L)) ≤ 1 := by
      have hh := mul_le_mul_of_nonneg_right (show l*L ≤ exp (l*L) by linarith [Real.add_one_le_exp (l*L)]) (exp_pos (-(l*L))).le
      simpa only [←exp_add,add_neg_cancel,exp_zero] using hh
    have z : l*η p*massMean a s N (p+1) ≤ η p/L := by
      apply (le_div_iff₀ hL).mpr
      have H : -(l*α)*((s-k:ℕ):ℝ)= -(l*L) := by dsimp [L];ring
      rw [H] at B
      have C:=mul_le_mul_of_nonneg_left B (mul_nonneg (mul_nonneg hl (hη p)) hL.le)
      nlinarith only [C,mul_le_mul_of_nonneg_right E (hη p)]
    rw [←div_pow]
    exact sq_le_sq' (by linarith [div_nonneg (hη p) hL.le,mul_nonneg (mul_nonneg hl (hη p)) (mean_bounds a ha s N (p+1) hN).1]) z
  have late_le (p) (hp : p∈Ico k (s+N)) :
      (l*η p*massMean a s N (p+1))^2 ≤ (D/(N:ℝ))^2 := by
    have G:=mass_geometric a ha s N (p+1) (l*μ) (fun t ht=>by
      change l*μ ≤ 1-(1-l*η t);linarith [mul_le_mul_of_nonneg_left (inside t ht) hl])
    have M:=(mass_bounds a ha s N (p+1)).1
    have P := mul_le_mul_of_nonneg_right (late p hp) (mul_nonneg hl M)
    have z : l*η p*massMean a s N (p+1) ≤ D/(N:ℝ) := by
      unfold massMean;rw [←mul_div_assoc];apply div_le_div_of_nonneg_right _ hNR.le
      nlinarith only [P,mul_le_mul_of_nonneg_left G hD]
    exact sq_le_sq' (by linarith [div_nonneg hD hNR.le,mul_nonneg (mul_nonneg hl (hη p)) (mean_bounds a ha s N (p+1) hN).1]) z
  change (∑ p∈range (s+N),(l*η p*massMean a s N (p+1))^2) ≤ _
  rw [←sum_range_add_sum_Ico (f:=fun p=>(l*η p*massMean a s N (p+1))^2) (show k ≤ s+N by omega)]
  have he:=sum_le_sum early_le
  have ht:=sum_le_sum late_le
  rw [←sum_div] at he
  simp only [sum_const,Nat.card_Ico,nsmul_eq_mul,div_pow] at ht
  dsimp only [L] at he
  simpa only [mul_div_assoc] using add_le_add he ht

end
end Recurrent.Anytime
