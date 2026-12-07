import Papers.MultiEpochSGD.Lean.MultiEpochPerturbation
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators
variable {Ω J : Type*} [MeasurableSpace Ω] [Fintype J] {d n k : ℕ}

theorem BVar.sqrt_obs {f : Ω→ℝ} (h : BVar f) : BVar (fun z=>sqrt (f z)) := by
  obtain ⟨c,hc⟩:=h.cap
  exact ⟨continuous_sqrt.measurable.comp h.meas,sqrt c,fun z=>by
    rw [abs_of_nonneg (sqrt_nonneg _)];exact sqrt_le_sqrt ((le_abs_self _).trans (hc z))⟩

theorem int_fsize_le {A : Ω→Sq d} (P : Measure Ω) [IsProbabilityMeasure P] (h : BMat A) (b : ℝ)
    (cap : (∫ z,frob2 (A z) ∂P) ≤ b) : (∫ z,fsize (A z) ∂P) ≤ sqrt b := by
  have H:=int_jensen P h.energy.sqrt_obs
  simp only [sq_sqrt (frob_pos _)] at H
  exact le_sqrt_of_sq_le (H.trans cap)

theorem noiseGram_rv (u : J→Vec d) {x : Ω→Fin n→Vec d} {A : Ω→Fin n→Fin k→Sq d}
    (hx : ∀ i j,BVar (fun w=>x w i j)) (ha : ∀ i j,BMat (fun w=>A w i j)) :
    BVar (fun w=>noiseGram u (x w) (A w)) := by
  apply BVar.sum;intro l;apply BVar.sum;intro i;apply BVar.square;apply BVar.sum;intro j
  apply BVar.sum;intro c;apply (BVar.constant (u l c)).mul
  exact BVar.sum (fun s=>(ha i j c s).mul (hx i s))

/-- The expected noise-risk replacement error before multiplying by sigma² eta² / 2.
No factorization of products across epochs or between the row and its suffix is assumed. -/
theorem expected_noise_diff (P : Measure Ω) [IsProbabilityMeasure P] (u : J→Vec d)
    (x : Ω→Fin n→Vec d) (M N : Ω→Fin n→Fin k→Sq d) (hx : ∀ i j,BVar (fun w=>x w i j))
    (hm : ∀ i j,BMat (fun w=>M w i j)) (hn : ∀ i j,BMat (fun w=>N w i j))
    (cm : ∀ w i j,Contractive (M w i j)) (cn : ∀ w i j,Contractive (N w i j)) (D : ℝ)
    (cap : ∀ w i,venergy (x w i) ≤ D^2) (b : Fin n→Fin k→ℝ)
    (err : ∀ i j,(∫ w,frob2 (M w i j-N w i j) ∂P) ≤ b i j) :
    |(∫ w,noiseGram u (x w) (M w) ∂P)-(∫ w,noiseGram u (x w) (N w) ∂P)| ≤
      2*k*(∑ l,venergy (u l))*D^2*∑ i,∑ j,sqrt (b i j) := by
  let c:=2*k*(∑ l,venergy (u l))*D^2
  have cpos:0 ≤ c:=by dsimp only [c];exact mul_nonneg (mul_nonneg (by positivity) (sum_nonneg fun l _=>vpos _)) (sq_nonneg _)
  let f:=fun w=>noiseGram u (x w) (M w)
  let g:=fun w=>noiseGram u (x w) (N w)
  have fvar:BVar f:=noiseGram_rv u hx hm
  have gvar:BVar g:=noiseGram_rv u hx hn
  have en (i j) : BVar (fun w=>fsize (M w i j-N w i j)):=((hm i j).sub (hn i j)).energy.sqrt_obs
  have tot:BVar (fun w=>∑ i,∑ j,fsize (M w i j-N w i j)):=BVar.sum fun i=>BVar.sum fun j=>en i j
  change |(∫ w,f w ∂P)-(∫ w,g w ∂P)| ≤ c*_
  rw [←integral_sub (fvar.int P) (gvar.int P)]
  have step : |∫ w,f w-g w ∂P| ≤ ∫ w,|f w-g w| ∂P :=
    by simpa only [Real.norm_eq_abs] using norm_integral_le_integral_norm (μ:=P) (fun w=>f w-g w)
  have B:=integral_mono ((fvar.sub gvar).int P).abs (((BVar.constant c).mul tot).int P)
    (fun w=>noise_gram_bound u (x w) (M w) (N w) (cm w) (cn w) D (cap w))
  refine step.trans (B.trans ?_)
  rw [integral_const_mul,integral_finsetSum _ (fun i _=>(BVar.sum (fun j=>en i j)).int P)]
  apply mul_le_mul_of_nonneg_left _ cpos
  apply sum_le_sum;intro i _;rw [integral_finsetSum _ (fun j _=>(en i j).int P)]
  exact sum_le_sum (fun j _=>int_fsize_le P ((hm i j).sub (hn i j)) _ (err i j))
end
end Recurrent.MultiEpoch
