import Papers.AnytimePretraining.Lean.AnytimeTheory
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal
import Mathlib.Topology.Algebra.InfiniteSum.Ring
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
/-! Countable-spectrum version of the Gaussian moment recurrence and Lemma 2.
Absolute summability of the spectrum and initial weighted energy are explicit.
No exchange of an infinite sum with an unverified limit is required. -/
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators
def energyInf (l m : ℕ → ℝ) := ∑' i,l i*m i
def stepsInf (l init : ℕ → ℝ) (η : ℕ → ℝ) (s : ℝ) : ℕ → ℕ → ℝ
 | 0 => init
 | n+1 => fun i=>diagD (η n*l i)*stepsInf l init η s n i+
    (η n)^2*l i*(energyInf l (stepsInf l init η s n)+s)
theorem uniform_moment_infinite (l init η : ℕ → ℝ) (cap s : ℝ)
 (hl : ∀ i,0≤l i) (hi : ∀ i,0 ≤ init i) (hs : 0≤s) (hc : 0≤cap)
 (hL : Summable l) (hI : Summable (fun i=>l i*init i))
 (hcap : cap*(∑' i,l i)≤1/2) (hη : ∀ n,0≤η n ∧ η n≤cap) (n : ℕ) :
 Summable (fun i=>l i*stepsInf l init η s n i) ∧
 energyInf l (stepsInf l init η s n) ≤ 2*energyInf l init+s := by
 let B:=2*energyInf l init+s
 let C:=fun i=>init i+cap*(B+s)
 have hinit : 0≤energyInf l init := tsum_nonneg fun i=>mul_nonneg (hl i) (hi i)
 have hB : 0≤B+s := by dsimp [B];linarith
 have hC i : 0≤C i := add_nonneg (hi i) (mul_nonneg hc hB)
 have sc : Summable (fun i=>l i*C i) := by
  simpa [C,mul_add] using hI.add (hL.mul_right (cap*(B+s)))
 have eb : energyInf l C ≤ B := by
  have he : energyInf l C=energyInf l init+(cap*(∑' i,l i))*(B+s) := by
   calc
    energyInf l C = ∑' i,(l i*init i + l i*(cap*(B+s))) := tsum_congr fun i=>mul_add _ _ _
    _ = _ := by rw [hI.tsum_add (hL.mul_right (cap*(B+s))),hL.tsum_mul_right];unfold energyInf;ring
  rw [he];dsimp [B];nlinarith [mul_nonneg (sub_nonneg.mpr hcap) hB]
 have li i : l i≤∑' j,l j := by
  simpa using hL.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
 have get {v : ℕ→ℝ} (hb : ∀ i,0≤v i ∧ v i≤C i) :
   Summable (fun i=>l i*v i) ∧ energyInf l v≤B := by
  have cmp i:=mul_le_mul_of_nonneg_left (hb i).2 (hl i)
  have ss:=Summable.of_nonneg_of_le (fun i=>mul_nonneg (hl i) (hb i).1) cmp sc
  exact ⟨ss,(ss.tsum_le_tsum cmp sc).trans eb⟩
 apply get
 induction n with
 | zero =>
   intro i
   exact ⟨hi i,le_add_of_nonneg_right (mul_nonneg hc hB)⟩
 | succ n ih =>
   have hprev:=(get ih).2
   have hpos : 0≤energyInf l (stepsInf l init η s n) := tsum_nonneg fun i=>mul_nonneg (hl i) (ih i).1
   intro i
   have hu : 0≤η n*l i:=mul_nonneg (hη n).1 (hl i)
   have hmax := (mul_le_mul (hη n).2 (li i) (hl i) hc).trans hcap
   obtain ⟨hd,hdu⟩:=diagD_bounds _ hu hmax
   have hηc : η n*(B+s)≤C i := by
    change η n*(B+s) ≤ init i+cap*(B+s)
    linarith [mul_le_mul_of_nonneg_right (hη n).2 hB,hi i]
   have hh:=mul_le_mul_of_nonneg_left (show energyInf l (stepsInf l init η s n)+s≤B+s by linarith) (mul_nonneg (sq_nonneg (η n)) (hl i))
   simp only [stepsInf]
   constructor
   · exact add_nonneg (mul_nonneg hd (ih i).1) (mul_nonneg (mul_nonneg (sq_nonneg _) (hl i)) (add_nonneg hpos hs))
   · nlinarith [mul_le_mul_of_nonneg_left (ih i).2 hd,mul_le_mul_of_nonneg_right hdu (hC i),
                 mul_le_mul_of_nonneg_left hηc hu]

theorem stepsInf_nonneg (l init η : ℕ → ℝ) (s : ℝ) (hl : ∀ i,0≤l i)
 (hi : ∀ i,0 ≤ init i) (hs : 0≤s) (t i : ℕ) : 0≤stepsInf l init η s t i := by
 induction t generalizing i with
 | zero => exact hi i
 | succ t ih =>
   have hm : 0≤energyInf l (stepsInf l init η s t) := tsum_nonneg fun j=>mul_nonneg (hl j) (ih j)
   have hd : 0≤diagD (η t*l i) := by unfold diagD;nlinarith [sq_nonneg (η t*l i-1/2)]
   exact add_nonneg (mul_nonneg hd (ih i)) (mul_nonneg (mul_nonneg (sq_nonneg _) (hl i)) (add_nonneg hm hs))

/-- The factor 7 preceding equation (6) with initial energy at most the noise variance. -/
theorem one_step_upper (l init η : ℕ → ℝ) (cap s : ℝ)
 (hl : ∀ i,0≤l i) (hi : ∀ i,0 ≤ init i) (hs : 0≤s) (hc : 0≤cap)
 (hL : Summable l) (hI : Summable (fun i=>l i*init i))
 (hcap : cap*(∑' i,l i)≤1/2) (hη : ∀ n,0≤η n ∧ η n≤cap)
 (initial : energyInf l init≤s) (t i : ℕ) :
 stepsInf l init η s (t+1) i ≤ (1-η t*l i)^2*stepsInf l init η s t i + 7*s*(η t)^2*l i := by
 obtain ⟨ss,eb⟩:=uniform_moment_infinite l init η cap s hl hi hs hc hL hI hcap hη t
 have hn := stepsInf_nonneg l init η s hl hi hs t
 have leone : l i*stepsInf l init η s t i ≤ energyInf l (stepsInf l init η s t) := by
  simpa [energyInf] using ss.sum_le_tsum ({i}:Finset ℕ) (fun j _=>mul_nonneg (hl j) (hn j))
 have htot : l i*stepsInf l init η s t i + energyInf l (stepsInf l init η s t)+s ≤ 7*s := by linarith
 have he:=mul_le_mul_of_nonneg_left htot (mul_nonneg (sq_nonneg (η t)) (hl i))
 simp only [stepsInf,diagD]
 nlinarith only [he]

/-- Bias and innovation terms of (6,7), with the exponential transfer replacing the polynomial. -/
def exponentialTerms (l m s : ℝ) (η : ℕ → ℝ) : ℕ → ℝ × ℝ
 | 0 => (m,0)
 | n+1 =>
  let p:=exponentialTerms l m s η n
  let d:=Real.exp (-2*η n*l)
  (d*p.1,d*p.2 + s*(η n)^2*l)

theorem exponential_majorant (l init η : ℕ → ℝ) (cap s : ℝ)
 (hl : ∀ i,0≤l i) (hi : ∀ i,0 ≤ init i) (hs : 0≤s) (hc : 0≤cap)
 (hL : Summable l) (hI : Summable (fun i=>l i*init i))
 (hcap : cap*(∑' i,l i)≤1/2) (hη : ∀ n,0≤η n ∧ η n≤cap)
 (initial : energyInf l init≤s) (t i : ℕ) :
 let p:=exponentialTerms (l i) (init i) (7*s) η t
 stepsInf l init η s t i≤p.1+p.2 := by
 induction t with
 | zero => simp [stepsInf,exponentialTerms]
 | succ t ih =>
  have li : l i≤∑' j,l j := by simpa using hL.sum_le_tsum ({i}:Finset ℕ) (fun j _=>hl j)
  have hc' := (mul_le_mul (hη t).2 li (hl i) hc).trans hcap
  have he : 1-η t*l i ≤ Real.exp (-(η t*l i)) := by linarith [Real.add_one_le_exp (-(η t*l i))]
  have hh : (1-η t*l i)^2 ≤ Real.exp (-2*η t*l i) := by
   rw [show -2*η t*l i= -(η t*l i) + -(η t*l i) by ring,Real.exp_add, pow_two]
   exact mul_le_mul he he (by linarith) (Real.exp_pos _).le
  have hn := stepsInf_nonneg l init η s hl hi hs t i
  have hs' := one_step_upper l init η cap s hl hi hs hc hL hI hcap hη initial t i
  have hb:=mul_le_mul_of_nonneg_left ih (Real.exp_pos (-2*η t*l i)).le
  simp only [exponentialTerms]
  nlinarith only [hs',mul_le_mul_of_nonneg_right hh hn,hb]

/-- Appendix A, Lemma 1, with explicit constants for the full half-interval of exponents. -/
theorem power_increment (a i j : ℝ) (ha : 0<a) (hh : a≤1/2) (hj : 0<j) (hji : j ≤ i) :
 (1/2)*i^(-a)*(i-j) ≤ i^(1-a)-j^(1-a) ∧ i^(1-a)-j^(1-a)≤j^(-a)*(i-j) := by
 rcases hji.eq_or_lt with he|hlt
 · subst i;simp
 have hder (x : ℝ) (hx : 0<x) : HasDerivAt (fun z : ℝ=>z^(1-a)) ((1-a)*x^(-a)) x := by
  simpa only [sub_sub_cancel_left] using (Real.hasDerivAt_rpow_const (p:=1-a) (Or.inl hx.ne'))
 obtain ⟨c,hc,he⟩:=exists_hasDerivAt_eq_slope (fun x : ℝ=>x^(1-a)) (fun x=>(1-a)*x^(-a)) hlt
  (fun x hx=>(hder x (hj.trans_le hx.1)).continuousAt.continuousWithinAt)
  (fun x hx=>hder x (hj.trans hx.1))
 have hs := (eq_div_iff (sub_ne_zero.mpr hlt.ne')).mp he
 have hci:=Real.rpow_le_rpow_of_nonpos (hj.trans hc.1) hc.2.le (neg_nonpos.mpr ha.le)
 have hjc:=Real.rpow_le_rpow_of_nonpos hj hc.1.le (neg_nonpos.mpr ha.le)
 have hn : 0 ≤ i^(-a) := Real.rpow_nonneg (hj.trans hlt).le _
 have hc0 : 0≤c^(-a) := Real.rpow_nonneg (hj.trans hc.1).le _
 have low : (1/2)*i^(-a)≤(1-a)*c^(-a) := mul_le_mul (by linarith) hci hn (by linarith)
 have high : (1-a)*c^(-a)≤j^(-a) := by nlinarith [mul_nonneg ha.le hc0]
 constructor
 · exact (mul_le_mul_of_nonneg_right low (sub_nonneg.mpr hji)).trans_eq hs
 · exact hs.symm.trans_le (mul_le_mul_of_nonneg_right high (sub_nonneg.mpr hji))

end
end Recurrent.Anytime
