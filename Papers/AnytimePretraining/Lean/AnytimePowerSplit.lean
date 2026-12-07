import Papers.AnytimePretraining.Lean.AnytimeGeneralPrediction
import Papers.AnytimePretraining.Lean.AnytimeSourceCapacity
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

/-- Prefix length may be chosen below the true spectral cutoff. No exact power law,
strict spectral ordering, or equality at an integer cutoff is needed. -/
theorem prefix_head (l : ℕ→ℝ) {a A τ γ : ℝ} (ha : 0<a) (hτ : 0<τ)
    (lo : ∀ i,A*((i+1:ℕ):ℝ)^(-a) ≤ l i) {s n k : ℕ} (hn : 1<n)
    (H : (k:ℝ)^a*log n ≤ τ*A*(s:ℝ)^(1-γ)) (i : ℕ) (hi : i<k) :
    burnHead (l i) τ γ s n := by
  let j:ℝ:=(i+1:ℕ)
  have jp : 0<j:=by dsimp [j];positivity
  have lp:=log_pos (by exact_mod_cast hn : (1:ℝ)<n)
  have le : j ≤ k:=by dsimp only [j];exact_mod_cast (show i+1 ≤ k by omega)
  have t: j^a*log n ≤ τ*A*(s:ℝ)^(1-γ):=(mul_le_mul_of_nonneg_right (rpow_le_rpow jp.le le ha.le) lp.le).trans H
  have M:=lo i
  change A*j^(-a) ≤ l i at M
  rw [rpow_neg jp.le,←div_eq_mul_inv,div_le_iff₀ (rpow_pos_of_pos jp _)] at M
  have z:=mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left M hτ.le) (rpow_nonneg (Nat.cast_nonneg s) (1-γ))
  unfold burnHead
  exact (le_of_mul_le_mul_left (a:=j^a) (by nlinarith only [t,z]) (rpow_pos_of_pos jp _))

/-- Sum of the head and the two infinite tails, with all constants retained. -/
theorem split_sum (R e : ℕ→ℝ) {b p A D H : ℝ} (hb : 1<b) (hp : 1<p) (hA : 0 ≤ A) (hD : 0 ≤ D)
    (er : Summable e) (ep : ∀ j,0 ≤ e j) (rs : Summable R) {k n : ℕ} (hk : 0<k)
    (head : ∀ i,i<k → R i ≤ (e i/(n:ℝ)+H)/2)
    (tail : ∀ j,R (k+j) ≤ (A*((k+j+1:ℕ):ℝ)^(-b)+D*((k+j+1:ℕ):ℝ)^(-p))/2) :
    (∑' i,R i) ≤ ((∑' i,e i)/(n:ℝ)+(k:ℝ)*H+A*((k:ℝ)^(1-b)/(b-1))+D*((k:ℝ)^(1-p)/(p-1)))/2 := by
  have SR:=rs.sum_add_tsum_nat_add k
  have sumE: (∑ i∈range k,e i) ≤ ∑' i,e i := er.sum_le_tsum _ (fun j _=>ep j)
  have HE:=sum_le_sum (s:=range k) (fun i hi=>head i (mem_range.mp hi))
  simp only [←sum_div,sum_add_distrib,sum_const,card_range,nsmul_eq_mul] at HE
  have T1:=power_tail hb hk
  have T2:=power_tail hp hk
  have U1:=T1.1.mul_left A
  have U2:=T2.1.mul_left D
  have z : Summable (fun j=>R (k+j)) := by simpa only [Nat.add_comm k] using (summable_nat_add_iff k).mpr rs
  have TE:=z.tsum_le_tsum tail ((U1.add U2).div_const 2)
  rw [tsum_div_const,U1.tsum_add U2,tsum_mul_left,tsum_mul_left] at TE
  simp only [Nat.add_comm _ k] at SR
  have Q:=div_le_div_of_nonneg_right sumE (Nat.cast_nonneg n)
  have U:=mul_le_mul_of_nonneg_left T1.2 hA
  have V:=mul_le_mul_of_nonneg_left T2.2 hD
  linarith only [HE,TE,SR,Q,U,V]

def sourceBound (τ γ v E B L a b : ℝ) (s n k : ℕ) :=
  (E/(n:ℝ)+(k:ℝ)*(7*v)*headVariance γ s n+B*((k:ℝ)^(1-b)/(b-1))+
    (7*v)*tailVariance τ γ s n*L^2*((k:ℝ)^(1-2*a)/(2*a-1)))/2

theorem power_risk (l init : ℕ→ℝ) {τ γ v a b A L B : ℝ} (hτ : 0<τ) (hg : 0<γ) (hh : γ ≤ 1/2)
    (hv : 0 ≤ v) (hl : ∀ i,0 ≤ l i) (hi : ∀ i,0 ≤ init i) (hL : Summable l)
    (hI : Summable (fun i=>l i*init i)) (hcap : τ*(∑' i,l i) ≤ 1/2) (hinit : energyInf l init ≤ v)
    (ha : 1<a) (hb : 1<b) (hB : 0 ≤ B)
    (lo : ∀ i,A*((i+1:ℕ):ℝ)^(-a) ≤ l i) (up : ∀ i,l i ≤ L*((i+1:ℕ):ℝ)^(-a))
    (src : ∀ i,l i*init i ≤ B*((i+1:ℕ):ℝ)^(-b))
    {s n k : ℕ} (hs : 0<s) (hn : 1<n) (hk : 0<k) (cut : (k:ℝ)^a*log n ≤ τ*A*(s:ℝ)^(1-γ)) :
    let η:=powerRate τ γ
    let R:=fun i=>crossRisk (decay (l i) η) (fun t=>stepsInf l init η v t i) (l i) s n
    (∑' i,R i) ≤ sourceBound τ γ v (energyInf l init) B L a b s n k := by
  let η:=powerRate τ γ
  let R:=fun i=>crossRisk (decay (l i) η) (fun t=>stepsInf l init η v t i) (l i) s n
  let V:=tailVariance τ γ s n
  have Vp:0 ≤ V := by dsimp [V,tailVariance];exact mul_nonneg (mul_nonneg (sq_nonneg _) (powerConst_nonneg (by omega))) (rpow_nonneg (Nat.cast_nonneg _) _)
  have C:=coordinate_envelopes l init hτ hg hh hv hl hi hL hI hcap hinit hs (show 0<n by omega)
  have sr:Summable R := (unequal_countable l init hτ hg hh hv hl hi hL hI hcap hinit hs hn).1
  have big (i) (h:i<k) := (C i).2.1 (prefix_head l (by linarith : 0<a) hτ lo hn cut i h)
  have tail (j) : R (k+j) ≤ (B*((k+j+1:ℕ):ℝ)^(-b)+(7*v*V*L^2)*((k+j+1:ℕ):ℝ)^(-(2*a)))/2 := by
    let x:ℝ:=(k+j+1:ℕ)
    have xp:0<x:=by dsimp [x];positivity
    have q:=sq_le_sq' (show -(L*x^(-a)) ≤ l (k+j) by linarith [hl (k+j),up (k+j)]) (up (k+j))
    have pp: (L*x^(-a))^2=L^2*x^(-(2*a)):=by rw [mul_pow,←rpow_mul_natCast xp.le];congr 2;push_cast;ring
    change (l (k+j))^2 ≤ (L*x^(-a))^2 at q
    rw [pp] at q
    refine (C (k+j)).2.2.trans ?_
    change _ ≤ (B*x^(-b)+(7*v*V*L^2)*x^(-(2*a)))/2
    have mult : 0 ≤ 7*v*V:=by positivity
    dsimp only [V] at *
    nlinarith only [src (k+j),mul_le_mul_of_nonneg_left q mult]
  have result:=split_sum R (fun i=>l i*init i) hb (by linarith : 1<2*a) hB (by positivity : 0 ≤ 7*v*V*L^2)
      hI (fun i=>mul_nonneg (hl i) (hi i)) sr hk big tail
  dsimp only [sourceBound,energyInf,V] at *;convert result using 1;ring
end
end Recurrent.Anytime
