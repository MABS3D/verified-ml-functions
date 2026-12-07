import Papers.AnytimePretraining.Lean.AnytimeComparableVariance
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

def sourceRate (a b : ℝ) (n : ℕ) := (n:ℝ)^(1/b-1)*(log n)^(2*a)
def rateConstant (τ γ c d v E B L a b : ℝ) :=
  (E+7*v*headConstant γ c d+B*2^(b-1)/(b-1)+
     7*v*L^2*tailConstant τ γ d*2^(2*a-1)/(2*a-1))/2

/-- All four terms of the finite-sample upper bound are bounded at the optimal
exponent, with an explicit constant and one common logarithmic power. -/
theorem source_rate_bound {a b τ c d v E B L : ℝ} (ha : 1<a) (hab : a<b) (hb2 : b ≤ 2*a)
    (hc : 0<c) (hd : 0<d) (hv : 0 ≤ v) (he : 0 ≤ E) (hB : 0 ≤ B)
    {s n k : ℕ} (hn : 1<n) (lg : 1 ≤ log n) (low : c*(n:ℝ) ≤ s) (up : (s:ℝ) ≤ d*n)
    (kl : (n:ℝ)^(1/b)/(2*log n) ≤ k) (ku : (k:ℝ) ≤ (n:ℝ)^(1/b)/log n) :
    sourceBound τ (gammaOpt a b) v E B L a b s n k ≤
      rateConstant τ (gammaOpt a b) c d v E B L a b*sourceRate a b n := by
  let X:ℝ:=n
  let G:=log X
  let γ:=gammaOpt a b
  let kh:=headConstant γ c d
  let kt:=tailConstant τ γ d
  let r:=1/b-1
  let Y:=X^r
  let Z:=Y*G^(2*a)
  have np:0<X:=by dsimp [X];exact_mod_cast (show 0<n by omega)
  have x1:1 ≤ X:=by dsimp [X];exact_mod_cast (show 1 ≤ n by omega)
  have g1:1 ≤ G:=lg
  have gp:0<G:=by linarith
  have bp:0<b:=by linarith
  have yp:0 ≤ Y:=rpow_nonneg np.le _
  have zm:1 ≤ G^(2*a):=one_le_rpow g1 (by linarith)
  have yz:Y ≤ Z:=le_mul_of_one_le_right yp zm
  have kHp:0 ≤ kh:=by dsimp [kh,headConstant,logConstant];positivity
  have kTp:0 ≤ kt:=by dsimp [kt,tailConstant,logConstant];positivity
  have hb:=gamma_range a b ha hab hb2
  have V:=comparable_variance (τ:=τ) hc hd hb.2 hn lg low up
  have aeq : X^(1/b)/X=Y := by dsimp only [Y,r];rw [rpow_sub np,rpow_one]
  have en:E/X ≤ E*Z:=by
    have q:=div_le_div_of_nonneg_right (one_le_rpow x1 (one_div_pos.mpr bp).le) np.le
    rw [aeq] at q
    have h:=mul_le_mul_of_nonneg_left (q.trans yz) he
    simpa only [mul_one_div] using h
  have head : (k:ℝ)*(7*v)*headVariance γ s n ≤ (7*v*kh)*Z := by
    have Kp : 0 ≤ kh*G/X:=by positivity
    have head0:=mul_le_mul_of_nonneg_left V.1 (Nat.cast_nonneg k)
    have HH:=mul_le_mul_of_nonneg_right ku Kp
    have alg : (X^(1/b)/G)*(kh*G/X)=kh*Y := by rw [←aeq];field_simp
    change (k:ℝ)*(kh*G/X) ≤ _ at HH
    change _ ≤ (k:ℝ)*(kh*G/X) at head0
    rw [alg] at HH
    have h:=mul_le_mul_of_nonneg_left ((head0.trans HH).trans (mul_le_mul_of_nonneg_left yz kHp)) (by positivity : 0 ≤ 7*v)
    linarith only [h]
  have t1:=floor_tail (X:=X) (G:=G) (b:=b) np gp (ha.trans hab) kl
  have e1 : (1-b)/b=r:=by dsimp [r];field_simp
  rw [e1] at t1
  have GH:G^(b-1) ≤ G^(2*a):=rpow_le_rpow_of_exponent_le g1 (by linarith)
  have hK: (k:ℝ)^(1-b) ≤ 2^(b-1)*Z := by
    have h:=mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left GH (by positivity : 0 ≤ (2:ℝ)^(b-1))) yp
    dsimp only [Y,Z] at *;linarith only [t1,h]
  have src : B*((k:ℝ)^(1-b)/(b-1)) ≤ (B*2^(b-1)/(b-1))*Z := by
    have h:=mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hK (by linarith : 0 ≤ b-1)) hB
    apply h.trans_eq;ring
  have t2:=floor_tail (X:=X) (G:=G) (b:=b) np gp (by linarith : 1<2*a) kl
  have xx:X^(1-2*γ)*X^((1-2*a)/b)=Y:=by
    rw [←rpow_add np];dsimp only [Y,r,γ,gammaOpt];congr 1;field_simp;ring
  have gg:G*G^(2*a-1)=G^(2*a):=by
    calc _ = G^(1:ℝ)*G^(2*a-1) := by rw [rpow_one]
         _ = _ := by rw [←rpow_add gp];congr 1;ring
  have combo : tailVariance τ γ s n*(k:ℝ)^(1-2*a) ≤ (kt*2^(2*a-1))*Z := by
    have H:=mul_le_mul V.2 t2 (rpow_nonneg (Nat.cast_nonneg k) _) (by positivity : 0 ≤ kt*G*X^(1-2*γ))
    refine H.trans_eq ?_
    change kt*G*X^(1-2*γ)*(2^(2*a-1)*G^(2*a-1)*X^((1-2*a)/b))=_
    dsimp only [Z]
    rw [←xx,←gg];ring
  have tail : 7*v*tailVariance τ γ s n*L^2*((k:ℝ)^(1-2*a)/(2*a-1)) ≤
      (7*v*L^2*kt*2^(2*a-1)/(2*a-1))*Z := by
    have H:=mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right combo (by linarith : 0 ≤ 2*a-1)) (by positivity : 0 ≤ 7*v*L^2)
    calc _ = (7*v*L^2)*(tailVariance τ γ s n*(k:ℝ)^(1-2*a)/(2*a-1)) := by ring
         _ ≤ _ := H
         _ = _ := by ring
  change (E/X+(k:ℝ)*(7*v)*headVariance γ s n+B*((k:ℝ)^(1-b)/(b-1))+
    (7*v)*tailVariance τ γ s n*L^2*((k:ℝ)^(1-2*a)/(2*a-1)))/2 ≤
    ((E+7*v*kh+B*2^(b-1)/(b-1)+7*v*L^2*kt*2^(2*a-1)/(2*a-1))/2)*Z
  linarith only [en,head,src,tail]
end
end Recurrent.Anytime
