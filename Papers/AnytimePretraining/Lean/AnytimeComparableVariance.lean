import Papers.AnytimePretraining.Lean.AnytimeIntegerCut
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

def logConstant (γ d : ℝ) := |1/(1-2*γ)|+2+|log (d+1)|
def headConstant (γ c d : ℝ) := 4*logConstant γ d/c+(d+1)*(2*(d+1)/c)^2
def tailConstant (τ γ d : ℝ) := τ^2*logConstant γ d*(d+1)^(1-2*γ)

/-- The variance constants can be chosen independently of n whenever c n ≤ s ≤ d n.
We retain one logarithm also below the critical exponent to give one common bound. -/
theorem comparable_variance {τ γ c d : ℝ} (hc : 0<c) (hd : 0<d) (hh : γ ≤ 1/2)
    {s n : ℕ} (hn : 1<n) (lg : 1 ≤ log n) (low : c*(n:ℝ) ≤ s) (up : (s:ℝ) ≤ d*n) :
    headVariance γ s n ≤ headConstant γ c d*log n/(n:ℝ) ∧
    tailVariance τ γ s n ≤ tailConstant τ γ d*log n*(n:ℝ)^(1-2*γ) := by
  let G:=log (n:ℝ)
  let H:ℝ:=(s+n:ℕ)
  let D:=d+1
  let C:=logConstant γ d
  have np:(0:ℝ)<n:=by exact_mod_cast (show 0<n by omega)
  have sp:(0:ℝ)<s:=(mul_pos hc np).trans_le low
  have hp:0<H:=by dsimp only [H];positivity
  have Dp:0<D:=by dsimp only [D];linarith
  have gp:0<G:=by dsimp only [G];linarith
  have Cp:0 ≤ C:=by dsimp [C,logConstant];positivity
  have Hup : H ≤ D*(n:ℝ):=by dsimp [H,D];push_cast;linarith
  have Cb (t : ℕ) (tp : (0:ℝ)<t) (th : (t:ℝ) ≤ H) : powerConst (2*γ) t ≤ C*G := by
    unfold powerConst;split_ifs with h
    · have le':1/(1-2*γ) ≤ C:=by dsimp only [C,logConstant];linarith [le_abs_self (1/(1-2*γ)),abs_nonneg (log (d+1))]
      exact le'.trans (le_mul_of_one_le_right Cp lg)
    · have LL:=log_le_log tp (th.trans Hup)
      rw [log_mul Dp.ne' np.ne'] at LL
      have K:0 ≤ 1+|log D|:=by positivity
      have q:=mul_le_mul_of_nonneg_left lg K
      have z:=mul_nonneg (abs_nonneg (1/(1-2*γ))) gp.le
      dsimp only [C,logConstant,G,D] at *
      nlinarith only [q,LL,z,le_abs_self (log (d+1))]
  have cs:=Cb s sp (by dsimp [H];push_cast;linarith)
  have ch:=Cb (s+n) hp le_rfl
  have fix : 2*H/(s:ℝ) ≤ 2*D/c:=by
    apply (div_le_div_iff₀ sp hc).mpr
    nlinarith only [mul_le_mul_of_nonneg_left Hup hc.le,mul_le_mul_of_nonneg_left low Dp.le]
  have neglo : -(2*D/c) ≤ 2*H/(s:ℝ) := (neg_nonpos.mpr (by positivity)).trans (by positivity)
  have sq := sq_le_sq' neglo fix
  have rem := mul_le_mul Hup sq (sq_nonneg _) (mul_nonneg Dp.le np.le)
  have A:4*powerConst (2*γ) s/(s:ℝ) ≤ (4*C/c)*G/(n:ℝ) := by
    apply (div_le_div_iff₀ sp np).mpr
    have V:=mul_le_mul_of_nonneg_left low (mul_nonneg (show 0 ≤ 4*C/c by positivity) gp.le)
    have E:(4*C/c)*G*(c*(n:ℝ))=4*C*G*n:=by field_simp
    rw [E] at V;nlinarith only [V,mul_le_mul_of_nonneg_right cs np.le]
  have R : H*(2*H/(s:ℝ))^2/(n:ℝ)^2 ≤ D*(2*D/c)^2*G/(n:ℝ) := by
    apply (div_le_div_iff₀ (sq_pos_of_pos np) np).mpr
    have V:=mul_le_mul_of_nonneg_left lg (show 0 ≤ D*(2*D/c)^2*(n:ℝ)^2 by positivity)
    nlinarith only [V,mul_le_mul_of_nonneg_right rem np.le]
  have power:=rpow_le_rpow hp.le Hup (by linarith : 0 ≤ 1-2*γ)
  rw [mul_rpow Dp.le np.le] at power
  constructor
  · have Z:=add_le_add A R
    apply Z.trans_eq;dsimp only [headConstant,C,G,D];ring
  · have V:=mul_le_mul ch power (rpow_nonneg hp.le _) (mul_nonneg Cp gp.le)
    have z:=mul_le_mul_of_nonneg_left V (sq_nonneg τ)
    unfold tailVariance;rw [mul_assoc];apply z.trans_eq;dsimp only [tailConstant,C,G,D];ring
end
end Recurrent.Anytime
