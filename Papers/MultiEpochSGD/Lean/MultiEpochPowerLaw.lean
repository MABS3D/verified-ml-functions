import Papers.MultiEpochSGD.Lean.MultiEpochSpectral
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset
open scoped BigOperators
def pLaw (c q : ℝ) (i : ℕ) := c/((i+1:ℕ):ℝ)^q
def lawRisk (c q b η : ℝ) (k n d : ℕ) := ∑ i∈range d, (pLaw c (q+b) i)/2*
  survives (pLaw c q i) (pLaw η b i) (2*k) n

theorem kernel_lower {a s X B : ℝ} (ha : 0 ≤ a) (hs : 0 ≤ s) (hX : 0 ≤ X) {m d : ℕ} (hm : 0<m)
    (hd : m+m ≤ d) (scale : X ≤ B*(m:ℝ)^a) :
    2^(-s)*exp (-B)*(m:ℝ)^(1-s) ≤ ∑ i∈range d,((i+1:ℕ):ℝ)^(-s)*exp (-X/((i+1:ℕ):ℝ)^a) := by
  have mp : 0<(m:ℝ) := by exact_mod_cast hm
  let f:=fun i : ℕ=>((i+1:ℕ):ℝ)^(-s)*exp (-X/((i+1:ℕ):ℝ)^a)
  have term (i : ℕ) (hi : i∈Ico m (m+m)) : (2*(m:ℝ))^(-s)*exp (-B) ≤ f i := by
    obtain ⟨hl,hu⟩:=mem_Ico.mp hi
    have xp : (0:ℝ)<(i+1:ℕ) := by positivity
    have H:=rpow_le_rpow_of_nonpos xp (show ((i+1:ℕ):ℝ) ≤ 2*(m:ℝ) by exact_mod_cast (by omega : i+1 ≤ 2*m)) (neg_nonpos.mpr hs)
    have D:=rpow_le_rpow mp.le (show (m:ℝ) ≤ ((i+1:ℕ):ℝ) by exact_mod_cast (by omega : m ≤ i+1)) ha
    have hb : 0 ≤ B := by by_contra hb;nlinarith [mul_neg_of_neg_of_pos (lt_of_not_ge hb) (rpow_pos_of_pos mp a)]
    have E:=exp_le_exp.mpr (show -B ≤ -X/((i+1:ℕ):ℝ)^a by rw [le_div_iff₀ (rpow_pos_of_pos xp _)];nlinarith only [scale,mul_le_mul_of_nonneg_left D hb])
    exact mul_le_mul H E (exp_pos _).le (rpow_nonneg xp.le _)
  have U:=sum_le_sum (s:=Ico m (m+m)) term
  simp only [sum_const,Nat.card_Ico,Nat.add_sub_cancel_left,nsmul_eq_mul] at U
  have V:=sum_le_sum_of_subset_of_nonneg (f:=f) (s:=Ico m (m+m)) (t:=range d)
    (fun i hi=>mem_range.mpr (lt_of_lt_of_le (mem_Ico.mp hi).2 hd)) (fun i _ _=>by dsimp [f];positivity)
  refine le_trans (le_of_eq ?_) (U.trans V)
  rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) mp.le,sub_eq_add_neg,Real.rpow_add mp,rpow_one];ring

theorem law_sandwich {c q b η : ℝ} (hc : 0<c) (hc1 : c ≤ 1) (hq : 1<q) (hb : 0<b) (hη : 0<η) (he : η ≤ 1)
    {k n d m : ℕ} (hm : 2 ≤ m) (hd : m+m ≤ d) {B : ℝ}
    (scale1 : (m:ℝ)^q ≤ n*c/2) (scale2 : (m:ℝ)^(q+b) ≤ n*c*(2*k:ℕ)*η/2)
    (near : (n:ℝ)*c ≤ B*(m:ℝ)^q ∨ (n:ℝ)*c*(2*k:ℕ)*η ≤ B*(m:ℝ)^(q+b)) :
    c/2*2^(-(q+b))*exp (-2*B)*(m:ℝ)^(1-(q+b)) ≤ lawRisk c q b η k n d ∧
    lawRisk c q b η k n d ≤
      c/2*(((q+b)/q)^((q+b)/q)+1/(q+b-1)+1+1/(q+b-1))*(m:ℝ)^(1-(q+b)) := by
  let a:=q+b
  have hp : 0<(m:ℝ) := by exact_mod_cast (by omega : 0<m)
  have ha : 1<a := by dsimp [a];linarith
  have P {z s : ℝ} (hz : 0 ≤ z) (hu : z ≤ 1) (hs : 0 ≤ s) (i : ℕ) : 0 ≤ pLaw z s i ∧ pLaw z s i ≤ 1 := by
    have x : (1:ℝ) ≤ ((i+1:ℕ):ℝ) := by exact_mod_cast (by omega : 1 ≤ i+1)
    exact ⟨div_nonneg hz (rpow_nonneg (Nat.cast_nonneg _) _),(div_le_one (rpow_pos_of_pos (by positivity) _)).mpr (hu.trans (one_le_rpow x hs))⟩
  have p:=P hc.le hc1 (show 0 ≤ q by linarith)
  have u:=P hη.le he hb.le
  let f:=fun i=>(pLaw c a i)/2*survives (pLaw c q i) (pLaw η b i) (2*k) n
  let kern:=fun (s X : ℝ) (i : ℕ)=>((i+1:ℕ):ℝ)^(-a)*exp (-X/((i+1:ℕ):ℝ)^s)
  have ex (i) : (n:ℝ)*pLaw c q i*(2*k:ℕ)*pLaw η b i=n*c*(2*k:ℕ)*η/((i+1:ℕ):ℝ)^a := by
    simp only [pLaw,a,rpow_add (by positivity : (0:ℝ)<((i+1:ℕ):ℝ))];ring
  have upper (i : ℕ) : f i ≤ c/2*(kern q ((n:ℝ)*c/2) i + kern a (n*c*(2*k:ℕ)*η/2) i) := by
    have S:=survives_upper (p i).1 (p i).2 (u i).1 (u i).2 (2*k) n
    rw [ex] at S
    apply (mul_le_mul_of_nonneg_left S (by unfold pLaw;positivity : 0 ≤ pLaw c a i/2)).trans_eq
    simp only [pLaw,kern,rpow_neg (Nat.cast_nonneg (i+1) : (0:ℝ) ≤ _)]
    ring_nf
  constructor
  · have lower (i) (hi : i∈Ico m (m+m)) : c/2*(2*(m:ℝ))^(-a)*exp (-2*B) ≤ f i := by
      obtain ⟨hl,hu⟩:=mem_Ico.mp hi
      let x : ℝ:=(i+1:ℕ)
      have xp : 0<x := by dsimp [x];positivity
      have xm : (m:ℝ) ≤ x := by dsimp [x];exact_mod_cast (by omega : m ≤ i+1)
      have x2 : (2:ℝ) ≤ x := (by exact_mod_cast hm : (2:ℝ) ≤ m).trans xm
      have hden : 2 ≤ x^q := x2.trans (by simpa only [rpow_one] using Real.rpow_le_rpow_of_exponent_le (by linarith : 1 ≤ x) hq.le)
      have half : pLaw c q i ≤ 1/2 := by change c/x^q ≤ _;rw [div_le_div_iff₀ (rpow_pos_of_pos xp _) (by norm_num)];linarith
      have S:=survives_lower (p i).1 half (u i).1 (u i).2 (2*k) n
      have wl : (n:ℝ)*pLaw c q i*min 1 ((2*k:ℕ)*pLaw η b i) ≤ B := by
        have nn : 0 ≤ (n:ℝ)*pLaw c q i := mul_nonneg (Nat.cast_nonneg _) (p i).1
        rcases near with H|H
        · apply (mul_le_mul_of_nonneg_left (min_le_left ..) nn).trans;rw [mul_one]
          change (n:ℝ)*(c/x^q) ≤ B;rw [←mul_div_assoc,div_le_iff₀ (rpow_pos_of_pos xp _)]
          have hpq:=rpow_pos_of_pos hp q
          have b0 : 0 ≤ B := by by_contra hn;nlinarith [mul_neg_of_neg_of_pos (lt_of_not_ge hn) hpq,mul_nonneg (Nat.cast_nonneg n : (0:ℝ) ≤ n) hc.le]
          exact H.trans (mul_le_mul_of_nonneg_left (rpow_le_rpow hp.le xm (by linarith)) b0)
        · apply (mul_le_mul_of_nonneg_left (min_le_right ..) nn).trans
          rw [←mul_assoc,ex,div_le_iff₀ (rpow_pos_of_pos xp a)]
          have b0 : 0 ≤ B := by by_contra hn;nlinarith [mul_neg_of_neg_of_pos (lt_of_not_ge hn) (rpow_pos_of_pos hp (q+b)),show 0 ≤ (n:ℝ)*c*(2*k:ℕ)*η by positivity]
          exact H.trans (mul_le_mul_of_nonneg_left (rpow_le_rpow hp.le xm (by linarith : 0 ≤ a)) b0)
      have E := (exp_le_exp.mpr (show -2*B ≤ -2*(n:ℝ)*pLaw c q i*min 1 ((2*k:ℕ)*pLaw η b i) by linarith)).trans S
      have X:=rpow_le_rpow_of_nonpos xp (show x ≤ 2*(m:ℝ) by dsimp [x];exact_mod_cast (by omega : i+1 ≤ 2*m)) (by linarith : -a ≤ 0)
      have V:=mul_le_mul (mul_le_mul_of_nonneg_left X (by positivity : 0 ≤ c/2)) E (exp_pos _).le (by positivity)
      dsimp [f,pLaw,x] at V ⊢
      simpa only [rpow_neg (Nat.cast_nonneg (i+1) : (0:ℝ) ≤ _),div_eq_mul_inv,mul_assoc,mul_left_comm,mul_comm] using V
    have V:=sum_le_sum (s:=Ico m (m+m)) lower
    simp only [sum_const,Nat.card_Ico,Nat.add_sub_cancel_left,nsmul_eq_mul] at V
    have U:=sum_le_sum_of_subset_of_nonneg (f:=f) (s:=Ico m (m+m)) (t:=range d)
      (fun i hi=>mem_range.mpr (lt_of_lt_of_le (mem_Ico.mp hi).2 hd)) (fun i _ _=>by
        have Z : 0 ≤ survives (pLaw c q i) (pLaw η b i) (2*k) n := by
          unfold survives;apply pow_nonneg;have Q:=(hit_bounds (u i).1 (u i).2 (2*k)).2.trans (min_le_left ..)
          nlinarith only [mul_le_mul_of_nonneg_left Q (p i).1,(p i).2]
        exact mul_nonneg (by dsimp [pLaw];positivity) Z)
    refine le_trans (le_of_eq ?_) (V.trans U)
    dsimp [a];rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) hp.le,sub_eq_add_neg,Real.rpow_add hp,rpow_one];ring
  · have H:=sum_le_sum (s:=range d) (fun i _=>upper i)
    rw [←mul_sum,sum_add_distrib] at H
    have lo:=kernel_upper (by linarith : 0<q) ha (m:=m) (d:=d) (by omega) (by omega) scale1
    have hi:=kernel_upper (by linarith : 0<a) ha (m:=m) (d:=d) (by omega) (by omega) scale2
    rw [div_self (by linarith : a≠0),one_rpow] at hi
    refine H.trans ((mul_le_mul_of_nonneg_left (add_le_add lo hi) (by positivity : 0 ≤ c/2)).trans_eq ?_)
    dsimp [a];ring
end
end Recurrent.MultiEpoch
